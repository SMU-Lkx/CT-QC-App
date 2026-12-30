import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Encoder(nn.Module):
    def __init__(self, net, frozen):
        super().__init__()
        self.net = net
        self.frozen = frozen
        if frozen:
            self.net.requires_grad_(False).eval()

    @property
    def num_features(self):
        return self.net.num_features

    @property
    def patch_embed(self):
        return self.net.patch_embed

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.net.eval()
        return self

    def get_intermediate_layers(self, x, n, return_class_token=False, reshape=False):
        if self.frozen or not self.training:
            with torch.no_grad():
                return self.net.get_intermediate_layers(
                    x, n=n, return_class_token=return_class_token, reshape=reshape)
        # The reference chunked ViT pads later chunks with Identity modules.
        z = self.net.prepare_tokens_with_masks(x)
        out = []
        i = 0
        for chunk in self.net.blocks:
            for block in chunk:
                if isinstance(block, nn.Identity):
                    continue
                z = checkpoint(block, z, use_reentrant=False)
                if i in n:
                    norm = self.net.norm(z)
                    tokens = norm[:, 1:]
                    if reshape:
                        grid = [s // 16 for s in x.shape[2:]]
                        tokens = tokens.transpose(1, 2).reshape(x.shape[0], -1, *grid)
                    out.append((tokens, norm[:, 0]) if return_class_token else tokens)
                i += 1
        if i != 24 or len(out) != len(n):
            raise ValueError("Unexpected ViT block layout")
        return out


class Classification(nn.Module):
    def __init__(self, encoder, probe):
        super().__init__()
        self.encoder = encoder
        self.probe = probe
        # Separate binary and auxiliary three-class logits.
        self.head = nn.Identity() if probe else nn.Linear(2048, 5)

    def forward(self, x):
        tokens, cls = self.encoder.get_intermediate_layers(x, [23], True)[0]
        return self.head(torch.cat([cls, tokens.mean(1)], dim=1))


class SpatialProbe(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Conv3d(4096, 3, kernel_size=1)

    def forward(self, x):
        maps = self.encoder.get_intermediate_layers(x, [5, 11, 17, 23], reshape=True)
        return F.interpolate(self.head(torch.cat(maps, dim=1)), x.shape[2:],
                             mode="trilinear", align_corners=False)


def unet():
    # nnU-Net v2 isotropic 128^3 full-resolution plan with a shared downstream trainer.
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    net = get_network_from_plans(
        "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        dict(n_stages=6, features_per_stage=[32, 64, 128, 256, 320, 320],
             conv_op="torch.nn.Conv3d", kernel_sizes=[[3]*3]*6, strides=[[1]*3]+[[2]*3]*5,
             n_conv_per_stage=[2]*6, n_conv_per_stage_decoder=[2]*5, conv_bias=True,
             norm_op="torch.nn.InstanceNorm3d", norm_op_kwargs=dict(eps=1e-5, affine=True),
             nonlin="torch.nn.LeakyReLU", nonlin_kwargs=dict(inplace=True)),
        ["conv_op", "norm_op", "nonlin"], 1, 3, deep_supervision=False)
    # Auxiliary heads are dormant without deep supervision.
    for head in net.decoder.seg_layers[:-1]:
        head.requires_grad_(False)
    return net


def objective(logits, y, seg):
    z = logits.float()
    if not seg:
        return (F.cross_entropy(z[:, :2], (y > 0).long()) + F.cross_entropy(z[:, 2:], y)) / 2
    target = y[:, 0]
    p = z.softmax(1)[:, 1:]
    truth = torch.stack([target == 1, target == 2], dim=1).float()
    dims = (2, 3, 4)
    dice = (2 * (p * truth).sum(dims) + 1e-5) / (p.sum(dims) + truth.sum(dims) + 1e-5)
    return F.cross_entropy(z, target) + 1 - dice.mean()
