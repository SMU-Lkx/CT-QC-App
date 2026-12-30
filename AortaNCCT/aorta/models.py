"""Factories for the whole-aorta classifiers and full-field CTA experiments."""
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

from . import densenet, networks, resnet

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/cta.json").read_text())
CTA = ("C1", "C2", "C3", "S1", "S2", "S3", "S4", "S5")
WHOLE = tuple(f"{m}_{b}" for m in ("NCCT", "CTA") for b in ("DenseNet121", "ResNet50", "ViT"))
NNUNET = ("101", "102", "252", "253")


def whole(name):
    backbone = name.split("_")[1]
    if backbone == "DenseNet121":
        return densenet.generate_model(121, num_classes=3, n_input_channels=1)
    if backbone == "ResNet50":
        return resnet.generate_model(50, n_classes=3, n_input_channels=1, shortcut_type="B",
                                     conv1_t_size=7, conv1_t_stride=1, no_max_pool=False, widen_factor=1.)
    if backbone != "ViT":
        raise ValueError(backbone)
    from monai.networks.nets import ViT
    return ViT(in_channels=1, num_classes=3, img_size=(128, 128, 128), patch_size=(8, 16, 16),
               hidden_size=768, mlp_dim=3072, num_layers=12, num_heads=8, dropout_rate=0.1,
               spatial_dims=3, proj_type="conv", classification=True,
               post_activation="Tanh" if name == "NCCT_ViT" else None)


def load_file(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def cta_model(arm, weights, initialize):
    if arm == "S5":
        return networks.unet()
    os.environ["XFORMERS_DISABLED"] = "1"
    source = str(ROOT / "third_party/3DINO")
    if source not in sys.path:
        sys.path.insert(0, source)
    from dinov2.models.vision_transformer import vit_large_3d
    settings = CONFIG["student"].copy()
    if settings.pop("arch") != "vit_large_3d":
        raise ValueError("Expected ViT-L/16")
    settings["init_values"] = settings.pop("layerscale")
    # Materialize pretrained parameters directly from their checkpoint.
    random_init = initialize and arm in ("C3", "S3")
    with torch.device("cpu" if random_init else "meta"):
        net = vit_large_3d(img_size=CONFIG["image_size"], drop_path_uniform=True, **settings)
    frozen = arm in ("C1", "S1")
    if frozen or (initialize and arm in ("C2", "S2", "S4")):
        state = load_file(weights / "cta/3DINO/3dino_vit_weights.pth")["teacher"]
        net.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("backbone.")}, assign=True)
    net.mask_token.requires_grad_(False)
    encoder = networks.Encoder(net, frozen)
    torch.manual_seed(1042)
    if arm.startswith("C"):
        return networks.Classification(encoder, arm == "C1")
    if arm in ("S1", "S2"):
        return networks.SpatialProbe(encoder)
    from dinov2.eval.segmentation_3d.segmentation_heads import UNETRHead
    return UNETRHead(encoder, 1, CONFIG["segmentation_size"], 3, nullcontext)


def build(name, weights=ROOT / "weights", *, trained=True, checkpoint=None):
    """Load published selections, or initialize a new training run."""
    if name in WHOLE:
        model = whole(name)
        if trained:
            if checkpoint is None:
                checkpoint, = (weights / "whole" / name).glob("best_epoch*.pth")
            model.load_state_dict(load_file(checkpoint), strict=True, assign=True)
    elif name in CTA:
        model = cta_model(name, weights, initialize=not trained)
        if trained and name != "C1":
            params = load_file(checkpoint or weights / "cta" / name / "best.pt")["model"]
            target = model.head if name == "S1" else model
            target.load_state_dict(params, strict=True, assign=True)
    else:
        raise ValueError(name)
    return model.eval() if trained else model.train()


def nnunet_predictor(dataset, weights, device, use_final=False):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    folder, = (weights / "nnunet").glob(f"Dataset{dataset}_*/*__nnUNetPlans__3d_fullres")
    fold = 0 if dataset in ("101", "102") else "all"
    filename = "checkpoint_final.pth" if use_final else "checkpoint_best.pth"
    predictor = nnUNetPredictor(device=device, use_mirroring=False,
                                perform_everything_on_device=device.type == "cuda")
    predictor.initialize_from_trained_model_folder(str(folder), (fold,), filename)
    predictor.network.load_state_dict(predictor.list_of_parameters[0], strict=True)
    return predictor
