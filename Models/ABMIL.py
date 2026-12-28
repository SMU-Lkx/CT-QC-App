# coding=utf-8
# Models/ABMIL.py
"""
ABMIL模型。
"""
import torch
import torch.nn as nn
import torchvision.models as models
import os


class GatedAttentionMIL(nn.Module):
    """
    与原实现完全相同，仅把 emb_dim 做成传入参数即可兼容 18/50
    """

    def __init__(self, instance_encoder: nn.Module,
                 emb_dim: int,  # 512(R18) 或 2048(R50)
                 mid_dim: int = 256,
                 class_num: int = 2,
                 drop_inst: float = 0.3,
                 drop_att: float = 0.2):
        super().__init__()
        self.instance_encoder = instance_encoder
        self.emb_dim = emb_dim
        self.mid_dim = mid_dim

        self.drop_inst = nn.Dropout(drop_inst)

        self.V = nn.Sequential(nn.Linear(emb_dim, mid_dim), nn.Tanh())
        self.U = nn.Sequential(nn.Linear(emb_dim, mid_dim), nn.Sigmoid())
        self.drop_att = nn.Dropout(drop_att)
        self.w = nn.Linear(mid_dim, 1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(emb_dim, class_num)
        )

    def forward(self, x):
        """
        x: 可以是 Tensor (B, N, C, H, W) 或 list of Tensors [(N1, C, H, W), (N2, C, H, W), ...]
        """
        # 处理 list 输入（不同包大小不同）
        if isinstance(x, list):
            batch_logits = []
            batch_attentions = []
            batch_features = []

            for bag in x:
                # bag: (N, C, H, W)
                bag = bag.unsqueeze(0)  # (1, N, C, H, W)
                logits, A, h = self._forward_single(bag)
                batch_logits.append(logits)
                batch_attentions.append(A)
                batch_features.append(h)

            logits = torch.cat(batch_logits, dim=0)  # (B, num_classes)

            return logits, batch_attentions, batch_features

        else:
            # 原始 tensor 输入
            return self._forward_single(x)

    def _forward_single(self, x):
        """原始的 forward 逻辑"""
        B, N, C, H, W = x.shape
        h = self.instance_encoder(x.view(B * N, C, H, W))  # (B*N, emb_dim)
        h = self.drop_inst(h).view(B, N, -1)  # (B, N, D)

        A_V = self.V(h)  # (B, N, mid_dim)
        A_U = self.U(h)
        A = self.w(self.drop_att(A_V * A_U)).squeeze(-1)  # (B, N)
        A = torch.softmax(A, dim=1)

        z = (A.unsqueeze(-1) * h).sum(dim=1)  # (B, emb_dim)
        logits = self.classifier(z)

        return logits, A, h.view(B * N, -1) # onnx不支持通过forward参数选择输出


def build_mil_model(arch: str = 'resnet18',
                    class_num: int = 2,
                    drop_inst: float = 0.3,
                    drop_att: float = 0.2,
                    ckpt_path: str = None, ):
    """
    统一工厂函数：根据 arch 自动返回对应 MIL 网络
    支持加载：
    1. 纯 backbone 权重
    2. 完整 GatedAttentionMIL 权重（正确映射 instance_encoder 结构）
    """
    # 1. 选择 backbone 与对应权重
    if arch == 'resnet18':
        backbone = models.resnet18(weights=None)
        emb_dim = 512
    elif arch == 'resnet34':
        backbone = models.resnet34(weights=None)
        emb_dim = 512
    elif arch == 'resnet50':
        backbone = models.resnet50(weights=None)
        emb_dim = 2048
    elif arch == 'efficientnet_v2_s':
        from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
        backbone = efficientnet_v2_s(weights=None)
        emb_dim = 1280
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    # 2. 创建 instance_encoder（与训练时完全一致的结构）
    if arch.startswith('efficientnet'):
        # 关键：训练时的 instance_encoder 是 Sequential(features, pool, flatten)
        # 即：0=features, 1=pool, 2=flatten
        instance_encoder = nn.Sequential(
            backbone.features,  # 0
            nn.AdaptiveAvgPool2d(1),  # 1
            nn.Flatten()  # 2
        )
    else:
        instance_encoder = nn.Sequential(
            *list(backbone.children())[:-1],  # 0-8 (ResNet layers)
            nn.Flatten()  # 9
        )

    # 3. 组装 MIL（先创建完整模型）
    model = GatedAttentionMIL(instance_encoder,
                              emb_dim=emb_dim,
                              class_num=class_num,
                              drop_inst=drop_inst,
                              drop_att=drop_att)

    # 4. 加载权重（如果有）
    if ckpt_path and os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)

        # 处理包装格式
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']

        # 去掉前缀
        state = {k.replace('module.', '').replace('model.', ''): v for k, v in state.items()}

        # 判断权重类型
        has_mil_keys = any(k.startswith(('V.', 'U.', 'w.', 'classifier.', 'drop_inst.'))
                           for k in state.keys())

        if has_mil_keys:
            print(f'检测到完整 MIL 权重，智能分配加载...')

            # 清理键名前缀（module. / model.）
            fixed_state = {}
            for k, v in state.items():
                new_key = k.replace('module.', '').replace('model.', '')
                fixed_state[new_key] = v

            # 一次性加载到整个模型
            missing, unexpected = model.load_state_dict(fixed_state, strict=True)

            if missing:
                print(f'  缺失键 ({len(missing)}个): {missing[:5]}...')
            if unexpected:
                print(f'  多余键 ({len(unexpected)}个): {unexpected[:5]}...')

            print(f'✔ 已加载完整 MIL 权重：{ckpt_path}')

    return model