# coding=utf-8
# Models/aorta_class/aorta_class_inference.py
"""
主动脉夹层三分类推理入口（基于 DenseNet121）。

输入：
- image_data: (Z, Y, X) 原始 HU 数组
- mask_data:  (Z, Y, X) 主动脉分割 mask（0=背景，1=真腔，2=假腔）
  mask 仅用于定位裁剪中心（替代训练阶段的 BodyMask），不作为模型输入通道。

输出类别顺序（与 V3 版本保持一致）：
- class 0 = 阴性
- class 1 = 主动脉夹层
- class 2 = 主动脉瘤
"""
import os
import sys
import threading

import numpy as np
import torch

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURR_DIR not in sys.path:
    sys.path.insert(0, _CURR_DIR)

from DenseNet import generate_model
from Nii_utils import normalization_standardization
from data_preprocessing import PAD, random_crop_with_mask

MODEL_PATH = os.path.join(_CURR_DIR, 'DenseNet_121', 'best.pth')
PATCH_SIZE = (32, 128, 128)
NORM_MODE = 'norm'
NORM_RANGE = (-100, 400)
IN_CHANNELS = 1
N_CLASSES = 3

# 类别顺序与 V3 保持一致：0=阴性，1=主动脉夹层，2=主动脉瘤
CLASS_NAMES = {
    0: '阴性',
    1: '主动脉夹层',
    2: '主动脉瘤',
}

_model_cache = None
_device_cache = None
_inference_lock = threading.Lock()


def _get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _load_model(device, model_path=MODEL_PATH):
    """加载 DenseNet121 三分类模型权重（兼容 DataParallel 的 module. 前缀）"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"主动脉分类模型权重未找到: {model_path}")

    model = generate_model(
        model_depth=121,
        num_classes=N_CLASSES,
        n_input_channels=IN_CHANNELS,
    )
    state_dict = torch.load(model_path, map_location=device)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')
        new_state_dict[new_key] = v
    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)
    model.eval()
    return model


def _ensure_model():
    """延迟加载并缓存模型（调用方需持有 _inference_lock）"""
    global _model_cache, _device_cache
    if _model_cache is None:
        _device_cache = _get_device()
        _model_cache = _load_model(_device_cache)
    return _model_cache, _device_cache


def _notify(progress_callback, msg):
    if progress_callback is not None:
        progress_callback(msg)


def predict_aorta_threeclass(image_data, mask_data, progress_callback=None):
    """
    对单例 CT 图像 + 主动脉分割 mask 进行三分类预测。

    :param image_data: (Z, Y, X) 原始 HU 数组
    :param mask_data: (Z, Y, X) 主动脉分割 mask（0=背景，1=真腔，2=假腔）
    :param progress_callback: 可选进度回调 callable(msg: str)
    :return: dict:
        prob_class_0 / prob_class_1 / prob_class_2 / predicted_class / class_name
    """
    if image_data is None or mask_data is None:
        raise ValueError("图像数据或分割掩码为空，无法进行疾病分类")

    image = np.asarray(image_data, dtype=np.float32)
    mask = np.asarray(mask_data)

    if image.ndim != 3:
        raise ValueError(f"图像数据必须为 3D，当前 shape={image.shape}")
    if mask.ndim != 3:
        raise ValueError(f"分割掩码必须为 3D，当前 shape={mask.shape}")
    if image.shape != mask.shape:
        raise ValueError(
            f"图像与分割掩码尺寸不一致: image={image.shape}, mask={mask.shape}"
        )

    # 使用主动脉分割 mask 定位裁剪中心（真/假腔统一视为前景）
    binary_mask = (mask > 0).astype(np.uint8)
    if not np.any(binary_mask):
        raise ValueError("分割掩码为空，无法进行疾病分类")

    _notify(progress_callback, "正在预处理...")

    # 与训练时保持一致：窗宽窗位归一化 (-100 ~ 400) → 以 mask 中心裁剪到 patch
    image = normalization_standardization(
        NORM_MODE, image, MASK=binary_mask, clip_range=NORM_RANGE,
        all_mean=None, all_std=None
    )

    # 若图像尺寸小于 patch，先居中填充到至少 patch 大小（与 random_crop_with_mask 内部逻辑一致）
    if any(image.shape[i] < PATCH_SIZE[i] for i in range(3)):
        image = PAD(
            torch.tensor(image), PATCH_SIZE, constant=float(np.min(image))
        ).numpy().astype(np.float32)
        binary_mask = PAD(
            torch.tensor(binary_mask), PATCH_SIZE, constant=0
        ).numpy().astype(np.uint8)

    image_patch, _, _ = random_crop_with_mask(
        image, binary_mask, "pred", PATCH_SIZE, rand=False, rate=None
    )
    image_patch = np.ascontiguousarray(image_patch, dtype=np.float32)

    _notify(progress_callback, "正在推理...")

    with _inference_lock:
        model, device = _ensure_model()
        image_tensor = torch.from_numpy(image_patch).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            logits = model(image_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    predicted_class = int(np.argmax(probs))
    _notify(progress_callback, "分类完成")

    return {
        'prob_class_0': float(probs[0]),
        'prob_class_1': float(probs[1]),
        'prob_class_2': float(probs[2]),
        'predicted_class': predicted_class,
        'class_name': CLASS_NAMES[predicted_class],
    }
