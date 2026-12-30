# -*- coding: utf-8 -*-
"""
主动脉分割推理模块
从 predict_tiny_gpu.py / predict_tiny_cpu.py / predict_tiny_crop.py 抽取核心逻辑，
供 UI 直接调用（无 argparse，支持 in-memory numpy 数组输入和 progress_callback）。
"""

import os
import sys
import numpy as np
import SimpleITK as sitk
import torch
import tqdm as _tqdm_module
from scipy.ndimage import label as _scipy_label, center_of_mass as _scipy_com

_sg_dir = os.path.dirname(os.path.abspath(__file__))
if _sg_dir not in sys.path:
    sys.path.insert(0, _sg_dir)

from aorta_dataset import crop_to_nonzero, normalize_intensity
from networks.MedNeXt.mednextv1.create_efficient_mednext import create_efficient_mednext
from monai_utils.inferers.utils import sliding_window_inference_1out

SEG_CONFIG = {
    "model_path": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "EfficientMedNeXt_T", "aorta", "best_metric_model.pth"),
    "network": "EfficientMedNeXt_T",
    "feature_size": 32,
    "n_channels": 1,
    "out_classes": 3,
    "img_size": [96, 96, 96],
    "target_spacing": [1.0, 0.751953, 0.751953],
    "intensity_min": -200,
    "intensity_max": 500,
    "overlap": 0.0,
    "crop_overlap": 0.0,
    "roi_xy_size": 256,
    "max_windows": 300,
    "gpu_min_memory_gb": 8,
    "uniform_dec_channels": 32,
    "val_batch": 1,
}


# ==================== GPU 检测 ====================
def detect_gpu_capable():
    """检测是否有 NVIDIA GPU 且显存 > 8GB"""
    if not torch.cuda.is_available():
        return False
    try:
        total_mem = torch.cuda.get_device_properties(0).total_mem
        gb = total_mem / (1024 ** 3)
        return gb > SEG_CONFIG["gpu_min_memory_gb"]
    except Exception:
        return False


# ==================== 窗口计数 ====================
def calc_window_count_after_resample(original_shape, original_spacing):
    """
    计算图像按 target_spacing 重采样后，用 window_size=[96,96,96], overlap=0
    会产生多少个滑动窗口。
    original_shape: (Z, Y, X)
    original_spacing: (Z, Y, X)
    """
    target_spacing = np.array(SEG_CONFIG["target_spacing"])
    orig_spacing = np.array(original_spacing)
    roi_size = np.array(SEG_CONFIG["img_size"])

    # 计算重采样后尺寸(近似)
    new_shape = np.round(np.array(original_shape) * orig_spacing / target_spacing).astype(int)

    windows_per_dim = [max(1, int(np.ceil(s / r))) for s, r in zip(new_shape, roi_size)]
    total_windows = windows_per_dim[0] * windows_per_dim[1] * windows_per_dim[2]
    return int(total_windows)


# ==================== 图像加载（从 numpy 数组） ====================
def _load_image_from_array(data, original_spacing):
    """
    将 (Z,Y,X) numpy 数组转为 SimpleITK 对象，返回与 load_image 一致的元数据。
    """
    data_f32 = data.astype(np.float32)
    itk_img = sitk.GetImageFromArray(data_f32)
    itk_img.SetSpacing(original_spacing[::-1].tolist())
    return data_f32, original_spacing, itk_img.GetOrigin(), itk_img.GetDirection(), itk_img


# ==================== 重采样（从 predict_tiny_*.py 平移） ====================
def _resample_to_spacing(image_array, original_spacing, target_spacing, is_seg=False):
    if image_array.ndim == 4:
        assert image_array.shape[0] == 1
        image_array = image_array[0]
    itk_img = sitk.GetImageFromArray(image_array)
    itk_img.SetSpacing(original_spacing[::-1])

    orig_size = np.array(itk_img.GetSize())
    orig_spacing_sitk = np.array(itk_img.GetSpacing())
    new_size = np.round(orig_size * orig_spacing_sitk / np.array(target_spacing[::-1])).astype(int)

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size.tolist())
    resampler.SetOutputSpacing(target_spacing[::-1])
    resampler.SetOutputOrigin(itk_img.GetOrigin())
    resampler.SetOutputDirection(itk_img.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_seg else sitk.sitkLinear)

    resampled = resampler.Execute(itk_img)
    out_array = sitk.GetArrayFromImage(resampled)
    if out_array.ndim == 3:
        out_array = out_array[None]
    return out_array


# ==================== 预处理 ====================
def _preprocess(data, original_spacing):
    """
    返回:
        data_preprocessed: (1, D, H, W) numpy array
        meta: dict (original_shape, bbox, cropped_shape_before_resample, ...)
    """
    target_spacing = SEG_CONFIG["target_spacing"]
    original_shape = data.shape
    data = data.astype(np.float32)
    data_c = data[None]

    data_c, _, bbox = crop_to_nonzero(data_c, seg=None)
    cropped_shape_before_resample = data_c.shape[1:]

    data_c = _resample_to_spacing(data_c, original_spacing, target_spacing, is_seg=False)
    data_c[0] = normalize_intensity(data_c[0],
                                    a_min=SEG_CONFIG["intensity_min"],
                                    a_max=SEG_CONFIG["intensity_max"])

    meta = {
        'original_shape': original_shape,
        'original_spacing': original_spacing,
        'target_spacing': target_spacing,
        'bbox': bbox,
        'cropped_shape_before_resample': cropped_shape_before_resample,
    }
    return data_c, meta


# ==================== 后处理 ====================
def _postprocess(pred_logits, meta, itk_ref):
    if isinstance(pred_logits, torch.Tensor):
        pred_logits = pred_logits.cpu().numpy()
    if pred_logits.ndim == 3:
        pred_logits = pred_logits[np.newaxis, ...]

    bbox = meta['bbox']
    original_spacing = meta['original_spacing']
    target_spacing = meta['target_spacing']
    cropped_shape_before_resample = meta['cropped_shape_before_resample']

    pred_itk = sitk.GetImageFromArray(pred_logits.transpose(1, 2, 3, 0))
    pred_itk.SetSpacing(target_spacing[::-1])
    pred_itk.SetOrigin([0.0, 0.0, 0.0])
    pred_itk.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    ref_itk = sitk.GetImageFromArray(np.zeros(cropped_shape_before_resample, dtype=np.float32))
    ref_itk.SetSpacing(original_spacing[::-1])
    ref_itk.SetOrigin([0.0, 0.0, 0.0])
    ref_itk.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_itk)
    resampler.SetInterpolator(sitk.sitkLinear)
    logits_resampled_itk = resampler.Execute(pred_itk)
    logits_resampled = sitk.GetArrayFromImage(logits_resampled_itk)
    logits_resampled = logits_resampled.transpose(3, 0, 1, 2)

    logits_tensor = torch.from_numpy(logits_resampled).float()
    probs = torch.softmax(logits_tensor, dim=0)
    seg_cropped = torch.argmax(probs, dim=0).numpy().astype(np.uint8)

    full_seg = np.zeros(meta['original_shape'], dtype=np.uint8)
    full_seg[bbox] = seg_cropped

    return full_seg


# ==================== 模型加载 ====================
def _load_seg_model(device):
    model_path = SEG_CONFIG["model_path"]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型权重未找到: {model_path}")

    model = create_efficient_mednext(
        SEG_CONFIG["n_channels"],
        SEG_CONFIG["out_classes"],
        SEG_CONFIG["network"][-1],  # 'T'
        n_channels=SEG_CONFIG["feature_size"],
        kernel_sizes=[1, 3, 5],
        strides=[1, 1, 1],
        uniform_dec_channels=SEG_CONFIG["uniform_dec_channels"],
        deep_supervision=False,
    ).to(device)

    state_dict = torch.load(model_path, map_location=device)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


# ==================== GPU 推理 ====================
def _run_gpu_inference(data_preprocessed, meta, itk_ref, device):
    model = _load_seg_model(device)
    input_tensor = torch.from_numpy(data_preprocessed).unsqueeze(0).to(device)

    with torch.no_grad():
        output = sliding_window_inference_1out(
            inputs=input_tensor,
            roi_size=SEG_CONFIG["img_size"],
            sw_batch_size=SEG_CONFIG["val_batch"],
            predictor=model,
            overlap=SEG_CONFIG["overlap"],
            mode="constant",
            progress=True,
            device=device,
            sw_device=device,
        )
    mask = _postprocess(output[0], meta, itk_ref)
    return mask


# ==================== CPU 全图推理 ====================
def _run_cpu_inference(data_preprocessed, meta, itk_ref):
    device = torch.device("cpu")
    model = _load_seg_model(device)
    input_tensor = torch.from_numpy(data_preprocessed).unsqueeze(0).to(device)

    with torch.no_grad():
        output = sliding_window_inference_1out(
            inputs=input_tensor,
            roi_size=SEG_CONFIG["img_size"],
            sw_batch_size=SEG_CONFIG["val_batch"],
            predictor=model,
            overlap=SEG_CONFIG["overlap"],
            mode="constant",
            progress=True,
            device=device,
            sw_device=device,
        )
    mask = _postprocess(output[0], meta, itk_ref)
    return mask


# ==================== CPU ROI 裁剪推理 ====================
def _compute_roi_pre(original_shape, bbox, original_spacing, preprocessed_shape):
    """
    计算 ROI 在预处理空间中的位置 (y0, y1, x0, x1)
    """
    target_spacing = SEG_CONFIG["target_spacing"]
    roi_xy_size = SEG_CONFIG["roi_xy_size"]

    cy = original_shape[1] // 2
    cx = original_shape[2] // 2
    roi_half = roi_xy_size // 2

    y0_orig = max(cy - roi_half, 0)
    y1_orig = min(cy + roi_half, original_shape[1])
    x0_orig = max(cx - roi_half, 0)
    x1_orig = min(cx + roi_half, original_shape[2])

    bbox_y = bbox[1]
    bbox_x = bbox[2]

    y0_crop = max(y0_orig, bbox_y.start)
    y1_crop = min(y1_orig, bbox_y.stop)
    x0_crop = max(x0_orig, bbox_x.start)
    x1_crop = min(x1_orig, bbox_x.stop)

    if y0_crop >= y1_crop or x0_crop >= x1_crop:
        return None

    sy = original_spacing[1] / target_spacing[1]
    sx = original_spacing[2] / target_spacing[2]

    y0_pre = int(round((y0_crop - bbox_y.start) * sy))
    y1_pre = int(round((y1_crop - bbox_y.start) * sy))
    x0_pre = int(round((x0_crop - bbox_x.start) * sx))
    x1_pre = int(round((x1_crop - bbox_x.start) * sx))

    y0_pre = max(y0_pre, 0)
    y1_pre = min(y1_pre, preprocessed_shape[1])
    x0_pre = max(x0_pre, 0)
    x1_pre = min(x1_pre, preprocessed_shape[2])

    if y0_pre >= y1_pre or x0_pre >= x1_pre:
        return None
    return (y0_pre, y1_pre, x0_pre, x1_pre)


def _run_cpu_crop_inference(data_preprocessed, meta, itk_ref):
    """
    CPU + XY 中心 ROI 裁剪推理。
    使用 mask 级后处理避免全尺寸 float32 logits OOM。
    """
    device = torch.device("cpu")
    model = _load_seg_model(device)

    input_tensor = torch.from_numpy(data_preprocessed).unsqueeze(0).to(device)
    pre_shape = data_preprocessed.shape[1:]
    img_size = SEG_CONFIG["img_size"]

    roi_rect = _compute_roi_pre(
        original_shape=meta['original_shape'],
        bbox=meta['bbox'],
        original_spacing=meta['original_spacing'],
        preprocessed_shape=pre_shape,
    )

    with torch.no_grad():
        if roi_rect is None:
            output = sliding_window_inference_1out(
                inputs=input_tensor,
                roi_size=img_size,
                sw_batch_size=SEG_CONFIG["val_batch"],
                predictor=model,
                overlap=SEG_CONFIG["crop_overlap"],
                mode="constant",
                progress=True,
                device=device,
                sw_device=device,
            )
            mask = _postprocess(output[0], meta, itk_ref)
        else:
            y0, y1, x0, x1 = roi_rect
            roi_input = input_tensor[:, :, :, y0:y1, x0:x1]
            roi_output = sliding_window_inference_1out(
                inputs=roi_input,
                roi_size=img_size,
                sw_batch_size=SEG_CONFIG["val_batch"],
                predictor=model,
                overlap=SEG_CONFIG["crop_overlap"],
                mode="constant",
                progress=True,
                device=device,
                sw_device=device,
            )
            # 内存安全：直接 argmax + uint8 掩码
            roi_probs = torch.softmax(roi_output, dim=1)
            roi_seg = torch.argmax(roi_probs, dim=1).byte()
            _, _, D, H_full, W_full = input_tensor.shape
            full_mask = torch.zeros((1, D, H_full, W_full), dtype=torch.uint8, device=device)
            full_mask[:, :, y0:y1, x0:x1] = roi_seg
            seg_pre = full_mask[0].cpu().numpy()
            mask = _postprocess_mask(seg_pre, meta)

    return mask


# ==================== 进度中继 ====================
_tqdm_relay_cb = None

class _TqdmRelay:
    """伪造 tqdm 接口，将 (current, total) 中继到回调"""
    def __init__(self, iterable=None, total=None, desc=None, *args, **kwargs):
        self._iterable = iterable
        self._total = total if total is not None else (len(iterable) if iterable is not None else 0)
        self.n = 0
        self._desc = desc or ""

    def __iter__(self):
        for item in self._iterable:
            yield item
            self.n += 1
            if _tqdm_relay_cb:
                _tqdm_relay_cb(self.n, self._total, self._desc)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def update(self, n=1):
        self.n += n

    def close(self):
        pass

    def set_description(self, desc):
        self._desc = desc


# ==================== 掩码后处理（避免 OOM） ====================
def _postprocess_mask(seg_pre, meta):
    """uint8 掩码从 target_spacing 重采样回 original_spacing → 放回原始空间"""
    bbox = meta['bbox']
    cropped_shape = meta['cropped_shape_before_resample']
    target = meta['target_spacing']
    orig = meta['original_spacing']

    mask_sitk = sitk.GetImageFromArray(seg_pre.astype(np.uint8))
    mask_sitk.SetSpacing(target[::-1])
    mask_sitk.SetOrigin([0.0, 0.0, 0.0])
    mask_sitk.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    ref_np = np.zeros(cropped_shape, dtype=np.uint8)
    ref_sitk = sitk.GetImageFromArray(ref_np)
    ref_sitk.SetSpacing(orig[::-1])
    ref_sitk.SetOrigin([0.0, 0.0, 0.0])
    ref_sitk.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_sitk)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    seg_resampled = sitk.GetArrayFromImage(resampler.Execute(mask_sitk))

    full_seg = np.zeros(meta['original_shape'], dtype=np.uint8)
    full_seg[bbox] = seg_resampled
    return full_seg


# ==================== 最大连通域后处理 ====================
def _postprocess_connected_components(mask):
    """
    对 mask 进行连通域后处理：
    1. 真腔 (class 1): 保留最大连通域
    2. 假腔 (class 2): 保留质心 x 坐标在 [真腔_xmin-30, 真腔_xmax+30] 内的连通域
    """
    # True lumen: keep largest component
    tl_bin = (mask == 1)
    if tl_bin.any():
        labeled, nf = _scipy_label(tl_bin)
        if nf > 1:
            sizes = [(i + 1, np.sum(labeled == (i + 1))) for i in range(nf)]
            sizes.sort(key=lambda x: x[1], reverse=True)
            largest = sizes[0][0]
            mask[(mask == 1) & (labeled != largest)] = 0

    # False lumen: keep components whose x-centroid is within [x_min-30, x_max+30] of true lumen
    fl_bin = (mask == 2)
    tl_bin = (mask == 1)
    if fl_bin.any() and tl_bin.any():
        tl_zs, tl_ys, tl_xs = np.where(tl_bin)
        x_min = tl_xs.min()
        x_max = tl_xs.max()
        x_lo = max(x_min - 30, 0)
        x_hi = min(x_max + 30, mask.shape[2] - 1)

        labeled, nf = _scipy_label(fl_bin)
        for i in range(1, nf + 1):
            comp = (labeled == i)
            zs, ys, xs = np.where(comp)
            cx = xs.mean()  # x 方向质心
            if cx < x_lo or cx > x_hi:
                mask[comp] = 0


# ==================== 主入口 ====================
def segment_aorta(data, original_spacing, progress_callback=None):
    """
    主动脉分割主函数，自动选择 GPU/CPU/CPU-crop 路径。

    :param data: (Z, Y, X) 原始 HU 值 numpy 数组
    :param original_spacing: (Z, Y, X) 原始 spacing
    :param progress_callback: callable(current, total, msg)
          滑动窗口每完成一步调用一次
    :return: (Z, Y, X) uint8 mask numpy 数组 (0=背景, 1=真腔, 2=假腔)
    """
    global _tqdm_relay_cb
    import monai_utils.inferers.utils as _mu

    _orig_tqdm = _mu.tqdm
    _tqdm_relay_cb = progress_callback
    _mu.tqdm = _TqdmRelay
    try:
        def _relay_stage(msg):
            if progress_callback:
                progress_callback(0, 1, msg)

        _relay_stage("正在预处理...")
        itk_ref = sitk.GetImageFromArray(data.astype(np.float32))
        itk_ref.SetSpacing(original_spacing[::-1].tolist())
        data_preprocessed, meta = _preprocess(data, original_spacing)
        _relay_stage("预处理完成")

        use_gpu = detect_gpu_capable()
        if not use_gpu:
            win_count = calc_window_count_after_resample(data.shape, original_spacing)
            use_crop = win_count > SEG_CONFIG["max_windows"]
        else:
            win_count = None
            use_crop = False

        _relay_stage("正在加载模型...")
        if use_gpu:
            _relay_stage("正在推理中... (GPU)")
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
            device = torch.device("cuda")
            mask = _run_gpu_inference(data_preprocessed, meta, itk_ref, device)
        elif use_crop:
            _relay_stage(f"CPU+ROI裁剪 (窗口数 {win_count} > {SEG_CONFIG['max_windows']})")
            mask = _run_cpu_crop_inference(data_preprocessed, meta, itk_ref)
        else:
            _relay_stage(f"正在推理中... (CPU, {win_count} 个窗口)")
            mask = _run_cpu_inference(data_preprocessed, meta, itk_ref)

        _relay_stage("正在后处理-连通域筛选...")
        _postprocess_connected_components(mask)
        _relay_stage("分割完成")
    finally:
        _mu.tqdm = _orig_tqdm
        _tqdm_relay_cb = None

    return mask


# ==================== 调试入口 ====================
if __name__ == '__main__':
    import sys
    from tqdm import tqdm

    input_path = r'D:\Python\CTQualityControlApp\aorta_segmentation\CaiGuoHao_0000.nii.gz'
    output_path = r'D:\Python\CTQualityControlApp\aorta_segmentation\CaiGuoHao_mask.nii.gz'

    pbar = tqdm(total=100, desc="读取图像", unit="%")

    itk_img = sitk.ReadImage(input_path)
    data = sitk.GetArrayFromImage(itk_img).astype(np.float32)
    original_spacing = np.array(itk_img.GetSpacing())[::-1]
    print(f"\n形状: {data.shape}, spacing: {original_spacing}")
    pbar.update(2)

    itk_ref = sitk.GetImageFromArray(data.astype(np.float32))
    itk_ref.SetSpacing(original_spacing[::-1].tolist())
    data_preprocessed, meta = _preprocess(data, original_spacing)
    pbar.update(8)
    pbar.set_description("预处理完成")

    use_gpu = detect_gpu_capable()
    if not use_gpu:
        win_count = calc_window_count_after_resample(data.shape, original_spacing)
        use_crop = win_count > SEG_CONFIG["max_windows"]
    else:
        win_count = None
        use_crop = False

    pbar.update(2)
    pbar.set_description("加载模型中")

    if use_gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        device = torch.device("cuda")
        model = _load_seg_model(device)
        input_tensor = torch.from_numpy(data_preprocessed).unsqueeze(0).to(device)
        pbar.update(3)
        pbar.set_description("GPU推理中")
        with torch.no_grad():
            output = sliding_window_inference_1out(
                inputs=input_tensor,
                roi_size=SEG_CONFIG["img_size"],
                sw_batch_size=SEG_CONFIG["val_batch"],
                predictor=model,
                overlap=SEG_CONFIG["overlap"],
                mode="constant",
                progress=True,
                device=device,
                sw_device=device,
            )
        pbar.update(75)
        mask = _postprocess(output[0], meta, itk_ref)
        pbar.set_description("后处理-连通域")
        _postprocess_connected_components(mask)
    elif use_crop:
        device = torch.device("cpu")
        model = _load_seg_model(device)
        input_tensor = torch.from_numpy(data_preprocessed).unsqueeze(0).to(device)
        pbar.update(3)
        pbar.set_description("CPU+ROI推理中")

        roi_rect = _compute_roi_pre(
            original_shape=meta['original_shape'],
            bbox=meta['bbox'],
            original_spacing=meta['original_spacing'],
            preprocessed_shape=data_preprocessed.shape[1:],
        )
        with torch.no_grad():
            if roi_rect is None:
                output = sliding_window_inference_1out(
                    inputs=input_tensor,
                    roi_size=SEG_CONFIG["img_size"],
                    sw_batch_size=SEG_CONFIG["val_batch"],
                    predictor=model,
                    overlap=SEG_CONFIG["crop_overlap"],
                    mode="constant",
                    progress=True,
                    device=device,
                    sw_device=device,
                )
                pbar.update(75)
                mask = _postprocess(output[0], meta, itk_ref)
            else:
                y0, y1, x0, x1 = roi_rect
                roi_input = input_tensor[:, :, :, y0:y1, x0:x1]
                roi_output = sliding_window_inference_1out(
                    inputs=roi_input,
                    roi_size=SEG_CONFIG["img_size"],
                    sw_batch_size=SEG_CONFIG["val_batch"],
                    predictor=model,
                    overlap=SEG_CONFIG["crop_overlap"],
                    mode="constant",
                    progress=True,
                    device=device,
                    sw_device=device,
                )
                roi_probs = torch.softmax(roi_output, dim=1)
                roi_seg = torch.argmax(roi_probs, dim=1).byte()
                _, _, D, H_full, W_full = input_tensor.shape
                full_mask = torch.zeros((1, D, H_full, W_full), dtype=torch.uint8, device=device)
                full_mask[:, :, y0:y1, x0:x1] = roi_seg
                seg_pre = full_mask[0].cpu().numpy()
                pbar.update(75)
                pbar.set_description("后处理-重采样")
                mask = _postprocess_mask(seg_pre, meta)
        pbar.set_description("后处理-连通域")
        _postprocess_connected_components(mask)
    else:
        device = torch.device("cpu")
        model = _load_seg_model(device)
        input_tensor = torch.from_numpy(data_preprocessed).unsqueeze(0).to(device)
        pbar.update(3)
        pbar.set_description("CPU推理中...")
        with torch.no_grad():
            output = sliding_window_inference_1out(
                inputs=input_tensor,
                roi_size=SEG_CONFIG["img_size"],
                sw_batch_size=SEG_CONFIG["val_batch"],
                predictor=model,
                overlap=SEG_CONFIG["overlap"],
                mode="constant",
                progress=True,
                device=device,
                sw_device=device,
            )
        pbar.update(75)
        mask = _postprocess(output[0], meta, itk_ref)
        pbar.set_description("后处理-连通域")
        _postprocess_connected_components(mask)

    pbar.set_description("保存结果")
    mask_itk = sitk.GetImageFromArray(mask.astype(np.uint8))
    mask_itk.SetSpacing(itk_img.GetSpacing())
    mask_itk.SetOrigin(itk_img.GetOrigin())
    mask_itk.SetDirection(itk_img.GetDirection())
    sitk.WriteImage(mask_itk, output_path)
    pbar.update(10)
    pbar.set_description("完成")
    pbar.close()

    print(f"唯一值: {np.unique(mask)}")
    print(f"保存: {output_path}")


