# coding=utf-8
# AppV4_Cloud/NiiProcessor.py
"""
NII 格式数据处理模块（自 V3 迁移，供主动脉子系统使用）
"""
import os
import nibabel as nib
import numpy as np
from Transforms import AdjustWindowTransform


def load_nii_data(nii_path, target_orientation=('S', 'A', 'R')):
    """
    加载 NIfTI 文件并重定向到标准方向。
    标准方向：第0轴从足(I)指向头(S)，第1轴从背(P)指向腹(A)，第2轴从左(L)指向右(R)
    最终数组形状: (z, y, x) 对应 (S-I, A-P, R-L)
    """
    if not os.path.exists(nii_path):
        raise FileNotFoundError(f"NII文件不存在: {nii_path}")

    from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform, apply_orientation
    img = nib.load(nii_path)
    data = img.get_fdata()
    affine = img.affine

    orig_ornt = io_orientation(affine)
    target_ornt = axcodes2ornt(target_orientation)
    transform = ornt_transform(orig_ornt, target_ornt)
    data = apply_orientation(data, transform)

    orig_spacing = img.header.get_zooms()[:3]
    indices = transform[:, 0].astype(int)
    new_spacing = [orig_spacing[idx] for idx in indices]
    spacing_z_y_x = tuple(new_spacing)

    metadata = {
        'shape': data.shape,
        'affine': affine,
        'header': dict(img.header),
        'file_path': nii_path,
        'file_name': os.path.basename(nii_path),
        'original_shape': img.shape,
        'orientation': target_orientation,
        'spacing': spacing_z_y_x,
    }
    return data, metadata


def preprocess_nii_data(data, window_width=400, window_center=100):
    """预处理数据：调整窗宽窗位，返回 0-255 uint8 显示数据"""
    transform = AdjustWindowTransform(window_width=window_width, window_center=window_center)
    return transform.apply(data)


def get_slice_fast(data, plane, idx):
    """
    从标准化后的3D数据中获取指定平面的切片（带放射学显示镜像）。
    数据形状 (z, y, x)。
    """
    if data is None:
        return None

    if plane == 'axi':      # 横断面: data[z_idx, :, :] -> (y, x)
        if idx < 0 or idx >= data.shape[0]:
            return None
        slice_data = data[idx, :, :]
        slice_data = np.fliplr(slice_data)
        slice_data = np.flipud(slice_data)

    elif plane == 'sag':    # 矢状面: data[:, :, x_idx] -> (z, y)
        if idx < 0 or idx >= data.shape[2]:
            return None
        slice_data = data[:, :, idx]
        slice_data = np.fliplr(slice_data)
        slice_data = np.flipud(slice_data)

    elif plane == 'cor':    # 冠状面: data[:, y_idx, :] -> (z, x)
        if idx < 0 or idx >= data.shape[1]:
            return None
        slice_data = data[:, idx, :]
        slice_data = np.fliplr(slice_data)
        slice_data = np.flipud(slice_data)

    elif plane == 'blank':
        if data is not None:
            return np.zeros((data.shape[1], data.shape[2]), dtype=np.uint8)
        return np.zeros((512, 512), dtype=np.uint8)

    else:
        raise ValueError(f"不支持的平面类型: {plane}")

    if slice_data.dtype != np.uint8:
        if slice_data.max() <= 255 and slice_data.min() >= 0:
            slice_data = slice_data.astype(np.uint8)
        else:
            slice_min = slice_data.min()
            slice_max = slice_data.max()
            if slice_max > slice_min:
                slice_data = ((slice_data - slice_min) / (slice_max - slice_min) * 255).astype(np.uint8)
            else:
                slice_data = np.zeros_like(slice_data, dtype=np.uint8)
    return slice_data
