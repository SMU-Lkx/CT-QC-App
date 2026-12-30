#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset and transforms for Aorta (true lumen + false lumen)
"""

import glob
import os
import pickle
import numpy as np
import SimpleITK as sitk
import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    ResizeWithPadOrCropd,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
    RandAffined,
    ToTensord,
)
from monai.data import CacheDataset, DataLoader
from monai.utils import set_determinism
from tqdm import tqdm
from multiprocessing import Pool
from functools import partial
from scipy.ndimage import binary_fill_holes

# -------------------- 裁剪工具 --------------------
def create_nonzero_mask(data):
    """data shape: (C, X, Y, Z) or (X, Y, Z)"""
    if data.ndim == 3:
        data = data[None]
    nonzero_mask = np.zeros(data.shape[1:], dtype=bool)
    for c in range(data.shape[0]):
        nonzero_mask = nonzero_mask | (data[c] != 0)
    nonzero_mask = binary_fill_holes(nonzero_mask)  # 空洞填充
    return nonzero_mask

def crop_to_nonzero(data, seg=None):
    nonzero_mask = create_nonzero_mask(data)
    # get bounding box
    coords = np.array(np.nonzero(nonzero_mask))
    if coords.size == 0:
        return data, seg, (slice(None), slice(None), slice(None))
    min_idx = coords.min(axis=1)
    max_idx = coords.max(axis=1) + 1
    slices = tuple(slice(min_idx[i], max_idx[i]) for i in range(len(min_idx)))
    data = data[tuple([slice(None), *slices])]
    if seg is not None:
        seg = seg[tuple([slice(None), *slices])]
    return data, seg, slices

# -------------------- 重采样（使用 SimpleITK，与 MONAI 行为一致）--------------------
def resample_to_spacing(image_array, original_spacing, target_spacing, is_seg=False):
    """
    image_array: 3D numpy array (Z, Y, X) or (C, Z, Y, X) with C=1
    original_spacing: (z, y, x) in mm
    target_spacing: (z, y, x) in mm
    """
    if image_array.ndim == 4:
        assert image_array.shape[0] == 1
        image_array = image_array[0]
    itk_img = sitk.GetImageFromArray(image_array)
    itk_img.SetSpacing(original_spacing[::-1])  # sitk uses (x,y,z)
    new_size = [int(round(old * orig / target)) for old, orig, target in
                zip(itk_img.GetSize(), itk_img.GetSpacing(), target_spacing[::-1])]
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(target_spacing[::-1])
    resampler.SetOutputOrigin(itk_img.GetOrigin())
    resampler.SetOutputDirection(itk_img.GetDirection())
    if is_seg:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
    resampled = resampler.Execute(itk_img)
    out_array = sitk.GetArrayFromImage(resampled)
    if out_array.ndim == 3:
        out_array = out_array[None]  # add channel dim
    return out_array

# -------------------- 归一化（与原始 ScaleIntensityRanged 一致）--------------------
def normalize_intensity(image, a_min=-200, a_max=500, b_min=0.0, b_max=1.0):
    image = np.clip(image, a_min, a_max)
    image = (image - a_min) / (a_max - a_min) * (b_max - b_min) + b_min
    return image.astype(np.float32)

# -------------------- 单例预处理 --------------------
def preprocess_one_case(image_path, seg_path, target_spacing, output_npz, output_pkl):
    # 读取图像
    img_itk = sitk.ReadImage(image_path)
    data = sitk.GetArrayFromImage(img_itk).astype(np.float32)  # (Z, Y, X)
    original_spacing = np.array(img_itk.GetSpacing())[::-1]    # (z, y, x)
    # 添加通道维度
    data = data[None]  # (1, Z, Y, X)

    # 读取分割（若存在）
    if seg_path and os.path.exists(seg_path):
        seg_itk = sitk.ReadImage(seg_path)
        seg = sitk.GetArrayFromImage(seg_itk).astype(np.uint8)
        seg = seg[None]
    else:
        raise FileNotFoundError(f"Label not found for {image_path}: {seg_path}")

    # 裁剪到非零区域
    data, seg, bbox = crop_to_nonzero(data, seg)

    # 重采样到目标 spacing
    data = resample_to_spacing(data, original_spacing, target_spacing, is_seg=False)
    seg = resample_to_spacing(seg, original_spacing, target_spacing, is_seg=True)

    # 强度归一化（仅对图像）
    data[0] = normalize_intensity(data[0])

    # 保存
    np.savez_compressed(output_npz, data=data, seg=seg)
    properties = {
        'original_spacing': original_spacing,
        'target_spacing': target_spacing,
        'bbox': bbox,
        'image_path': image_path,
        'seg_path': seg_path,
    }
    with open(output_pkl, 'wb') as f:
        pickle.dump(properties, f)

def _preprocess_wrapper(args):
    """Wrapper for multiprocessing to unpack arguments."""
    return preprocess_one_case(*args)

def preprocess_dataset(raw_root, preprocessed_root, target_spacing, num_workers=4):
    """
    raw_root: directory containing imagesTr, labelsTr, imagesVal, labelsVal
    preprocessed_root: output directory for npz/pkl files
    """
    os.makedirs(preprocessed_root, exist_ok=True)
    splits = ['train', 'val']
    for split in splits:
        if split == 'train':
            img_dir = os.path.join(raw_root, 'imagesTr')
            seg_dir = os.path.join(raw_root, 'labelsTr')
        else:
            img_dir = os.path.join(raw_root, 'imagesVal')
            seg_dir = os.path.join(raw_root, 'labelsVal')
        if not os.path.isdir(img_dir):
            print(f"Warning: {img_dir} not found, skipping {split}")
            continue
        if not os.path.isdir(seg_dir):
            print(f"Warning: {seg_dir} not found, skipping {split}")
            continue

        img_files = sorted(glob.glob(os.path.join(img_dir, '*.nii.gz')))
        output_dir = os.path.join(preprocessed_root, split)
        os.makedirs(output_dir, exist_ok=True)

        tasks = []
        for img in img_files:
            base_img = os.path.basename(img)
            if base_img.endswith('_0000.nii.gz'):
                label_basename = base_img.replace('_0000.nii.gz', '.nii.gz')
            else:
                label_basename = base_img
            seg = os.path.join(seg_dir, label_basename)

            if not os.path.exists(seg):
                print(f"Warning: Label not found for {img}, skipping this case.")
                continue

            base = os.path.basename(img).replace('.nii.gz', '')
            out_npz = os.path.join(output_dir, f'{base}.npz')
            out_pkl = os.path.join(output_dir, f'{base}.pkl')
            if os.path.exists(out_npz) and os.path.exists(out_pkl):
                continue  # already done
            tasks.append((img, seg, target_spacing, out_npz, out_pkl))

        if tasks:
            print(f"Preprocessing {len(tasks)} cases for {split} split...")
            # 使用 imap_unordered 实时更新进度条
            with Pool(processes=num_workers) as pool:
                results = pool.imap_unordered(_preprocess_wrapper, tasks)
                # 用 tqdm 包装迭代器
                for _ in tqdm(results, total=len(tasks), desc=f"Preprocessing {split}"):
                    pass
        else:
            print(f"All cases already preprocessed for {split} split.")

# --------------------  Dataset 类 --------------------
class PreprocessedDataset(torch.utils.data.Dataset):
    def __init__(self, preprocessed_dir, split='train'):
        self.preprocessed_dir = os.path.join(preprocessed_dir, split)
        self.files = sorted(glob.glob(os.path.join(self.preprocessed_dir, '*.npz')))
        assert len(self.files) > 0, f"No npz files found in {self.preprocessed_dir}"

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        npz_path = self.files[idx]
        data = np.load(npz_path)
        img = data['data'].astype(np.float32)   # (1, D, H, W)
        seg = data['seg'].astype(np.int64) if 'seg' in data and data['seg'].size > 0 else None
        return {'image': img, 'label': seg}

# -------------------- data_loader --------------------
def data_loader(args):
    """返回训练/验证的 dataset 对象（直接使用预处理的 npz）"""
    root_dir = '/home/hm/cyf/Dataset254_aortic'
    dataset = args.dataset
    if dataset == 'aorta':
        out_classes = 3
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    preprocessed_dir = args.preprocessed_dir
    if args.mode in ('train', 'validation'):
        train_ds = PreprocessedDataset(preprocessed_dir, split='train')
        val_ds = PreprocessedDataset(preprocessed_dir, split='val')
        return train_ds, val_ds, out_classes
    elif args.mode == 'test':
        test_ds = PreprocessedDataset(preprocessed_dir, split='test')
        return test_ds, out_classes

# --------------------  data_transforms --------------------
def data_transforms(args):
    """返回训练和验证的 transforms"""
    img_size = args.img_size
    crop_samples = args.crop_sample if args.mode in ('train', 'validation') else None

    # 训练变换：随机裁剪 + 数据增强
    train_transforms = Compose([
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=img_size,
            pos=1,
            neg=1,
            num_samples=crop_samples,
            image_key="image",
            image_threshold=0,
            allow_smaller=True
        ),
        ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=img_size, mode='constant'),
        RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.10),
        RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.10),
        RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.10),
        RandRotate90d(keys=["image", "label"], prob=0.10, max_k=3),
        RandShiftIntensityd(keys=["image"], offsets=0.10, prob=0.50),
        RandAffined(
            keys=['image', 'label'],
            mode=('bilinear', 'nearest'),
            prob=0.5,
            spatial_size=img_size,
            rotate_range=(0, 0, np.pi / 30),
            scale_range=(0.1, 0.1, 0.1)
        ),
        ToTensord(keys=["image", "label"]),
    ])

    # 验证变换：只转 Tensor（不做任何空间修改）
    val_transforms = Compose([
        ToTensord(keys=["image", "label"]),
    ])

    if args.mode in ('train', 'validation'):
        print('Cropping {} sub-volumes for training!'.format(str(crop_samples)))
        print('Performed Data Augmentations for all samples!')
        return train_transforms, val_transforms
    else:
        return val_transforms, val_transforms