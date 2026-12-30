# coding=utf-8
"""
辅助函数
"""
import SimpleITK as sitk
import numpy as np
from os.path import join
import skimage.measure as measure
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def NiiDataRead(path):
    nii = sitk.ReadImage(path)
    spacing = nii.GetSpacing()  # [x,y,z]
    volumn = sitk.GetArrayFromImage(nii)  # [z,y,x]
    origin = nii.GetOrigin()
    direction = nii.GetDirection()

    spacing_x = spacing[0]
    spacing_y = spacing[1]
    spacing_z = spacing[2]

    spacing_ = np.array([spacing_z, spacing_y, spacing_x])
    return volumn.astype(np.float32), spacing_.astype(np.float32), origin, direction


def NiiDataWrite(save_path, volumn, spacing, origin, direction, as_type=np.float32):
    spacing = spacing.astype(np.float64)
    raw = sitk.GetImageFromArray(volumn[:, :, :].astype(as_type))
    spacing_ = (spacing[2], spacing[1], spacing[0])
    raw.SetSpacing(spacing_)
    raw.SetOrigin(origin)
    raw.SetDirection(direction)
    sitk.WriteImage(raw, save_path)


def save_checkpoint(model, name):
    if isinstance(model, nn.DataParallel):
        torch.save(model.module.state_dict(), name)
    else:
        torch.save(model.state_dict(), name)


def normalization_standardization(mode, IMAGE, MASK=None, clip_range=None, all_mean=None, all_std=None):
    if mode == 'norm':
        if clip_range == None:
            p0, p995 = np.percentile(IMAGE, (0, 99.5))
            IMAGE = np.clip(IMAGE, p0, p995)
            IMAGE = (IMAGE - p0) / (p995 - p0)
        else:
            IMAGE = np.clip(IMAGE, clip_range[0], clip_range[1])
            IMAGE = (IMAGE - clip_range[0]) / (clip_range[1] - clip_range[0])
    elif mode == 'zscore_inallmask':
        IMAGE = np.clip(IMAGE, clip_range[0], clip_range[1])
        IMAGE = (IMAGE - all_mean) / all_std
    elif mode == 'zscore':
        mean = np.mean(IMAGE)
        std = np.std(IMAGE)
        IMAGE = (IMAGE - mean) / std
    elif mode == 'PLMapping':  # Piecewise_linear_mapping
        IMAGE = linear_mapping(IMAGE, (-1000, clip_range[0], clip_range[1], 3000), (0.2, 0.8))

    elif mode == 'norm_inmask':
        p0, p995 = np.percentile(IMAGE[MASK > 0], (0, 99.5))
        IMAGE = np.clip(IMAGE, p0, p995)
        IMAGE = (IMAGE - p0) / (p995 - p0)

    elif mode == 'zscore_inmask':
        mean = np.mean(IMAGE[MASK > 0])
        std = np.std(IMAGE[MASK > 0])
        IMAGE = (IMAGE - mean) / std

    else:
        print('Wrong!!!!!!!!!! The appropriate normalization method was not chosen')
    return IMAGE


def linear_mapping(image, origin_value, rescale_rate):
    # 分段线性映射
    min_val, mid1_val, mid2_val, max_val = origin_value
    rate1, rate2 = rescale_rate
    image = np.clip(image, min_val, max_val)

    slope1 = (mid1_val-min_val)
    slope2 = (mid2_val - mid1_val)
    slope3 = (max_val - mid2_val)

    mapped_image = (image - mid1_val) / slope2 * (rate2-rate1) + rate1
    mapped_image[image <= mid1_val] = (image[image <= mid1_val] - min_val)/slope1 * rate1
    mapped_image[image > mid2_val] = (image[image > mid2_val] - mid2_val) / slope3 * (1-rate2) + rate2

    return mapped_image


def reverse_linear_mapping(mapped_image, origin_value, rescale_rate):
    # 分段线性映射 映射到0~1
    min_val, mid1_val, mid2_val, max_val = origin_value
    rate1, rate2 = rescale_rate

    slope1 = (mid1_val - min_val)
    slope2 = (mid2_val - mid1_val)
    slope3 = (max_val - mid2_val)

    image = (mapped_image - rate1)/(rate2-rate1) * slope2 + mid1_val
    image[mapped_image <= rate1] = mapped_image[mapped_image <= rate1]/rate1 * slope1 + min_val
    image[mapped_image > rate2] = (mapped_image[mapped_image > rate2] - rate2)/(1-rate2) * slope3+ mid2_val

    return image


def mask_decoder(mask, patient):
    label, num = measure.label(mask, return_num=True)
    region = measure.regionprops(label)

    if num != 1:
        region = sorted(region, key=lambda x: x.area, reverse=True)  # 倒序
        print(f'Multi-regions detected in {patient}, the second largest area {region[1].area}!')
    z1, y1, x1, z2, y2, x2 = region[0].bbox
    mask_size = [z2 - z1, y2 - y1, x2 - x1]
    mask_point = [z1, y1, x1]
    return np.array(mask_size), np.array(mask_point)


def remove_character(input_str, char_to_remove):
    # 查找要删除的字符在输入字符串中的位置
    char_index = input_str.find(char_to_remove)

    # 如果找到了要删除的字符，则使用切片操作将其删除
    if char_index != -1:
        modified_str = input_str[:char_index] + input_str[char_index + 1:]
        return modified_str
    else:
        return input_str



def Figure1_lasso(model_lassoCV):
    MSEs = model_lassoCV.mse_path_
    MSEs_mean = np.apply_along_axis(np.mean, 1, MSEs)
    MSEs_std = np.apply_along_axis(np.std, 1, MSEs)
    plt.figure()  # dpi =300
    plt.errorbar(model_lassoCV.alphas_, MSEs_mean  # x，y数据，——对应
                 , yerr=MSEs_std  # y误差范围
                 , fmt="o"  # 数据点标记
                 , ms=3  # 数据点大小
                 , mfc="r"  # 数据点颜色
                 , mec="r"  # 数据点边缘颜色
                 , ecolor="lightblue"  # 误差棒颜色
                 , elinewidth=2  # 误差棒线宽
                 , capsize=4  # 误差棒边界线长度
                 , capthick=1)  # 误差棒边界线厚度
    plt.semilogx()
    plt.axvline(model_lassoCV.alpha_, color='black', ls="--")
    plt.xlabel('Lambda')
    plt.ylabel('MSE')
    ax = plt.gca()
    y_major_locator = plt.MultipleLocator(0.05)
    ax.yaxis.set_major_locator(y_major_locator)
    plt.savefig('Figure1_lasso.png')
    plt.show()


def Figure2_lasso(model_lassoCV, X_raw, y, alphas, cv=10, max_iter=100000):
    coefs = model_lassoCV.path(X_raw, y, alphas=alphas, cv=cv, max_iter=max_iter)[1].T
    plt.figure()
    plt.semilogx(model_lassoCV.alphas_, coefs, '-')
    plt.axvline(model_lassoCV.alpha_, color='black', ls="--")
    plt.xlabel('Lambda')
    plt.ylabel('Coefficients')
    plt.savefig('Figure2_lasso.png')
    plt.show()


def Save_Parameter(args):
    message = ''
    message += '----------------- Options ---------------\n'
    for k, v in sorted(vars(args).items()):
        if k=='data_split':
            continue
        message += '{:>25}: {:<30}\n'.format(str(k), str(v))
    message += '----------------- End -------------------\n'
    print(message)
    message += str(args.data_split)
    with open(join(args.model_dir, 'train_parameter.txt'), 'wt') as f:
        f.write(message)
        f.write('\n')
