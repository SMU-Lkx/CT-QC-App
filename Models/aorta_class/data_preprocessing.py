# coding=utf-8
"""
数据预处理
"""
import argparse
import os
import math
import random
import pickle
import pandas as pd
from tqdm import tqdm
import skimage.measure as measure
import cc3d
from collections import Counter
from scipy.ndimage import binary_dilation
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from monai.transforms import Compose, Rand3DElasticd, SpatialPadd, RandAdjustContrastd, RandGaussianNoised, ToTensord, RandFlipd, GibbsNoise
from Nii_utils import *


def PAD(img, SIZE, constant=0):
    d_size, h_size, w_size = img.shape
    d_size = SIZE[0] - d_size
    h_size = SIZE[1] - h_size
    w_size = SIZE[2] - w_size
    d_size = max(0, d_size)
    h_size = max(0, h_size)
    w_size = max(0, w_size)
    # D H W  # padding(W H D)
    img = F.pad(img, (
        math.floor(w_size / 2), math.ceil(w_size / 2),
        math.floor(h_size / 2), math.ceil(h_size / 2),
        math.floor(d_size / 2), math.ceil(d_size / 2)),
                "constant", constant)  # effectively zero padding
    return img

# 重点 注意维度顺序
def random_crop_with_mask(volume, MASK, name, patch_size, rand=False, rate=None):
    if volume.shape[0] < patch_size[0]:
        volume = PAD(torch.tensor(volume), patch_size, constant=np.min(volume)).numpy()
        MASK = PAD(torch.tensor(MASK), patch_size, constant=0).numpy()
        # print(name, 'padding!!!!!!!!!!')
    mask_size, mask_point = mask_decoder(MASK, name)
    # 若mask_size大于patch_size，裁剪mask，更新mask原点
    flag = mask_size > patch_size
    new_mask_size = patch_size * flag + mask_size * ~flag  # 新mask的size一定小于原mask size
    differential = new_mask_size - mask_size  # differential不大于0
    # patch原点在p1和p2间采样 p1受原图像原点和
    # print(name, mask_point)
    mask_point_new = mask_point - (differential / 2).round().astype(np.int_)  # 调整处理后的mask_point
    # print(mask_point_new)
    image_size = np.array(volume.shape)
    # patch_size - mask_size
    p1 = np.max([[0., 0., 0.], mask_point_new + new_mask_size - patch_size], axis=0)
    # 保证patch位于左上，mask位于patch里右下时，整个patch不会取到小于[0，0，0]的位置
    p2 = np.min([mask_point_new, image_size - patch_size], axis=0)  # 保证patch位于右下，mask位于patch里左上时，整个patch不会取到大于img的位置
    # print(p1, p2)
    if rand:
        if rate is None:
            z, x, y = np.random.uniform(p1, p2).round().astype(np.int_)
            rate = ((z, x, y) - p1) / (p2 - p1)
            rate[np.isnan(rate)] = 0
        else:
            z, x, y = (p1 + (p2 - p1) * rate).round().astype(np.int_)
            rate = None
    else:
        z, x, y = np.ceil((p1+p2)/2).astype(np.int_)
        rate = None
    patch = volume[z:z + patch_size[0], x:x + patch_size[1], y:y + patch_size[2]]
    MASK_patch = MASK[z:z + patch_size[0], x:x + patch_size[1], y:y + patch_size[2]]
    assert patch.shape[0] == patch_size[0]
    assert patch.shape[1] == patch_size[1]
    assert patch.shape[2] == patch_size[2]
    return patch, MASK_patch, rate
# 维度
'''联通区域重顺序赋值label，num个区域
import numpy as np
x = np.array([[2, 2, 0, 0],
              [2, 0,100,10],
              [0,11, 0, 0]])
label, num = measure.label(x, return_num=True)        ----x----              ---label---     ---num---
print(f'----x----\n{x}')                             [[  2   2   0   0]     [[1 1 0 0]         4
print(f'---label---\n{label}')                        [  2   0 100  10]     [1 0 2 3]
print(f'---num---\n{num}')                            [  0  11   0   0]]    [0 4 0 0]]'''


"""def mask_decoder(mask, patient):
    label, num = measure.label(mask, return_num=True)
    region = measure.regionprops(label)

    if num != 1:
        region = sorted(region, key=lambda x: x.area, reverse=True)  # 倒序
        print(f'Multi-regions detected in {patient}, the second largest area {region[1].area}!')
    z1, y1, x1, z2, y2, x2 = region[0].bbox
    mask_size = [z2 - z1, y2 - y1, x2 - x1]
    mask_point = [z1, y1, x1]
    return np.array(mask_size), np.array(mask_point)"""

"""保留最大联通区域，精准分割病灶"""
def mask_decoder(mask, patient):
    region = cc3d.connected_components(mask, connectivity=26)
    if len(np.unique(region)) > 2:
        mask = binary_dilation(mask, iterations=3)
        region = cc3d.connected_components(mask, connectivity=26)
        c = Counter(list(region.flatten()))
        largest_region_label = max(c, key=lambda k: c[k] if k != 0 else -1)
        # 创建一个新的掩码，仅包含最大的连通域（其它置0）
        mask = np.where(region == largest_region_label, 1, 0)
        # print(f'Multi-regions detected in {patient}, the area {c}, keep {np.sum(mask)}!')
        # 返回新的掩码
    try:
        z, x, y = mask.nonzero()
        z1, z2 = np.min(z), np.max(z)
        x1, x2 = np.min(x), np.max(x)
        y1, y2 = np.min(y), np.max(y)
    except:
        print(patient, 'mask.nonzero:', mask.nonzero())

    mask_size = [z2 - z1, x2 - x1, y2 - y1]
    mask_point = [z1, x1, y1]
    return np.array(mask_size), np.array(mask_point)


# 先load所有图像和roi,对roi进行measure
# 在线随机crop

class CA_dataset_single(Dataset):
    def __init__(self, data_dir, label_file, patch_size, cross_val=None, fold=0, dataset="train", mode='zscore', min_max=(-1000, 3000), preloading=False, single_modal='Arterial', clinical=False,  radiomics=False, other_dim=0):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.mode = mode
        self.min_maxA = self.min_maxV = min_max
        self.all_meanA = self.all_stdA = self.all_meanV = self.all_stdV = None
        self.radiomics = radiomics
        self.clinical = clinical
        self.radiomics_features = []
        self.clinical_chars = []
        # self.dataset = 'Tr'  # train and val dataset belong to the same folder, regarded as the same dataset when loading the data
        single_modal_dic = {'Venous': 'Dataset527_Rectal_Cancer_2023_Venous',
                           'Arterial': 'Dataset525_Rectal_Cancer_2023_Arterial',
                            'null':''}
        self.modal = single_modal_dic[single_modal]

        if self.mode == 'zscore_inallmask':
            with open('./data/preprocess/norm_all_in_ROI.pkl', 'rb') as file:
                # 使用pickle.load()来读取数据
                data = pickle.load(file)
                self.all_meanA = data[self.modal]['mean']
                self.all_stdA = data[self.modal]['std']
                self.min_maxA = (data[self.modal]['percentile_00_5'], data[self.modal]['percentile_99_5'])

        if self.mode == 'PLMapping':
            assert min_max[0] != -1000 and min_max[1] != 3000, print('Wrong min_max of PLMapping!')

        self.aug = dataset.lower() == "train"   # self.aug = False 只有train才数据增强

        self.labels_dict = pickle.load(open(label_file, 'rb'))
        names_list = sorted(pickle.load(open(cross_val, 'rb'))[f'fold{fold}'][dataset])


        if self.radiomics:
            Radiomics_features_pd = pd.read_csv(f"/home/zky/pytorch_3D_classification/data/{self.dataset}_radiomics_features.csv")

        self.labels_list = []
        self.names_list = []
        self.preloading = preloading
        # print(f'Attention !! preloading:{preloading}')
        self.Image = []
        self.Image_mask = []

        # count = 0
        print(f'Loading {dataset} data...')
        for name in tqdm(names_list):
            # count += 1
            # if count > 8:
            #     break
            # if os.path.exists(os.path.join(self.data_dir, self.modal, f'imagesTr_resample_patch_bao', name+'_0000.nii.gz')) and name!='LI_HUI_PING-CT00095604':
            #     self.labels_list.append(self.labels_dict[name]['label'])
            #     self.names_list.append(name)
            # else:
            #     print(f"Wrong !!!  {name} not exist!!!")
            #     continue

            if self.radiomics:
                radiomics_features = Radiomics_features_pd[Radiomics_features_pd["name"] == name].values[:, 1:]
                self.radiomics_features.append(torch.tensor(np.asarray(radiomics_features, dtype=np.float32)).squeeze(0))
            else:
                self.radiomics_features.append(0)

            if self.clinical and other_dim==4:
                self.clinical_chars.append(torch.tensor([self.labels_dict[name]['SEX'],
                                                         self.labels_dict[name]['SLIME'],
                                                         self.labels_dict[name]['LOCATION'] - 1,
                                                         self.labels_dict[name]['Age_zscore']]).squeeze(0))
            elif self.clinical and other_dim == 10:

                self.clinical_chars.append(torch.tensor([self.labels_dict[name]['SEX'],
                                                         self.labels_dict[name]['SLIME'],
                                                         self.labels_dict[name]['LOCATION'] - 1,
                                                         self.labels_dict[name]['Age_zscore'],
                                                         self.labels_dict[name]['CEA'],
                                                         self.labels_dict[name]['CA199'],
                                                         self.labels_dict[name]['T'],
                                                         self.labels_dict[name]['N'],
                                                         self.labels_dict[name]['G'],
                                                         self.labels_dict[name]['LVI']]).squeeze(0))
            else:
                self.clinical_chars.append(0)

                # 根据标签确定数据所在的类别文件夹
                label = self.labels_dict[name]['label']
                class_folder = str(label)  # 0, 1, 或 2

                patient_folder = os.path.join(self.data_dir, class_folder, name)
                image_path = os.path.join(patient_folder, 'NC.nii.gz')
                mask_path = os.path.join(patient_folder, 'Body_mask.nii.gz')

                if os.path.exists(image_path) and os.path.exists(mask_path):
                    self.labels_list.append(label)
                    self.names_list.append(name)
                else:
                    print(f"Warning: {name} not found at {image_path} or {mask_path}!")
                    continue

                if self.preloading:
                    Image, _, _, _ = NiiDataRead(image_path)
                    Image_mask, _, _, _ = NiiDataRead(mask_path)

                    Image = normalization_standardization(self.mode, Image, MASK=Image_mask,
                                                          clip_range=self.min_max)

                    self.Image.append(Image)
                    self.Image_mask.append(Image_mask)

        print(f'{dataset} - Total samples: {len(self.names_list)}, Labels: {dict(Counter(self.labels_list))}')
        self.num = len(self.names_list)

        #     if self.preloading:
        #         Image, _, _, _ = NiiDataRead(
        #             os.path.join(self.data_dir, self.modal, f'imagesTr_resample_patch_bao',  name + '_0000.nii.gz'))
        #         Image_mask, _, _, _ = NiiDataRead(
        #             os.path.join(self.data_dir, self.modal, f'labelsTr_resample_patch_bao', name + '.nii.gz'))
        #
        #         Image = normalization_standardization(self.mode, Image, MASK=Image_mask,
        #                                                  clip_range=self.min_maxA, all_mean=self.all_meanA,
        #                                                  all_std=self.all_stdA)
        #
        #         # Image_patch, Image_mask_patch = random_crop_with_mask(Image, Image_mask, name,
        #         #                                                             self.patch_size, rand=self.aug)
        #         # Venous_patch, Venous_mask_patch = random_crop_with_mask(Venous, Venous_mask, name, self.patch_size,
        #         #                                                         rand=self.aug)
        #         self.Image.append(Image)
        #         self.Image_mask.append(Image_mask)
        #
        #
        # print('label1', sum(self.labels_list), 'label_all', len(self.labels_list))
        # self.num = len(self.names_list)

        prob = 0.2
        """self.transforms_Intensity = Compose([
            RandScaleIntensityFixedMean(prob=prob, factors=0.2, fixed_mean=True, preserve_range=False),  # 固定均值的按比例缩放
            SavitzkyGolaySmooth(window_length=3, order=1, axis=1, mode='zeros'),
            RandGaussianSharpen(sigma1_x=(0.2, 0.5), sigma1_y=(0.2, 0.5), sigma1_z=(0.2, 0.5), sigma2_x=0.1,
                                sigma2_y=0.1, sigma2_z=0.1, alpha=(10.0, 30.0), approx='erf', prob=prob),
            RandGaussianNoise(prob=prob, mean=0.0, std=0.05),
            RandAdjustContrast(prob=prob, gamma=(0.5, 1), invert_image=False, retain_stats=False),
            # RandHistogramShift(num_control_points=3, prob=prob),
            # GibbsNoise(alpha=0.5)  # MRI 伪影
        ])"""
        self.transforms_Shape = Compose([
            # Rand3DElasticd(keys=["img", "seg"], sigma_range=(0, 2), magnitude_range=(0, 2), spatial_size=(256, 256),
            #                rotate_range=(np.pi / 360 * 10, np.pi / 360 * 10, np.pi / 360 * 10),
            #                scale_range=(0.2, 0.2, 0.2),
            #                padding_mode="border",  # "zeros" "border" "reflection"
            #                mode='nearest',
            #                prob=prob),
            RandFlipd(keys=["img", "seg"], prob=prob, spatial_axis=0),  # up down
            RandFlipd(keys=["img", "seg"], prob=prob, spatial_axis=1),  # left right
            # ToTensord(keys=["img", "seg"])
        ])

    def __getitem__(self, index):
        label = self.labels_list[index]
        radiomics_feature = self.radiomics_features[index]
        clinical_char = self.clinical_chars[index]
        name = self.names_list[index]
        if self.preloading:
            Image = self.Image[index]
            Image_mask = self.Image_mask[index]
        else:
            class_folder = str(label)
            Image, _, _, _ = NiiDataRead(os.path.join(self.data_dir, class_folder, name, 'NC.nii.gz'))
            Image_mask, _, _, _ = NiiDataRead(os.path.join(self.data_dir, class_folder, name, 'Body_mask.nii.gz'))
            Image = normalization_standardization(self.mode, Image, MASK=Image_mask,
                                                     clip_range=self.min_maxA, all_mean=self.all_meanA,
                                                     all_std=self.all_stdA)
        if self.aug:
            augmented = self.transforms_Shape({'img': Image, 'seg': Image_mask})
            Image = augmented['img']
            Image_mask = augmented['seg']

            """if self.mode == 'zscore':
                Arterial = normalization_standardization(self.mode, Arterial, MASK=Arterial_mask,
                                                         clip_range=self.min_maxA, all_mean=self.all_meanA,
                                                         all_std=self.all_stdA)
                Venous = normalization_standardization(self.mode, Venous, MASK=Venous_mask, clip_range=self.min_maxV,
                                                       all_mean=self.all_meanV, all_std=self.all_stdV)"""
            Image = np.array(Image)
            Image_mask = np.array(Image_mask)

        Image_patch, Image_patch_mask, _ = random_crop_with_mask(Image, Image_mask, name, self.patch_size, rand=self.aug, rate=None)

        # NiiDataWrite(
        #     f'/home/zky/pytorch_3D_classification/checkpoint/unimiss_tiny_0_cat_clinicalTrue_radiomicsFalse_4/{self.dataset}_{self.aug}_{name}_A.nii.gz',
        #     Image_patch, spacing, origin, direction)
        # NiiDataWrite(
        #     f'/home/zky/pytorch_3D_classification/checkpoint/unimiss_tiny_0_cat_clinicalTrue_radiomicsFalse_4/{self.dataset}_{self.aug}_{name}_V.nii.gz',
        #     Venous_patch, spacing, origin, direction)

        Image_patch = torch.tensor(Image_patch).unsqueeze(0)

        return {'image': Image_patch,
                'mask': Image_patch_mask,
                'label': torch.tensor(label, dtype=torch.long),
                'radiomics': radiomics_feature,
                'clinical': clinical_char,
                'name': name}
    def __len__(self):
        return self.num



class CA_dataset_single_test(Dataset):
    def __init__(self, data_dir, label_file, patch_size, cross_val=None, mode='zscore', min_max=(-1000, 3000), preloading=False, single_modal='Arterial', clinical=False,  radiomics=False, test_describe='z', other_dim=0):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.mode = mode
        self.min_maxA = self.min_maxV = min_max
        self.all_meanA = self.all_stdA = self.all_meanV = self.all_stdV = None
        self.radiomics = radiomics
        self.clinical = clinical
        self.radiomics_features = []
        self.clinical_chars = []
        # self.dataset = 'Ts'
        self.test_describe = test_describe
        single_modal_dic = {'Venous': 'Dataset527_Rectal_Cancer_2023_Venous',
                           'Arterial': 'Dataset525_Rectal_Cancer_2023_Arterial',
                            'null':''}
        self.modal = single_modal_dic[single_modal]
        if self.mode == 'zscore_inallmask':
            with open('./data/preprocess/norm_all_in_ROI.pkl', 'rb') as file:
                # 使用pickle.load()来读取数据
                data = pickle.load(file)
                self.all_meanA = data['Arterial']['mean']
                self.all_stdA = data['Arterial']['std']
                self.min_maxA = (data['Arterial']['percentile_00_5'], data['Arterial']['percentile_99_5'])
        if self.mode == 'PLMapping':
            assert min_max[0] != -1000 and min_max[1] != 3000, print('Wrong min_max of PLMapping!')
        self.labels_dict = pickle.load(open(label_file, 'rb'))
        names_list = sorted(pickle.load(open(cross_val, 'rb'))[f'test'])
        # names_list = sorted([i[:-7] for i in os.listdir(os.path.join(self.data_dir, 'Dataset527_Rectal_Cancer_2023_Venous', f'labelsTr_resample_patch_bao'))])


        if self.radiomics:
            Radiomics_features_pd = pd.read_csv(f"/home/zky/pytorch_3D_classification/data/{self.dataset}_radiomics_features.csv")

        self.labels_list = []
        self.names_list = []
        self.preloading = preloading
        print(f'Attention !! preloading:{preloading}')
        self.Image = []
        self.Image_mask = []

        # count = 0
        print('Loading test data...')
        for name in tqdm(names_list):
            # count += 1
            # if count > 64:
            #     break
            label = self.labels_dict[name]['label']
            class_folder = str(label)  # 0, 1, 或 2

            patient_folder = os.path.join(self.data_dir, class_folder, name)
            image_path = os.path.join(patient_folder, 'NC.nii.gz')
            mask_path = os.path.join(patient_folder, 'Body_mask.nii.gz')

            if os.path.exists(image_path) and os.path.exists(mask_path):
                self.labels_list.append(label)
                self.names_list.append(name)
            else:
                print(f"Warning: {name} not found at {image_path} or {mask_path}!")
                continue

            if self.radiomics:
                radiomics_features = Radiomics_features_pd[Radiomics_features_pd["name"] == name].values[:, 1:]
                self.radiomics_features.append(torch.tensor(np.asarray(radiomics_features, dtype=np.float32)).squeeze(0))
            else:
                self.radiomics_features.append(0)

            if self.clinical and other_dim==4:
                self.clinical_chars.append(torch.tensor([self.labels_dict[name]['SEX'],
                                                         self.labels_dict[name]['SLIME'],
                                                         self.labels_dict[name]['LOCATION'] - 1,
                                                         self.labels_dict[name]['Age_zscore']]).squeeze(0))
            elif self.clinical and other_dim == 10:

                self.clinical_chars.append(torch.tensor([self.labels_dict[name]['SEX'],
                                                         self.labels_dict[name]['SLIME'],
                                                         self.labels_dict[name]['LOCATION'] - 1,
                                                         self.labels_dict[name]['Age_zscore'],
                                                         self.labels_dict[name]['CEA'],
                                                         self.labels_dict[name]['CA199'],
                                                         self.labels_dict[name]['T'],
                                                         self.labels_dict[name]['N'],
                                                         self.labels_dict[name]['G'],
                                                         self.labels_dict[name]['LVI']]).squeeze(0))
            else:
                self.clinical_chars.append(0)


            if self.preloading:
                Image, _, _, _ = NiiDataRead(image_path)
                Image_mask, _, _, _ = NiiDataRead(mask_path)

                Image = normalization_standardization(self.mode, Image, MASK=Image_mask,
                                                         clip_range=self.min_maxA, all_mean=self.all_meanA,
                                                         all_std=self.all_stdA)

                # Image_patch, Image_mask_patch = random_crop_with_mask(Image, Image_mask, name,
                #                                                             self.patch_size, rand=self.aug)
                # Venous_patch, Venous_mask_patch = random_crop_with_mask(Venous, Venous_mask, name, self.patch_size,
                #                                                         rand=self.aug)
                self.Image.append(Image)
                self.Image_mask.append(Image_mask)


        print(f'Test - Total samples: {len(self.names_list)}, Labels: {dict(Counter(self.labels_list))}')
        self.num = len(self.names_list)

    def __getitem__(self, index):
        label = self.labels_list[index]
        radiomics_feature = self.radiomics_features[index]
        clinical_char = self.clinical_chars[index]
        name = self.names_list[index]
        if self.preloading:
            Image = self.Image[index]
            Image_mask = self.Image_mask[index]
        else:
            class_folder = str(label)
            Image, _, _, _ = NiiDataRead(os.path.join(self.data_dir, class_folder, name, 'NC.nii.gz'))
            Image_mask, _, _, _ = NiiDataRead(os.path.join(self.data_dir, class_folder, name, 'Body_mask.nii.gz'))
            Image = normalization_standardization(self.mode, Image, MASK=Image_mask,
                                                     clip_range=self.min_maxA, all_mean=self.all_meanA,
                                                     all_std=self.all_stdA)
        Image_patch, Image_patch_mask, _ = random_crop_with_mask(Image, Image_mask, name, self.patch_size, rate=None)

        # NiiDataWrite(
        #     f'/home/zky/pytorch_3D_classification/checkpoint/unimiss_tiny_0_cat_clinicalFalse_radiomicsFalse_0/{self.dataset}_{name}_A.nii.gz',
        #     Arterial_patch, spacing, origin, direction)
        # NiiDataWrite(
        #     f'/home/zky/pytorch_3D_classification/checkpoint/unimiss_tiny_0_cat_clinicalFalse_radiomicsFalse_0/{self.dataset}_{name}_V.nii.gz',
        #     Venous_patch, spacing, origin, direction)

        Image_patch = torch.tensor(Image_patch).unsqueeze(0)

        return {'image': Image_patch,
                'mask': Image_patch_mask,
                'label': torch.tensor(label, dtype=torch.long),
                'radiomics': radiomics_feature,
                'clinical': clinical_char,
                'name': name}

    def __len__(self):
        return self.num


def randomcrop_Npatch(crop_size, volume, mask):
    this_frame = crop_size
    img = volume
    zz, xx, yy = np.where(mask > 0)
    # zz, xx, yy = np.where(ct_mask > 0.5)
    ct_mask_rectangle = np.zeros(mask.shape)

    ct_mask_rectangle[np.min(zz):(np.max(zz) + 1), np.min(xx):(np.max(xx) + 1), np.min(yy):(np.max(yy) + 1)] = 1
    # non_zero_z, non_zero_x, non_zero_y = np.where(ct_mask == 1)  # irregular shape
    non_zero_z, non_zero_x, non_zero_y = np.where(ct_mask_rectangle == 1)  # rectangle shape

    non_zero_num = non_zero_x.shape[0]

    patch_index = random.sample(range(0, non_zero_num), 1)
    patch_volume = np.zeros([this_frame[0], this_frame[1], this_frame[2]]).astype(np.float32)
    patch_mask = np.zeros([this_frame[0], this_frame[1], this_frame[2]]).astype(np.int_)

    z_med = non_zero_z[patch_index]
    x_med = non_zero_x[patch_index]
    y_med = non_zero_y[patch_index]
    z_frame_size = int(this_frame[0] / 2)
    x_frame_size = int(this_frame[1] / 2)
    y_frame_size = int(this_frame[2] / 2)

    if z_med < z_frame_size:
        z_this_min = 0
        z_this_max = z_frame_size * 2
    elif z_med + z_frame_size > img.shape[0]:
        z_this_max = img.shape[0]
        z_this_min = z_this_max - this_frame[0]
    else:
        z_this_min = z_med - z_frame_size
        z_this_max = z_med + z_frame_size

    if x_med < x_frame_size:
        x_this_min = 0
        x_this_max = x_frame_size * 2
    elif x_med + x_frame_size > img.shape[1]:
        x_this_max = img.shape[1]
        x_this_min = x_this_max - this_frame[1]
    else:
        x_this_min = x_med - x_frame_size
        x_this_max = x_med + x_frame_size

    if y_med < y_frame_size:
        y_this_min = 0
        y_this_max = y_frame_size * 2
    elif y_med + y_frame_size > img.shape[2]:
        y_this_max = img.shape[2]
        y_this_min = y_this_max - this_frame[2]
    else:
        y_this_min = y_med - y_frame_size
        y_this_max = y_med + y_frame_size
    z_this_min, z_this_max = int(z_this_min), int(z_this_max)
    x_this_min, x_this_max = int(x_this_min), int(x_this_max)
    y_this_min, y_this_max = int(y_this_min), int(y_this_max)
    patch_volume[:, :, :] = volume[z_this_min: z_this_max, x_this_min: x_this_max, y_this_min: y_this_max]
    patch_mask[:, :, :] = mask[z_this_min: z_this_max, x_this_min: x_this_max, y_this_min: y_this_max]
    patch_volume = torch.tensor(patch_volume).unsqueeze(0)
    patch_mask = torch.tensor(patch_mask).unsqueeze(0)
    return patch_volume, patch_mask


if __name__ == '__main__':
    print('-')