# coding=utf-8
# AppV3_Xinyi/Transforms.py
"""
图像预处理
"""
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform

# -------- 预处理管道组合 --------
class Compose:
    """轻量级预处理管道组合器，完全替代 torchvision.transforms.Compose"""
    def __init__(self, transforms):
        """
        初始化预处理管道
        :param transforms: 预处理函数或可调用对象组成的列表
        """
        self.transforms = transforms

    def __call__(self, img):
        """顺序应用所有预处理函数"""
        for t in self.transforms:
            img = t(img)
        return img

    def __repr__(self):
        """返回管道的可读表示"""
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n'
            format_string += f'    {t}'
        format_string += '\n)'
        return format_string


# -------- 调整窗宽窗位（albumentations） --------
class AdjustWindow_A(ImageOnlyTransform):
    def __init__(self, window_width, window_center, always_apply=True):
        """
        :param window_width: 窗宽
        :param window_center: 窗位
        """
        super().__init__(always_apply)
        self.window_width = window_width
        self.window_center = window_center

    def apply(self, image, **params):
        """
        基于NumPy数据调整窗宽窗位
        :param image: NumPy数组格式的原始像素数据
        :return: 调整后的图像(numpy格式)
        """
        min_value = self.window_center - (self.window_width / 2)
        max_value = self.window_center + (self.window_width / 2)

        # 确保图像是浮点类型以便计算
        image = image.astype(np.float32)

        # 截断超出窗宽范围的值
        adjusted_image = np.clip(image, min_value, max_value)

        # 归一化到0-255
        adjusted_image = ((adjusted_image - min_value) / self.window_width) * 255

        # 转换为uint8并保持单通道
        return adjusted_image.astype(np.uint8)

    def get_transform_init_args_names(self):
        return "window_width", "window_center"


class AdjustWindowTransform(ImageOnlyTransform):
    def __init__(self, window_width, window_center, always_apply=True):
        """
        :param window_width: 窗宽
        :param window_center: 窗位
        """
        super().__init__(always_apply)
        self.window_width = window_width
        self.window_center = window_center

    def apply(self, image, **params):
        """
        基于NumPy数据调整窗宽窗位
        :param image: NumPy数组格式的原始像素数据
        :return: 调整后的图像(numpy格式)
        """
        min_value = self.window_center - (self.window_width / 2)
        max_value = self.window_center + (self.window_width / 2)

        # 确保图像是浮点类型以便计算
        image = image.astype(np.float32)

        # 截断超出窗宽范围的值
        adjusted_image = np.clip(image, min_value, max_value)

        # 避免除零
        if self.window_width <= 0:
            normalized = np.zeros_like(adjusted_image)
        else:   # 归一化到0-255
            normalized = ((adjusted_image - min_value) / self.window_width) * 255

        # 转换为uint8并保持单通道
        return normalized.astype(np.uint8)

    def get_transform_init_args_names(self):
        return "window_width", "window_center"


# -------- 轴向的最大密度投影图 --------
class MIP:
    def __init__(self, axis=2):
        """
        初始化最大密度投影类
        :param axis: 沿哪个轴进行投影，默认为0（即Z轴）
        """
        self.axis = axis

    def __call__(self, image):
        """
        对输入的3D图像进行最大密度投影
        :param image: 输入的3D图像，形状为 (depth, height, width)
        :return: 投影后的2D图像，形状为 (height, width)
        """
        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise ValueError("输入图像必须是3D NumPy数组")

        # 沿指定轴进行最大密度投影
        projected_image = np.max(image, axis=self.axis)

        return projected_image


# -------- 非目标CT值置0 --------
class Seg2Zero:
    def __init__(self, threshold=200):
        """
        Args:
            threshold (int): HU值阈值，高于此值的像素被视为目标组织(骨头约200以上)
        """
        self.threshold = threshold

    def __call__(self, image_array):
        """
        Args:
            image_array (np.ndarray): 3D DICOM数据数组 (depth, height, width)

        Returns:
            np.ndarray: 处理后的3D数组，非骨区域置0
        """
        # 创建骨组织掩码
        mask = image_array >= self.threshold
        # 创建非骨组织掩码
        # mask = image_array <= self.threshold # todo

        # 应用掩码：保留骨组织，其他区域置0
        processed_image = image_array * mask

        # 缩放并转换为8位图像（0-255范围）
        processed_image = np.clip(processed_image, 0, 3071)

        # 防止除以 0 或空图
        max_v = processed_image.max()
        if max_v > 0:
            processed_image = (processed_image / max_v) * 255
        else:
            processed_image = np.zeros_like(processed_image)

        # 确保没有 NaN / Inf
        processed_image = np.nan_to_num(processed_image, nan=0.0, posinf=0.0, neginf=0.0)
        return processed_image.astype(np.uint8)


# -------- albumentations自定义变换函数 --------
def fix_data_format(x, **kwargs):
    return np.array(x).squeeze().astype(np.float32)

def ensure_channel_dim(x, **kwargs):
    return x if x.ndim == 3 else np.expand_dims(x, -1)

def to_chw(x, **kwargs):
    return np.transpose(x, (2, 0, 1))

def repeat_3ch(img, **kwargs):
    """
    将单通道图像复制为3通道 (CHW格式)
    img: [C, H, W], 假设 C=1
    返回: [3, H, W]
    """
    if img.shape[0] == 1:
        return np.repeat(img, 3, axis=0)
    return img