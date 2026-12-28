# coding=utf-8
"""
调用漏扫识别模型,检测是否存在漏扫颅顶、颅中、颅底。
"""
import torch
import torchvision.models as models
import torch.nn as nn
import numpy as np
import os
from AppV4_Cloud.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindowTransform
import albumentations as A

class HEAD_MisAreDet_Top:
    """
    漏扫颅顶识别类。
    """
    def __init__(self):
        super(HEAD_MisAreDet_Top, self).__init__()
        self.crop_size = [256, 256]
        self.t = A.Compose([  # 不能裁剪、旋转、翻转
        AdjustWindowTransform(window_width=100, window_center=40),  # 添加窗宽窗位调整
        A.CenterCrop(height=self.crop_size[0], width=self.crop_size[1]),
    ])

    def pred(self, data):
        first_slice = data[0, :, :]  # 获取DICOM数据的颅顶横断面切片(通过dcm_processor.py确保索引0为头顶)
        processed_img = self.t(first_slice)
        # 将 PIL 图像转换回 NumPy 数组
        img_np = np.array(processed_img)
        # 统计中心裁剪 256x256 区域内非零像素点的数量
        non_zero_pixels_count = np.count_nonzero(img_np)

        result = "正常"  # 0=正常，1=漏扫颅顶
        if non_zero_pixels_count > (self.crop_size[0] * self.crop_size[1] * 0.30):
            result = "漏扫颅中"

        return {'pred': result}


class HEAD_MisAreDet_Mid:
    """
    漏扫颅中间识别类。
    """
    def __init__(self,):
        super().__init__()
        # 载入模型
        self.model = models.resnet18()
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.5),  # Dropout概率设为0.5，可根据需要调整
            nn.Linear(int(num_features), 2)
            )
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'model_weights',
                                  '250810_ResNet18(MissArea_Mid_Atrans)_last_model_k=2.pth')

        # 加载模型
        self.model.load_state_dict(torch.load(model_path, map_location='cpu')['state_dict'])
        self.model.eval()

        # 准备数据预处理
        self.t = A.Compose([
            # 确保单通道图像有正确的形状(H, W, 1)
            A.Lambda(
                image=fix_data_format,
                name='fix_data_format'
            ),
            # 确保通道维度
            A.Lambda(
                image=ensure_channel_dim,
                name='ensure_channel_dim'
            ),
            AdjustWindowTransform(window_width=100, window_center=40),
            # 调整大小 (使用双线性插值)
            A.Resize(height=512, width=512, interpolation=1),  # 1 = cv2.INTER_LINEAR
            # 像素归一化 (注意: 假设输入值范围[0,255])
            A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
            # 转换为 CHW 格式
            A.Lambda(image=to_chw),
        ])

        # 结果
        self.classes = ['Norm', 'MissArea_Top']

    def pred(self, data):
        # 提取正中矢状面
        mid_slice = data[:, :, data.shape[2] // 2]

        x = self.t(mid_slice)
        with torch.no_grad():
            logits = self.model(torch.tensor(x).unsqueeze(0))  # 添加批次维度

        _, pred = torch.max(logits, 1)

        return {
            "pred": pred.item(),
            "pred_cls": self.classes[pred.item()],
        }

class HEAD_MisAreDet_Bot:
    """
    漏扫颅底识别类。
    """
    def __init__(self,):
        super().__init__()
        # 载入模型
        self.model = models.resnet18()
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.5),  # Dropout概率设为0.5，可根据需要调整
            nn.Linear(int(num_features), 2)
            )
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'model_weights',
                                  '250809_ResNet18(MissArea_Bot_Atrans)_last_model_k=1.pth')

        # 加载模型
        self.model.load_state_dict(torch.load(model_path, map_location='cpu')['state_dict'])
        self.model.eval()

        # 准备数据预处理
        self.t = A.Compose([
            # 确保单通道图像有正确的形状(H, W, 1)
            A.Lambda(
                image=fix_data_format,
                name='fix_data_format'
            ),
            # 确保通道维度
            A.Lambda(
                image=ensure_channel_dim,
                name='ensure_channel_dim'
            ),
            AdjustWindowTransform(window_width=100, window_center=40),
            # 调整大小 (使用双线性插值)
            A.Resize(height=512, width=512, interpolation=1),  # 1 = cv2.INTER_LINEAR
            # 像素归一化 (注意: 假设输入值范围[0,255])
            A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
            # 转换为 CHW 格式
            A.Lambda(image=to_chw),
        ])

        # 结果
        self.classes = ['Norm', 'MissArea_Bot']

    def pred(self, data):
        # 提取正中矢状面
        mid_slice = data[:, :, data.shape[2] // 2]

        x = self.t(mid_slice)

        with torch.no_grad():
            logits = self.model(torch.tensor(x).unsqueeze(0))  # 添加批次维度

        _, pred = torch.max(logits, 1)

        return {
            "pred": pred.item(),
            "pred_cls": self.classes[pred.item()],
        }

