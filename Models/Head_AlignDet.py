# coding=utf-8
# Models/Head_AlignDet.py
"""
调用摆位不正识别模型,检测是否存在摆位不正。
"""
import torch
import torch.nn as nn
import torchvision.models as models
import os
from AppV4_Cloud.Transforms import MIP, fix_data_format,ensure_channel_dim, to_chw
import albumentations as A

class HEAD_MisAlgDet:
    """
    摆位不正识别类。(使用最大密度投影图)
    """
    def __init__(self):
        super(HEAD_MisAlgDet, self).__init__()
        # 载入模型
        self.model = models.resnet18()
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(int(num_features), 2)
            )
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'model_weights',
                                  '250807_ResNet18(MissAlign_Atrans)_last_model_k=1.pth')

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
            # 中心裁剪 (使用高度和宽度参数)
            A.CenterCrop(height=448, width=448),
            # 调整大小 (使用双线性插值)
            A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
            # 像素归一化 (注意: 假设输入值范围[0,255])
            A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
            # 转换为 CHW 格式
            A.Lambda(image=to_chw),
        ])

        self.mip = MIP(axis=0)  # 创建最大密度投影实例,0=沿z轴投影[z,x,y]

        # 结果
        self.classes = ['Norm', 'MissAlign']

    def pred(self, data):
        # 应用最大密度投影
        image_mip = self.mip(data)
        x = self.t(image=image_mip)['image']

        with torch.no_grad():
            logits = self.model(torch.tensor(x).unsqueeze(0))  # 添加批次维度

        _, pred = torch.max(logits, 1)

        return {
            "pred": pred.item(),
            "pred_cls": self.classes[pred.item()],
        }
