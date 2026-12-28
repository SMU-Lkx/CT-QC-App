# coding=utf-8
# Models/Chest_AlignDet.py
"""
摆位不正顶检测。采用如下方法：
1.  设置骨组织阈值，将低于骨组织阈值的体素置0，得到骨骼数据。
2.  基于骨骼数据应用轴向最大密度投影，得到最大骨密度投影图。
3.  通过最大骨密度投影图，模型能清晰辨认胸骨与脊柱骨是否垂直对齐。
"""
import time
import io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.models as models
import albumentations as A
import os
from AppV4_Cloud.Transforms import Seg2Zero, MIP, fix_data_format, ensure_channel_dim, to_chw
import numpy as np


class MisAlgDet:
    """
    摆位不正识别类。(使用最大密度投影图)
    """
    def __init__(self):
        super(MisAlgDet, self).__init__()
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
                                  '250728_ResNet18(MissAlign_albumentations)_last_model_k=2.pth')

        # 加载模型
        self.model.load_state_dict(torch.load(model_path, map_location='cpu')['state_dict'])
        self.model.eval()

        # 准备数据预处理
        self.bone_seg = Seg2Zero(threshold=200)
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
        self.classes = ['正常', '摆位不正']

    def pred(self, data):
        image_bone = self.bone_seg(data)  # 将骨头以外的区域置0
        self.image_mip = self.mip(image_bone)  # 获取同时记录最大骨密度投影图
        image_t = self.t(image=self.image_mip)['image']  # 中心裁剪、Resize、归一化

        x = torch.tensor(np.expand_dims(image_t, 0))  # 添加batch维度并转张量

        with torch.no_grad():
            logits = self.model(x)

        _, pred = torch.max(logits, 1)

        return {
            "pred": pred.item(),
            "预测结果": self.classes[pred.item()],
            "MIP": self.image_mip,
        }

    def show(self):
        # 获取横断面图像的尺寸
        axial_height, axial_width = self.image_mip.shape

        # 创建横断面图像，设置画布尺寸为图像尺寸的1.0倍
        fig_axial, ax_axial = plt.subplots(figsize=(axial_width * 1.0 / 100, axial_height * 1.0 / 100))
        fig_axial.patch.set_facecolor('black')  # 设置整个画布的背景色为黑色
        ax_axial.imshow(self.image_mip, cmap='gray', aspect='auto')

        ax_axial.axis('off')
        fig_axial.tight_layout()  # 调整布局，使图像尽量铺满整个画布

        # 保存matplotlib图像为字节流而不是转换为QImage
        buffer_axial = io.BytesIO()
        fig_axial.savefig(buffer_axial, format='png')
        buffer_axial.seek(0)

        # 关闭图像
        plt.close(fig_axial)

        return {
            "img": buffer_axial.getvalue(),  # 返回字节流而不是QPixmap
        }


# -------- 用于Debug --------
if __name__ == "__main__":
    from AppV3_Xinyi.DcmProcessor import load_dcm_data
    from pathlib import Path
    start_time = time.time()

    # -------- 标签=摆位正常 --------
    dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai11\34\LUNG'

    # -------- 标签=摆位不正 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\zhusha3\36\LUNG'

    # 载入数据
    data, metadata, file_list = load_dcm_data(Path(dcm_path))

    # 实例化模型
    model = MisAlgDet()
    # 调用模型预测
    result = model.pred(data)

    # -------- 可视化结果 --------
    # 获取最大骨密度投影图
    img_mip = result['MIP']

    # 绘图展示
    plt.figure()
    plt.imshow(img_mip , cmap='gray')
    pid = dcm_path.split('All\\')[-1].replace('/', '_')
    plt.title(pid)
    plt.tight_layout()
    plt.show()

    end_time = time.time()

    print(f"预测结果：{result['预测结果']}")
    print(f"耗时：{end_time - start_time:.4f} sec")
