# coding=utf-8
# Models/Head_MotionDet.py
"""
调用颅脑运动伪影识别模型,检测是否存在颅脑运动伪影。
"""
import numpy as np
import matplotlib.pyplot as plt
import io
from pathlib import Path
import torch
import torch.nn as nn
import albumentations as A
from AppV4_Cloud.Transforms import (AdjustWindowTransform, fix_data_format, ensure_channel_dim, to_chw,
                                    AdjustWindow_A, repeat_3ch)
from Models.ABMIL import build_mil_model


def foreground_ratio(hu_slice: np.ndarray, air_thresh: int = -100):
    """计算前景占比（非空气像素比例）"""
    fg_mask = hu_slice > air_thresh
    return fg_mask.sum() / fg_mask.size


class Head_MotionDet:
    def __init__(self):
        super(Head_MotionDet, self).__init__()
        # -------- 模型设置 --------
        root = Path(__file__).parent.parent.resolve()
        self.classes = ['正常', '颅脑运动伪影'] # 预测类别
        abmil_path = f'{root}/model_weights/260210_ABMIL_EfficientNet_Motion_k=5_weights.pth'
        self.model = build_mil_model(arch='efficientnet_v2_s', class_num=len(self.classes), ckpt_path=str(abmil_path))

        self.model.eval()

        self.min_fg_ratio = 0.25  # 25%
        self.air_thresh = -100

        # 准备数据预处理
        self.t = A.Compose([
            AdjustWindow_A(window_width=100, window_center=50),  # 设置窗宽位 # todo
            A.Lambda(image=fix_data_format, name='fix_data_format'),  # 确保单通道图像有正确的形状(H, W, 1)
            A.Lambda(image=ensure_channel_dim, name='ensure_channel_dim'),  # 确保通道维度
            A.CenterCrop(height=448, width=448),  # 中心裁剪 (使用高度和宽度参数)
            # 调整大小 (使用双线性插值)
            A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
            A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),  # 像素归一化 (注意输入值范围[0,255])
            A.Lambda(image=to_chw),  # 转换为 CHW 格式
            A.Lambda(image=repeat_3ch, name='repeat_3ch'),  # 复制三通道适配预训练权重
        ])

    def pred(self, data):
        # 确保是 numpy array
        if isinstance(data, list):
            data = np.stack(data, axis=0)  # [N, H, W]

        n_total = len(data)

        # ===== 步骤1: 前景过滤，记录原始索引映射 =====
        valid_indices = []  # 过滤后的索引对应的原数据索引
        valid_slices = []  # 实际传入模型的切片

        for i, slice_img in enumerate(data):
            fg_ratio = foreground_ratio(slice_img, self.air_thresh)
            if fg_ratio >= self.min_fg_ratio:
                valid_indices.append(i)
                valid_slices.append(slice_img)

        # 如果过滤后没有有效切片，返回警告（理论上不应发生）
        if len(valid_slices) == 0:
            raise ValueError("所有切片前景占比均低于阈值，无法预测")

        # ===== 步骤2: 预处理并传入模型 =====
        processed_slices = [self.t(image=s)['image'] for s in valid_slices]
        x = np.stack(processed_slices, axis=0)  # [M, C, H, W], M <= N
        x = torch.tensor(x).unsqueeze(0)  # [1, M, C, H, W]

        with torch.no_grad():
            b_logits, A, _ = self.model(x)  # A: [1, M]

        # ===== 步骤3: 计算 bag-level 预测 =====
        b_prob = nn.Softmax(dim=1)(b_logits)
        _, pred = torch.max(b_logits, 1)

        # ===== 步骤4: 关键 - 将过滤后的索引映射回原始索引 =====
        # A[0] 的形状是 [M]，找到最大注意力的位置
        max_idx_in_valid = torch.argmax(A[0]).item()  # 在 valid_slices 中的位置
        # max_idx_in_valid = torch.argmin(A[0]).item()  # 在 valid_slices 中的位置
        max_attn_idx_original = valid_indices[max_idx_in_valid]  # 映射回原始数据索引！

        return {
            'pred': pred.item(),
            '预测结果': self.classes[pred.item()],
            'bag概率': b_prob[0].cpu().numpy().tolist(),
            '最大注意力索引': max_attn_idx_original,  # 原始数据中的索引！
            '过滤信息': {
                '原始切片数': n_total,
                '有效切片数': len(valid_slices),
                '过滤比例': (n_total - len(valid_slices)) / n_total,
            }
        }

    @staticmethod
    def show(data, max_idx):
        """
        展示最大注意力权重的横断面切片。
        Args:
            data: 原始切片数据，形状为 [N, H, W]
            max_idx: 最大注意力实例索引（整数）
        Returns:
            dict: 包含图像字节流和当前层位置信息
        """
        # 直接用索引取对应切片
        max_i = data[max_idx, :, :]

        # 调整窗宽位便于观察运动伪影
        max_i_t = AdjustWindowTransform(window_width=100, window_center=40)(image=max_i)['image']
        max_i_t = np.array(max_i_t)

        # 获取横断面图像的尺寸
        axial_height, axial_width = max_i_t.shape

        # 创建横断面图像，设置画布尺寸为图像尺寸的1.0倍
        fig_axial, ax_axial = plt.subplots(figsize=(axial_width * 1.0 / 100, axial_height * 1.0 / 100))
        fig_axial.patch.set_facecolor('black')  # 设置整个画布的背景色为黑色
        ax_axial.imshow(max_i_t, cmap='gray', aspect='auto')

        ax_axial.axis('off')
        fig_axial.tight_layout()  # 调整布局，使图像尽量铺满整个画布

        # 保存matplotlib图像为字节流而不是转换为QImage
        buffer_axial = io.BytesIO()
        fig_axial.savefig(buffer_axial, format='png')
        buffer_axial.seek(0)
        plt.close(fig_axial)    # 关闭图像

        return {
            "img": buffer_axial.getvalue(),  # 返回字节流而不是QPixmap
            "axi_cur": len(data) - max_idx,
        }


if __name__ == '__main__':
    from AppV3_Xinyi.DcmProcessor import load_dcm_data

    # 载入模型
    MotArt_model = Head_MotionDet()

    # -------- 标签=颅脑运动伪影 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\大成\大成1\3'    # 轻微伪影。预测=无伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\丁堡\丁堡1\37' # 轻微伪影。预测=无伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\大成\大成2\31' # 明显伪影。预测=有伪影。实例预测=13，勉强正确
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\大成\大成2\34' # 明显伪影。预测=有伪影。实例预测=12，勉强正确
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\大成\大成2\75' # 轻微伪影。预测=有伪影。实例预测=92，判断错误
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\大成\大成3\39'  # 明显伪影。预测=正常。实例预测=6，勉强正确
    dcm_path = r'C:\Users\lkx\Desktop\扫描目录\HEAD_zhusha1_28' # 有运动伪影。预测=有伪影。
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡2\27'   # 明显运动伪影。预测=正常。
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡1\23'   # 无运动伪影。预测=有伪影。
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡1\9'    # 明显运动伪影。预测=有伪影。

    # -------- 标签=正常 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai12\50\LUNG'

    # 载入数据
    test_data, metadata, files_list = load_dcm_data(Path(dcm_path))

    # 调用模型进行预测
    result = MotArt_model.pred(test_data)
    print("预测结果：", result)

    # 显示模型处理的图像
    image_result = MotArt_model.show(test_data, result['最大注意力索引'])
    # 获取模型处理的图像
    img_bytes = image_result['img']
    img_array = plt.imread(io.BytesIO(img_bytes))
    plt.imshow(img_array)
    plt.show()
    plt.close()

