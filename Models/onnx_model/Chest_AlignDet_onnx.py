#coding=utf-8
# Chest/Chest_AlignDet_onnx.py
"""
调用摆位不正识别模型,检测是否存在摆位不正。
"""
import albumentations as A
import os
# from AppV3_Xinyi.Transforms import Seg2Zero, MIP, fix_data_format, ensure_channel_dim, to_chw
from AppV4_Cloud.Transforms import Seg2Zero, MIP, fix_data_format, ensure_channel_dim, to_chw
import numpy as np
import onnxruntime
import logging


class MisAlgDet:
    """
    摆位不正识别类。（使用最大密度投影图）
    """
    def __init__(self, threshold=200):
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'Chest_AlginDet.onnx')

        # 加载 ONNX 模型
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name  # 获取输入张量的名称

        # 准备数据预处理
        self.bone_seg = Seg2Zero(threshold=threshold)
        self.mip = MIP(axis=0)  # 创建最大密度投影实例，0=沿z轴投影[z,x,y]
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

        # 结果
        self.classes = ['Norm', 'CHEST_MissingAlign']

    def pred(self, data):
        # 1. 骨头分割
        image_bone = self.bone_seg(data)
        # logging.debug(f"[MisAlgDet] bone_seg后图像值范围: {image_bone.min():.1f}~{image_bone.max():.1f}")

        # 3. 计算MIP（最大密度投影）
        self.image_mip = self.mip(image_bone)

        # 4. 详细检查MIP图像
        # logging.debug(f"[MisAlgDet] MIP图像形状: {self.image_mip.shape}, 数据类型: {self.image_mip.dtype}")
        # logging.debug(f"[MisAlgDet] MIP图像值范围: {self.image_mip.min():.1f}~{self.image_mip.max():.1f}")

        # 5. 统计MIP图像中非零像素的数量
        non_zero_count = np.count_nonzero(self.image_mip)
        total_pixels = self.image_mip.size
        # logging.debug(f"[MisAlgDet] MIP图像非零像素: {non_zero_count}/{total_pixels} ({non_zero_count / total_pixels * 100:.1f}%)")

        # 6. 显示一些示例像素值
        if total_pixels > 100:
            sample_pixels = self.image_mip.flatten()[:100]
            logging.debug(f"[MisAlgDet] MIP图像前100个像素值: {sample_pixels.tolist()}")

        # 7. 检查是否全为0
        if self.image_mip.max() == 0:
            logging.warning(f"[MisAlgDet] MIP图像全黑！可能是bone_seg阈值设置不当或输入数据异常")

        # 继续后续处理
        image_t = self.t(image=self.image_mip)['image']  # 中心裁剪、Resize、归一化、转格式

        x = np.expand_dims(image_t, 0)  # 添加batch维度

        # 使用 ONNX 模型进行推理
        logits = self.session.run(None, {self.input_name: x})[0]  # 获取输出
        # [新增] 计算 softmax 概率
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))  # 数值稳定性
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        pred = np.argmax(logits, axis=1)
        confidence = float(probs[0, pred.item()])  # 预测类别的概率

        return {
            "pred": pred.item(),
            "pred_cls": self.classes[pred.item()],
            "confidence": confidence,
            "MIP": self.image_mip,
        }
