# coding=utf-8
# Models/onnx_model/Head_MotionDet_onnx.py
"""
调用运动伪影识别模型,检测是否存在运动伪影。
"""
import albumentations as A
import numpy as np
import os
import onnxruntime
from AppV4_Cloud.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindow_A, repeat_3ch


def foreground_ratio(hu_slice: np.ndarray, air_thresh: int = -100):
    """计算前景占比（非空气像素比例）"""
    fg_mask = hu_slice > air_thresh
    return fg_mask.sum() / fg_mask.size

class Head_MotionDet:
    def __init__(self):
        super(Head_MotionDet, self).__init__()
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'Head_MotionDet.onnx')

        self.classes = ['Norm', 'HEAD_MotionArtifact']  # 输出类别
        self.min_fg_ratio = 0.25  # 25%
        self.air_thresh = -100
        # [新增] 判定为运动伪影所需的最小置信度。误报多就调高，漏检多就调低
        self.pos_threshold = 0.75
        # 加载 ONNX 模型
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name

        # 准备数据预处理
        self.t = A.Compose([
            AdjustWindow_A(window_width=100, window_center=50),  # 设置窗宽位 # todo
            A.Lambda(image=fix_data_format, name='fix_data_format'), # 确保单通道图像有正确的形状(H, W, 1)
            A.Lambda(image=ensure_channel_dim, name='ensure_channel_dim'),  # 确保通道维度
            A.CenterCrop(height=448, width=448),  # 中心裁剪 (使用高度和宽度参数)
            # 调整大小 (使用双线性插值)
            A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
            A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),  # 像素归一化 (注意输入值范围[0,255])
            A.Lambda(image=to_chw), # 转换为 CHW 格式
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
        x = np.expand_dims(x, 0)  # [1, M, C, H, W] # 不能是tensor

        # 使用 ONNX 模型进行推理。 onnx模型不支持返回字典或元组，会改成列表类型。
        results_list = self.session.run(None, {self.input_name: x})

        b_logits, A, _ = results_list

        # ===== 步骤3: 计算 bag-level 预测 =====
        b_prob = np.exp(b_logits) / np.sum(np.exp(b_logits), axis=1, keepdims=True)  # Softmax
        prob_artifact = float(b_prob[0, 1])  # 类别1 = HEAD_MotionArtifact 的概率

        # [修改] 不再用argmax，改为阈值判定：只有伪影概率超过阈值才报阳性
        pred = 1 if prob_artifact >= self.pos_threshold else 0
        confidence = prob_artifact if pred == 1 else float(b_prob[0, 0])

        # ===== 步骤4: 关键 - 将过滤后的索引映射回原始索引 =====
        # A[0] 的形状是 [M]，找到最大注意力的位置
        max_idx_in_valid = np.argmax(A[0])  # 在 valid_slices 中的位置
        max_attn_idx_original = valid_indices[max_idx_in_valid]  # 映射回原始数据索引

        return {
            'pred': pred,
            'pred_cls': self.classes[pred],
            'confidence': confidence,  # [新增]
            'bag概率': b_prob[0].tolist(),
            'max_inst': max_attn_idx_original,  # 原始数据中的索引！
            '过滤信息': {
                '原始切片数': n_total,
                '有效切片数': len(valid_slices),
                '过滤比例': (n_total - len(valid_slices)) / n_total,
            }
        }


if __name__ == '__main__':
    from AppV3_Xinyi.DcmProcessor import load_dcm_data
    from pathlib import Path

    # 载入模型
    MotArt_model = Head_MotionDet()

    # -------- 标签=颅脑运动伪影 --------
    dcm_path = r'C:\Users\lkx\Desktop\扫描目录\HEAD_zhusha1_28' # 有运动伪影。预测=有伪影。
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡2\27'   # 明显运动伪影。预测=正常。
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡1\9'    # 明显运动伪影。预测=有伪影。

    # -------- 标签=正常 --------
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡1\23'   # 无运动伪影。预测=有伪影。

    # 载入数据
    test_data, metadata, files_list = load_dcm_data(Path(dcm_path))

    # 调用模型进行预测
    result = MotArt_model.pred(test_data)
    print("预测结果：", result)
