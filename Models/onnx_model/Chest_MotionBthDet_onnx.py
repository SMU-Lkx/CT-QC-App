#coding=utf-8
"""
调用呼吸运动伪影的onnx形式的识别模型,检测是否存在呼吸运动伪影。
"""
import albumentations as A
import os
# from AppV3_Xinyi.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindow_A, repeat_3ch
from AppV4_Cloud.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindow_A, repeat_3ch
import numpy as np
import onnxruntime


class Chest_MotionBthDet:
    def __init__(self):
        super(Chest_MotionBthDet, self).__init__()
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'Chest_MotionBthDet.onnx')

        self.classes = ['Norm', 'BreathMotion']  # 输出类别
        self.ratio = 0.15

        # 加载 ONNX 模型
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name

        # 准备数据预处理
        self.t = A.Compose([
            AdjustWindow_A(window_width=1500, window_center=-600),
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
        n_total = len(data)

        # ===== 步骤1: 直接过滤前10%的切片（按z轴空间位置）=====
        start_idx = int(n_total * self.ratio)  # 从前10%之后开始
        valid_indices = list(range(start_idx, n_total))
        valid_slices = data[start_idx:]

        # 如果过滤后没有有效切片，返回警告
        if len(valid_slices) == 0:
            raise ValueError("过滤后没有剩余切片，无法预测")

        # ===== 步骤2: 预处理并传入模型 =====
        processed_slices = [self.t(image=s)['image'] for s in valid_slices]
        x = np.stack(processed_slices, axis=0)  # [M, C, H, W], M <= N
        x = np.expand_dims(x, 0)  # [1, M, C, H, W] # 不能是tensor

        # 使用 ONNX 模型进行推理。 onnx模型不支持返回字典或元组，会改成列表类型。
        results_list = self.session.run(None, {self.input_name: x})

        b_logits, A, _ = results_list

        # ===== 步骤3: 计算 bag-level 预测 =====
        b_prob = np.exp(b_logits) / np.sum(np.exp(b_logits), axis=1, keepdims=True) # Softmax
        pred = np.argmax(b_logits, 1)
        # [新增] 计算 bag-level 置信度
        confidence = float(b_prob[0, pred.item()])

        # ===== 步骤4: 关键 - 将过滤后的索引映射回原始索引 =====
        # A[0] 的形状是 [M]，找到最大注意力的位置
        max_idx_in_valid = np.argmax(A[0])  # 在 valid_slices 中的位置
        max_attn_idx_original = valid_indices[max_idx_in_valid]  # 映射回原始数据索引

        return {
            'pred': pred.item(),
            'pred_cls': self.classes[pred.item()],
            'confidence': confidence,  # [新增]
            'bag概率': b_prob[0].tolist(),
            'max_inst': max_attn_idx_original,  # 原始数据中的索引！
            '过滤信息': {
                '原始切片数': n_total,
                '有效切片数': len(valid_slices),
                '过滤比例': (n_total - len(valid_slices)) / n_total,
                '起始索引': start_idx,  # 新增：记录从哪个索引开始保留
            }
        }


# -------- 用于Debug --------
if __name__ == "__main__":
    from AppV3_Xinyi.DcmProcessor import load_dcm_data
    from pathlib import Path

    # 载入模型
    MotArt_Bth_model = Chest_MotionBthDet()

    # -------- 标签=呼吸运动伪影 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai2\30\LUNG'   # 可见呼吸伪影。预测=正常。实例预测=86，判断错误。

    # -------- 标签=正常 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai11\52\LUNG'  # 可见呼吸伪影。预测=正常。实例预测=72，判断错误。
    dcm_path = r'C:\Users\lkx\Desktop\扫描目录\CHEST_dacheng1_53'  # 可见呼吸伪影。预测=正常。实例预测=258，判断错误。

    # 载入数据
    test_data, metadata, file_list = load_dcm_data(Path(dcm_path))

    # 调用模型进行预测
    result = MotArt_Bth_model.pred(test_data)
    print("预测结果：", result)
