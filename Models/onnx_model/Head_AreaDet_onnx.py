# coding=utf-8
# Models/onnx_model/Head_AreaDet_onnx.py
"""
调用漏扫识别模型,检测是否存在漏扫颅顶、颅中、颅底。
"""
import albumentations as A
import numpy as np
import os
import onnxruntime
# from AppV3_Xinyi.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindowTransform
from AppV4_Cloud.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindowTransform

class MisAreDet_Top:
    """
    漏扫颅顶识别类。
    """
    def __init__(self):
        super(MisAreDet_Top, self).__init__()
        self.crop_size = [256, 256]
        self.t = A.Compose([  # 不能裁剪、旋转、翻转
            AdjustWindowTransform(window_width=100, window_center=40),  # 添加窗宽窗位调整 # 输入为npy数组则返回PIL对象
            A.CenterCrop(self.crop_size[0], self.crop_size[1])
        ])

    def pred(self, data):
        first_slice = data[0, :, :]  # 获取DICOM数据的颅顶横断面切片    已在dcm_processor.py中确保0为头，max为脚
        processed_img = self.t(image=first_slice)['image']
        # 将 PIL 图像转换回 NumPy 数组
        img_np = np.array(processed_img)
        # 统计中心裁剪 256x256 区域内非零像素点的数量
        non_zero_pixels_count = np.count_nonzero(img_np)

        result = "Norm"  # 0=正常，1=漏扫颅顶
        if non_zero_pixels_count > (self.crop_size[0] * self.crop_size[1] * 0.15):  # 更宽松的漏扫颅顶判定(严重漏扫才提示)
            result = "HEAD_MissingTop"

        return {'pred_cls': result}


class MisAreDet_Bot:
    """
    漏扫颅底识别类。
    """
    def __init__(self,):
        super().__init__()
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'Head_AreaDet.onnx')  # EfficientNet

        # 加载 ONNX 模型
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name

        # 准备数据预处理
        self.t = A.Compose([  # 不能裁剪、旋转、翻转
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
            AdjustWindowTransform(window_width=100, window_center=50),  # 添加窗宽窗位调整 # 输入为npy数组则返回PIL对象
            # 调整大小 (使用双线性插值)
            A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
            # 像素归一化 (注意: 假设输入值范围[0,255])
            A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
            # 转换为 CHW 格式
            A.Lambda(image=to_chw),
        ])

        # 结果
        self.classes = ['Norm', 'HEAD_MissingBot']

    def pred(self, data):
        mid_slice = data[:, :, data.shape[2] // 2]
        img_A = self.t(image=mid_slice)['image']
        img_3 = img_A.repeat(3, axis=0)
        x = np.expand_dims(img_3, axis=0)  # 添加batch维度

        # 使用 ONNX 模型进行推理
        logits = self.session.run(None, {self.input_name: x})[0]

        # [新增] 计算 softmax 概率
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))  # 数值稳定性
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        pred = np.argmax(logits, axis=1)
        confidence = float(probs[0, pred.item()])  # 预测类别的概率

        return {
            "pred": pred.item(),
            "pred_cls": self.classes[pred.item()],
            "confidence": confidence,
        }


if __name__ == '__main__':
    # 创建模型实例
    detector_top = MisAreDet_Top()
    detector_bot = MisAreDet_Bot()

    # 加载测试数据（假设测试数据是一个 3D NumPy 数组，例如 CT 扫描数据）
    # 这里使用随机生成的测试数据进行验证
    test_data = np.random.rand(100, 512, 512).astype(np.float32)  # 示例数据，形状为 (100, 512, 512)

    # 调用模型进行预测
    result_top = detector_top.pred(test_data)
    print("颅顶预测结果：", result_top)

    result_bot = detector_bot.pred(test_data)
    print("颅底预测结果：", result_bot)