# Models/onnx_model/Head_AlignDet_onnx.py
"""
调用摆位不正识别模型,检测是否存在摆位不正。
"""
import albumentations as A
import os
# from AppV3_Xinyi.Transforms import MIP, fix_data_format, ensure_channel_dim, to_chw
from AppV4_Cloud.Transforms import MIP, fix_data_format, ensure_channel_dim, to_chw
import numpy as np
import onnxruntime
import cv2


class MisAlgDet:
    """
    摆位不正识别类。（使用最大密度投影图）
    """
    def __init__(self):
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径
        model_path = os.path.join(current_dir, 'Chest_AlginDet.onnx')

        # 加载 ONNX 模型
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name  # 获取输入张量的名称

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

        self.mip = MIP(axis=0)  # 创建最大密度投影实例，0=沿z轴投影[z,x,y]

        # 结果
        self.classes = ['Norm', 'HEAD_MissingAlign']

    def pred(self, data):
        # 应用最大密度投影
        image_mip = self.mip(data) # [512,512]

        # 强制缩放到模型输入尺寸（512x512），确保不报错
        image_mip = cv2.resize(image_mip, (512, 512), interpolation=cv2.INTER_LINEAR)

        x = self.t(image=image_mip)['image']
        x = np.expand_dims(x, axis=0)  # 添加batch维度

        # 使用 ONNX 模型进行推理
        logits = self.session.run(None, {self.input_name: x})[0]  # 获取输出

        # [新增] 计算 softmax 概率
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))  # 数值稳定性
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        pred = np.argmax(logits, axis=1)
        confidence = float(probs[0, pred.item()])  # 预测类别的概率

        mip_uint8 = image_mip.astype(np.float32)
        mip_uint8 -=  mip_uint8.min()  # 平移，使最小值为0
        mip_uint8 /=  mip_uint8.max()  # 归一化到 0~1
        mip_uint8 = (mip_uint8 * 255).astype(np.uint8)

        return {
            "pred": pred.item(),
            "pred_cls": self.classes[pred.item()],
            "confidence": confidence,  # [新增] 预测置信度
            "MIP":  mip_uint8,   # 最大密度投影图
        }


# 用于Debug
if __name__ == '__main__':
    # 创建模型实例
    model = MisAlgDet()

    # 加载测试数据（假设测试数据是一个 3D NumPy 数组，例如 CT 扫描数据）
    # 这里使用随机生成的测试数据进行验证
    test_data = np.random.rand(100, 512, 512).astype(np.float32)  # 示例数据，形状为 (100, 512, 512)

    # 调用模型进行预测
    result = model.pred(test_data)
    print("预测结果：", result)

    # 显示中间切片图像
    image_result = model.show(test_data)
    with open("test_image.png", "wb") as f:
        f.write(image_result["img"])
    print("中间切片图像已保存为 test_image.png")
