# conding=utf-8
# Models/model_torch2onnx.py
import torch
import onnx
# from Chest.MissAlignDet import MisAlgDet
# from Chest.MotArtDet_Breath import MotArtDet_Breath
# from Head.MotionArtiDet import HEAD_MotArtDet
# from Head.MissAreaDet import HEAD_MisAreDet_Mid, HEAD_MisAreDet_Bot
# from Head.MissAlignDet import HEAD_MisAlgDet
from Models.Head_MotionDet import Head_MotionDet
# from Models.Chest_MotionBthDet import Chest_MotionBthDet
import numpy as np
import onnxruntime as ort
import os
from os.path import join
from AppV4_Cloud.DcmProcessor import load_dcm_data
from AppV4_Cloud.Transforms import fix_data_format, ensure_channel_dim, to_chw, AdjustWindowTransform, MIP, Seg2Zero, \
    AdjustWindow_A, repeat_3ch
import albumentations as A
from pathlib import Path


def export_to_onnx(model, input_shape, onnx_path, opset_version=11, dynamic=True):
    # 确保目录存在
    onnx_path = Path(onnx_path).resolve()
    os.makedirs(onnx_path.parent, exist_ok=True)

    # 确保模型在 CPU 评估模式
    model = model.cpu().eval()

    dummy_input = torch.randn(input_shape).cpu()

    if dynamic:
        dynamic_axes = {'input': {1: 'z'}}  # 动态切片数
    else:
        dynamic_axes = None

    # 经典 API 导出
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,  # 优化常量
            export_params=True,  # 是否将模型参数（权重）嵌入到ONNX文件中
            keep_initializers_as_inputs=False,    # 是否将初始化器（权重/偏置）保留为模型输入
        )

    print(f"✔ 模型已保存: {onnx_path}")

    # 后处理：确保单一文件。使用 onnx.save_model 强制内联化，不生成.data文件
    onnx_path = Path(onnx_path)

    # 加载模型（自动加载同目录的外部数据）
    model_onnx = onnx.load(str(onnx_path))

    # 强制保存为嵌入权重的单一文件（关键参数）
    onnx.save_model(
        model_onnx,
        str(onnx_path),
        save_as_external_data=False,  # 禁用外部数据格式
        all_tensors_to_one_file=False,  # 不需要，因为已经禁用外部数据
    )

    # 清理可能的外部文件
    for ext_file in onnx_path.parent.glob(f"{onnx_path.stem}*.data"):
        ext_file.unlink(missing_ok=True)

    final_size = onnx_path.stat().st_size / 1024 / 1024
    print(f"✔ 最终单一文件模型: {onnx_path} ({final_size:.1f} MB)")


if __name__ == "__main__":
    # output_dir = 'Chest/onnx_model'
    # output_dir = '../Head/onnx_model'
    output_dir = r'C:\Users\lkx\Desktop\CTQualityControlApp\Models\onnx_model'
    os.makedirs(output_dir, exist_ok=True)

    # 载入模型：颅脑
    # HEAD_MisAre_Mid_model = HEAD_MisAreDet_Mid()
    # HEAD_MisAre_Bot_model = HEAD_MisAreDet_Bot()
    # HEAD_MisAlg_model = HEAD_MisAlgDet()
    # Head_MotArt_model = HEAD_MotArtDet()
    Head_MotionDet_model = Head_MotionDet()
    # 载入模型：胸部
    # MisAlg_model = MisAlgDet()
    # MotArt_Breath_end2end_model = MotArtDet_Breath()
    # Chest_MotionBthDet_model = Chest_MotionBthDet()

    # ------ 1. 先导出模型为 ONNX 格式 ------
    # (只要 HEAD_MotArtDet() 在初始化时已经加载了预训练权重(包括嵌套了别的模型)，那么 MotArt_model.model 就是一个带有权重的 PyTorch 模型，
    # 导出为 ONNX 时，这些权重会被固化（frozen）进 ONNX 模型中。)
    # export_to_onnx(HEAD_MisAre_Mid_model.model, (1, 1, 512, 512), './Head/onnx_model/MisAre_Mid_model.onnx')
    # export_to_onnx(HEAD_MisAre_Bot_model.model, (1, 1, 512, 512), './Head/onnx_model/Head_AreaDet.onnx')
    # export_to_onnx(HEAD_MisAlg_model.model, (1, 1, 224, 224), './Head/onnx_model/Chest_AlginDet.onnx')
    export_to_onnx(Head_MotionDet_model.model, (1, 100, 3, 224, 224), f'{output_dir}/Head_MotionDet.onnx')

    # 导出模型为 ONNX 格式：胸部  （注意！！只是将其中的深度学习模型转为了onnx形式，预处理什么的还是需要外部设置的）
    # export_to_onnx(MisAlg_model.model, (1, 1, 224, 224), './Chest/onnx_model/Chest_AlginDet.onnx')
    # export_to_onnx(MotArt_Breath_model.model, (1, 100, 1, 256, 256), './Chest/onnx_model/MotArt_Breath_end2end_model.onnx')
    # export_to_onnx(Chest_MotionBthDet_model.model, (1, 100, 3, 224, 224), f'{output_dir}/Chest_MotionBthDet.onnx')

    # -------- 2. 加载已导出的 ONNX 模型进行测试 --------
    # onnx_model_path = join(output_dir, 'MisAre_Mid_model.onnx') # 漏扫颅中
    # onnx_model_path = join(output_dir, 'Head_AreaDet.onnx') # 漏扫颅底
    onnx_model_path = join(output_dir, 'Head_MotionDet.onnx')   # 颅脑运动伪影
    # onnx_model_path = join(output_dir, 'Chest_AlginDet.onnx')   # 颅脑/胸部摆位不正
    # onnx_model_path = join(output_dir, 'Chest_MotionBthDet.onnx')  # 胸部呼吸伪影

    onnx_session = ort.InferenceSession(onnx_model_path)

    print("=== 输入信息 ===")
    for inp in onnx_session.get_inputs():
        print(f"名称: {inp.name}")
        print(f"形状: {inp.shape}")
        print(f"类型: {inp.type}")

    print("\n=== 输出信息 ===")
    for out in onnx_session.get_outputs():
        print(f"名称: {out.name}")
        print(f"形状: {out.shape}")
    # -------- 标签=漏扫颅中 --------
    # dcm_path = r'D:\job\医共体\CT_QualityControl_Head\data\全数据_DICOM\丁堡\丁堡3\23'

    # -------- 标签=漏扫颅底 --------
    # dcm_path = r'D:\job\医共体\CT_QualityControl_Head\data\全数据_DICOM\朱砂\朱砂1\9'

    # -------- 标签=颅脑运动伪影 --------
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\HEAD_zhusha1_28'
    dcm_path = r'C:\Users\lkx\Desktop\扫描目录\丁堡\丁堡1\9'

    # -------- 标签=颅脑摆位不正 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Head\全数据_DICOM\丁堡\丁堡1\11'

    # -------- 标签=胸部摆位不正 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\dacheng2\79\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\zhusha3\36\LUNG'

    # -------- 标签=呼吸运动伪影 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai12\48\LUNG'
    # dcm_path = r'C:\Users\lkx\Desktop\扫描目录\CHEST_dacheng1_53'
    # 无呼吸伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\dingbao1\1\LUNG'    # 预测=有伪影。

    # 载入数据
    data, metadata, file_list = load_dcm_data(Path(dcm_path))

    # ------- 使用真实输入进行测试 --------
    "漏扫颅中/颅底"
    # t = A.Compose([
    #         # 确保单通道图像有正确的形状(H, W, 1)
    #         A.Lambda(image=fix_data_format,name='fix_data_format'),
    #         # 确保通道维度
    #         A.Lambda(image=ensure_channel_dim,name='ensure_channel_dim'),
    #         AdjustWindowTransform(window_width=100, window_center=40),
    #         # 调整大小 (使用双线性插值)
    #         A.Resize(height=512, width=512, interpolation=1),  # 1 = cv2.INTER_LINEAR
    #         # 像素归一化 (注意: 假设输入值范围[0,255])
    #         A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
    #         # 转换为 CHW 格式
    #         A.Lambda(image=to_chw),
    #     ])
    #
    # mid_slice = data[:, :, data.shape[2] // 2]
    # x = t(image=mid_slice)['image']
    # x = np.stack(x, axis=0)
    # x = np.expand_dims(x, axis=0)

    "颅脑摆位不正"
    # mip = MIP(axis=0)
    #
    # t = A.Compose([
    #     # 确保单通道图像有正确的形状(H, W, 1)
    #     A.Lambda(
    #         image=fix_data_format,
    #         name='fix_data_format'
    #     ),
    #     # 确保通道维度
    #     A.Lambda(
    #         image=ensure_channel_dim,
    #         name='ensure_channel_dim'
    #     ),
    #     # 中心裁剪 (使用高度和宽度参数)
    #     A.CenterCrop(height=448, width=448),
    #     # 调整大小 (使用双线性插值)
    #     A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
    #     # 像素归一化 (注意: 假设输入值范围[0,255])
    #     A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
    #     # 转换为 CHW 格式
    #     A.Lambda(image=to_chw),
    # ])
    #
    # image_mip = mip(data)  # [512,512]
    #
    # x = t(image=image_mip)['image']
    # x = np.expand_dims(x, axis=0)  # 添加batch维度

    "颅脑运动伪影" # /home/longkaixing/CT_QC_Head/config/MotionArti/260210_ABMIL_EfficientNet_Motion.yaml
    t = A.Compose([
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

    processed_slices = [t(image=s)['image'] for s in data]
    x = np.stack(processed_slices, axis=0)  # [M, C, H, W], M <= N
    x = np.expand_dims(x, 0)  # [1, M, C, H, W] # 不能是tensor

    "胸部摆位不正"
    # # 使用MissAlignDet中相同的预处理
    # bone_seg = Seg2Zero(threshold=200)
    # mip = MIP(axis=0)
    # t = A.Compose([
    #         # 确保单通道图像有正确的形状(H, W, 1)
    #         A.Lambda(
    #             image=fix_data_format,
    #             name='fix_data_format'
    #         ),
    #         # 确保通道维度
    #         A.Lambda(
    #             image=ensure_channel_dim,
    #             name='ensure_channel_dim'
    #         ),
    #         # 中心裁剪 (使用高度和宽度参数)
    #         A.CenterCrop(height=448, width=448),
    #         # 调整大小 (使用双线性插值)
    #         A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
    #         # 像素归一化 (注意: 假设输入值范围[0,255])
    #         A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
    #         # 转换为 CHW 格式
    #         A.Lambda(image=to_chw),
    #     ])
    #
    # image_bone = bone_seg(data)  # 将骨头以外的区域置0
    # image_mip = mip(image_bone)  # 获取同时记录最大骨密度投影图
    # image_t = t(image=image_mip)['image']  # 中心裁剪、Resize、归一化
    #
    # x = np.expand_dims(image_t, 0) # 添加batch维度并转张量
    #
    # # 运行推理
    # outputs = onnx_session.run(None, {'input': x})

    "呼吸运动伪影" # /home/longkaixing/CT_QC_Head/config/MotionArti/260226_ABMIL_Breath_Efficientnet_Motion.yaml
    # t = A.Compose([
    #     AdjustWindow_A(window_width=1500, window_center=-600),
    #     A.Lambda(image=fix_data_format, name='fix_data_format'),  # 确保单通道图像有正确的形状(H, W, 1)
    #     A.Lambda(image=ensure_channel_dim, name='ensure_channel_dim'),  # 确保通道维度
    #     A.CenterCrop(height=448, width=448),  # 中心裁剪 (使用高度和宽度参数)
    #     # 调整大小 (使用双线性插值)
    #     A.Resize(height=224, width=224, interpolation=1),  # 1 = cv2.INTER_LINEAR
    #     A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),  # 像素归一化 (注意输入值范围[0,255])
    #     A.Lambda(image=to_chw),  # 转换为 CHW 格式
    #     A.Lambda(image=repeat_3ch, name='repeat_3ch'),  # 复制三通道适配预训练权重
    # ])
    #
    # processed_slices = [t(image=s)['image'] for s in data]
    # x = np.stack(processed_slices, axis=0)  # [M, C, H, W], M <= N
    # x = np.expand_dims(x, 0)  # [1, M, C, H, W] # 不能是tensor

    "呼吸运动伪影（2stage）"
    # window1 = AdjustWindowTransform(window_width=1600, window_center=-600)
    # window2 = AdjustWindowTransform(window_width=1500, window_center=-600)
    #
    # A_trans = A.Compose([
    #     # 确保单通道图像有正确的形状(H, W, 1)
    #     A.Lambda(
    #         image=fix_data_format,
    #         name='fix_data_format'
    #     ),
    #     # 确保通道维度
    #     A.Lambda(
    #         image=ensure_channel_dim,
    #         name='ensure_channel_dim'
    #     ),
    #     # 调整大小 (使用双线性插值)
    #     A.Resize(height=512, width=512, interpolation=1),  # 1 = cv2.INTER_LINEAR
    #     # 像素归一化 (注意: 假设输入值范围[0,255])
    #     A.Normalize(mean=[0.5 * 255], std=[0.5 * 255], max_pixel_value=255.0),
    #     # 转换为 CHW 格式
    #     A.Lambda(image=to_chw),
    # ])
    #
    # image_window1 = window1(image=data)['image']
    # image_window2 = window2(image=data)['image']
    # image_DiffWin = np.abs(image_window1 - image_window2)
    #
    # # 对每张图像分别调整窗宽窗位并相减
    # slices = [A_trans(image=s)['image'] for s in image_DiffWin]
    #
    # # 将所有切片堆叠为一个张量
    # x = np.stack(slices, axis=0)  # [z, C, H, W]
    # x = np.expand_dims(x, axis=0)

    # -------- 运行推理 --------
    outputs = onnx_session.run(None, {'input': x})

    # 输出结果
    print("网络预测结果：", outputs)  # onnx模型不支持返回字典或元组，会改成列表类型。
