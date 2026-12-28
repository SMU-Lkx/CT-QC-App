# Models/MetalDet.py
"""
检测金属伪影并记录金属伪影体素的坐标，用于构建体积掩码。
"""
import time
import numpy as np
import scipy.ndimage as ndimage
from AppV4_Cloud.Transforms import AdjustWindowTransform


class MetalDet:
    """
    识别金属伪影的类
    """
    def __init__(self):
        super(MetalDet, self).__init__()
        self.max_ct_value = 3071  # 最大CT值

    def pred(self, image_data):
        """
        读取数据，预测有没有金属伪影。
        :param image_data: ndarray的CT数据。
        :return pred: 预测结果。
        """
        try:
            # 1. 金属体素坐标
            metal_vox_coords = np.argwhere(image_data >= self.max_ct_value)  # (N,3)  z,y,x
            if metal_vox_coords.size == 0:
                return {
                    "pred_cls": "Norm",
                    "metal_vox": metal_vox_coords,  # 空数组
                    "centroid_vox": None,  # 无中心
                }

            # 2. 生成 3D 掩码并做连通域标记
            mask_3d = np.zeros(image_data.shape, dtype=bool)
            mask_3d[metal_vox_coords[:, 0],
            metal_vox_coords[:, 1],
            metal_vox_coords[:, 2]] = True

            labeled, num_features = ndimage.label(mask_3d)

            # 3. 找出最大的连通域
            vol_per_label = np.bincount(labeled.flat)[1:]  # 去掉背景 0
            biggest_label = vol_per_label.argmax() + 1  # label 从 1 开始

            # 4. 计算该域的质心
            biggest_mask = labeled == biggest_label
            cz, cy, cx = ndimage.center_of_mass(biggest_mask)  # float 坐标

            # 5. 获取金属体素掩码
            metal_mask_3D = np.zeros(image_data.shape, dtype=bool)
            metal_mask_3D[metal_vox_coords[:, 0], metal_vox_coords[:, 1], metal_vox_coords[:, 2]] = True

            return {
                "pred_cls": "MetalArtifact",  # todo 直接影响结果显示的文字
                "mask_3D": metal_mask_3D,                                          # 金属体素掩码
                "centroid_vox": (int(round(cz)), int(round(cy)), int(round(cx))),  # 质心体素坐标。取整
            }

        except Exception as e:
            print(f"Error processing DICOM folder: {e}")
            return None


# -------- 用于Debug --------
if __name__ == "__main__":
    from AppV3_Xinyi.DcmProcessor import load_dcm_data
    from pathlib import Path
    start_time = time.time()
    # -------- 颅脑金属伪影项 --------
    # dcm_path = r'D:\job\医共体\pytorch_3D_classification\data\全数据_DICOM\丁堡\丁堡1\23'  # 饰物
    # -------- 胸部金属伪影项 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All/dingbao1/5/LUNG'  # 饰物。但未见明显金属伪影(胸前纽扣？)
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All/dingbao1/6/LUNG'  # 饰物。但未见明显金属伪影(胸前多个纽扣)
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All/dingbao1/7/LUNG'    # 饰物
    dcm_path = r'D:\job\医共体\数据\CT_Chest\All/dingbao1/7/LUNG'    # 饰物
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All/dingbao1/8/LUNG'    # 饰物。但未见明显金属伪影(纽扣都没有)
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All/dingbao1/10/LUNG'

    # 载入数据
    data, metadata, file_list = load_dcm_data(Path(dcm_path))
    # 实例化模型
    model = MetalDet()

    # 调整窗宽位用于可视化

    window = AdjustWindowTransform(window_width=1500, window_center=300)
    # 调用模型预测
    pred_result = model.pred(data)

    pred_time = time.time() - start_time
    print(f"{pred_result['pred_cls']}, 耗时：{pred_time:.4f} sec.")
