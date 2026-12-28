# coding=utf-8 # TODO 漏扫肺底可更新为模型！
# Chest/MissAreaDet.py
"""
胸部CT漏扫顶检测。采用如下方法：
1.  通过CT值获取空气区域（CT值小于0且不为图像中最小值（最小值为非扫描区域））
2.  中心裁剪，尽量去掉机床部分。
3.  使用大津阈值二值化图像。
4.  检测完全被白色高值（组织、骨骼等）包围且不接触裁剪后的图像边界的黑色低值（空气）区域的数量。
5.  以红色半透明方式叠加显示这些区域。

胸部CT漏扫底检测。采用如下方法：
1.  裁剪出图像下半圆，使用大津阈值二值化图像
2.  检测完全被白色包围的黑色区域（不接触图像边界）
3.  以红色半透明方式叠加显示这些区域
"""
import cv2
# 为 OpenCV 4.x/5.x 补回旧常量
if not hasattr(cv2, 'CV_8U'):
    cv2.CV_8U = 0

import numpy as np
import albumentations as A
from skimage import measure
from skimage.filters import threshold_otsu
from AppV4_Cloud.Transforms import AdjustWindowTransform


class MisAreDet_Top:
    """
    漏扫肺顶识别类。
    """
    def __init__(self):
        super(MisAreDet_Top, self).__init__()
        self.crop_size = [256, 256]  # 中心裁剪[H,W]
        self.min_area = 100  # 记作有效空腔的面积阈值下限

    def pred(self, data):
        last_slice = data[0, :, :]      # 获取从上往下第一张切片(切片索引已通过dcm_processor.py调整为头为0，脚为max)
        ori_shape = last_slice.shape    # 记录原始尺寸，用于还原掩码尺寸

        # 获取空气区域
        air_mask = (last_slice < 0) & (last_slice != last_slice.min())

        # 对空气图像中心裁剪
        t = A.CenterCrop(self.crop_size[0], self.crop_size[1])
        crop_img = t(image=last_slice)['image']
        # crop_air_mask = t(image=air_mask.astype(np.uint8))['image'].astype(bool)

        # 使用大津阈值进行二值化
        thresh = threshold_otsu(crop_img)
        binary = crop_img > thresh  # 肺部区域为黑色(False)，其他组织为白色(True)

        # 寻找所有连通区域（黑色区域）
        labels = measure.label(~binary, connectivity=1)  # 反转二值图像，使黑色区域为True; 1=4连通，2=8连通
        # color_labels = label2rgb(labels, bg_label=0)  # 非连通区域可视化

        # 直接使用边界检查
        height, width = binary.shape

        # 创建结果掩码
        result_mask = np.zeros_like(binary, dtype=bool)

        # 设置最小面积阈值，过滤小区域
        internal_regions = []

        # 使用regionprops_table加速属性提取
        props = measure.regionprops_table(
            labels,
            properties=('label', 'area', 'coords', 'bbox')
        )

        # 并行处理每个区域（使用列表推导式）
        for i in range(len(props['label'])):
            area = props['area'][i]
            if area < self.min_area:
                continue

            # 获取边界框坐标
            min_row, min_col, max_row, max_col = props['bbox-0'][i], props['bbox-1'][i], props['bbox-2'][i], \
                props['bbox-3'][i]

            # 快速边界检查（使用边界框而不是所有坐标）
            touches_border = (
                    min_row == 0 or
                    min_col == 0 or
                    max_row >= height - 1 or
                    max_col >= width - 1
            )

            if not touches_border:
                # 标记区域（使用坐标切片加速）
                coords = props['coords'][i]
                result_mask[coords[:, 0], coords[:, 1]] = True
                internal_regions.append({
                    'area': area,
                    'centroid': ((min_row + max_row) // 2, (min_col + max_col) // 2)
                })

        # -------- 计算裁剪偏移，还原掩码尺寸 --------
        crop_h, crop_w = self.crop_size
        orig_h, orig_w = ori_shape

        y_offset = (orig_h - crop_h) // 2
        x_offset = (orig_w - crop_w) // 2

        # 创建全尺寸空白掩码
        full_mask = np.zeros(ori_shape, dtype=bool)

        # 将裁剪区域还原回去
        full_mask[y_offset:y_offset + crop_h, x_offset:x_offset + crop_w] = result_mask

        # -------- 打印结果 --------
        # print(f"肺顶检测到 {len(internal_regions)} 个被白色包围的黑色区域")
        # for i, region in enumerate(internal_regions):
        #     print(f"区域 {i + 1}: 面积 = {region['area']} 像素, 中心位置 = {region['centroid']}")

        result_pred = "Norm"  # 0=正常，1=漏扫颅顶
        if len(internal_regions) >= 2:
            result_pred = "CHEST_MissingTop"

        return {
            'pred_cls': result_pred,
            'mask': full_mask,
        }


class MisAreDet_Bot:
    """
    漏扫肺底识别类。
    """
    def __init__(self, min_area=70, ratio=(3/5), WW=1500, WC=-600):  # todo
        super(MisAreDet_Bot, self).__init__()
        self.min_area = min_area # 记作有效空腔的面积阈值下限(患者背部和窗可能形成空腔)
        self.ratio = ratio  # 取掩码图像下方的一定范围内有效区域
        self.window = AdjustWindowTransform(window_width=WW, window_center=WC)  # 肺窗

    def pred(self, data):
        slice_img = data[-1, :, :]  # 从下往上第一张切片(切片索引肺顶为0)

        img = self.window(image=slice_img)['image']

        H, W = img.shape

        # -------- 腐蚀，断开与机床的连接 -------
        # 定义腐蚀的核大小
        kernel_size = (4, 4)
        kernel = np.ones(kernel_size, np.uint8)

        # 腐蚀操作
        img = cv2.erode(img, kernel, iterations=1)

        # -------- 步骤1. 找到患者身体轮廓 --------
        # 大津阈值分割
        _, binary_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 寻找轮廓
        contours, _ = cv2.findContours(binary_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        # 获取躯体掩码
        body_mask = np.zeros_like(img)

        if contours:
            cv2.drawContours(body_mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
        else:
            # 如果没有轮廓，创建全白掩码
            body_mask.fill(255)

        # 取躯体掩码的下半部分(漏扫的空腔主要在横断面图像中躯体的下半部分：肺和背部的间隙)
        rows = np.any(body_mask, axis=1)  # 每行是否有有效像素
        y_min = np.where(rows)[0][0]  # 有效区域起始行
        y_max = np.where(rows)[0][-1]  # 有效区域结束行

        # 计算有效区域高度及切割点
        region_height = y_max - y_min + 1
        cut_line = y_min + int(region_height * self.ratio)  # 有效区域3/5位置

        # 保留cut_line以下的有效区域（置零以上部分）
        body_mask[:cut_line] = 0  # 从图像顶部到cut_line置零

        # -------- 步骤2. 分离空气与组织 --------
        # 进行大津阈值分割
        body_seg = cv2.bitwise_and(binary_img, binary_img)

        # -------- 步骤3. 寻找躯体内空腔 --------
        # 寻找所有连通区域（被白色包围的黑色区域）
        labels = measure.label(~body_seg, connectivity=1)  # 先将翻转，将黑色变为前景

        # 创建结果掩码
        result_mask = np.zeros_like(binary_img, dtype=bool)

        # 设置最小面积阈值，过滤小区域
        internal_regions = []

        # 使用regionprops_table加速属性提取
        props = measure.regionprops_table(
            labels,
            properties=('label', 'area', 'coords', 'bbox', 'centroid')
        )

        # -------- 步骤4. 检测空腔是否为弧形 --------
        # 弧形检测参数
        min_arc_depth_ratio = 0.1  # 最小深度/宽度比

        for i in range(len(props['label'])):
            area = props['area'][i]
            if area < self.min_area:
                continue

            min_row, min_col, max_row, max_col = props['bbox-0'][i], props['bbox-1'][i], props['bbox-2'][i], \
                props['bbox-3'][i]
            centroid_y, centroid_x = props['centroid-0'][i], props['centroid-1'][i]

            touches_border = (
                    min_row == 0 or
                    min_col == 0 or
                    max_row == H - 1 or
                    max_col == W - 1
            )

            if touches_border:  # 条件一：区域没有接触边界
                continue

            # 获取区域所有坐标
            coords = props['coords'][i]
            y_coords = coords[:, 0]
            x_coords = coords[:, 1]

            # 条件二：区域整个位于躯体掩码内
            if not np.all(body_mask[y_coords, x_coords]):
                continue

            # 提取当前区域的二值图像
            region_slice = labels[min_row:max_row + 1, min_col:max_col + 1]
            region_binary = (region_slice == props['label'][i]).astype(np.uint8) * 255

            # 寻找轮廓
            contours, _ = cv2.findContours(region_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            # 取最大轮廓
            contour = max(contours, key=cv2.contourArea)

            # 计算凸包和凸性缺陷
            hull = cv2.convexHull(contour, returnPoints=False)

            is_arc = False
            if hull is not None and len(hull) > 3:
                defects = cv2.convexityDefects(contour, hull)
                if defects is not None:
                    for j in range(defects.shape[0]):
                        _, _, farthest_idx, depth = defects[j, 0]
                        depth /= 256.0  # OpenCV的深度需要缩放

                        # 计算深度/宽度比
                        region_width = max(max_col - min_col, 1)
                        depth_ratio = depth / region_width

                        if depth_ratio > min_arc_depth_ratio:
                            is_arc = True
                            break

                # 只有满足弧形特征才保留
                if is_arc:
                    result_mask[y_coords, x_coords] = True
                    internal_regions.append({
                        'area': area,
                        'centroid': ((min_row + max_row) // 2, (min_col + max_col) // 2)
                    })

        # -------- 诊断结果 --------
        result_pred = "Norm"
        if len(internal_regions) >= 1:
            result_pred = "CHEST_MissingBot"

        # 打印结果
        # print(f"肺底检测到 {len(internal_regions)} 个有效区域")
        # for i, region in enumerate(internal_regions):
        #     print(f"区域 {i + 1}: 面积={region['area']}, 中心={region['centroid']}")

        return {
            'pred_cls': result_pred,
            'mask': result_mask,
        }


# -------- 用于Debug --------
if __name__ == "__main__":
    import time
    import matplotlib
    from matplotlib import pyplot as plt
    from AppV2_UI_Philips.dcm_processor import load_dcm_data

    # 设置matplotlib支持中文字体
    matplotlib.rcParams['font.sans-serif'] = ['Arial']
    matplotlib.rcParams['axes.unicode_minus'] = False

    start_time = time.time()
    # -------- 漏扫顶 --------
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong1/52/LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1/73/LUNG'
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong2/43/LUNG'
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong2/79/LUNG'
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong2/82/LUNG'
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong4/98/LUNG'
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong5/4/LUNG'
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/chidong5/13/LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong5/25/LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong5/38/LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai11\13\LUNG'

    # -------- 漏扫底 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\zhusha4\6/LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\dingbao1\54\LUNG' # 会把床之间的间隙也识别为空腔
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\dingbao1\58\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\29\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong5\26\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\3\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\93\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong2\89\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong2\98\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong5\18\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong5\48\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\dingbao1\58\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai6\82\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai8\17\LUNG'
    dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai11\34\LUNG'

    # -------- 达标 --------
    # dcm_path = '/home/longkaixing/CT_QualityControl_Chest/data/DICOM/dacheng1/2/LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\59\LUNG'
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai11\19\LUNG'

    # -------- 其它不达标项 --------
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai8\2\LUNG'    # 呼吸伪影，饰物
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai8\34\LUNG'   # 呼吸伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong5\13\LUNG'  # 摆位不正，呼吸伪影，饰物
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\9\LUNG'    # 呼吸伪影，饰物
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\23\LUNG'  # 呼吸伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\25\LUNG'  # 呼吸伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\28\LUNG'  # 摆位不正，饰物
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\chidong1\74\LUNG'  # 呼吸伪影
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai1\2\LUNG'    # 呼吸伪影，饰物
    # dcm_path = r'D:\job\医共体\数据\CT_Chest\All\qianpai11\33\LUNG'    # 呼吸伪影

    # 载入数据
    data, metadata = load_dcm_data(dcm_path)

    # 肺窗
    WW = 1500
    WC = -600
    window = AdjustWindowTransform(window_width=WW, window_center=WC)

    # 实例化模型
    # model = MisAreDet_Top(crop_size=360)
    model = MisAreDet_Bot(min_area=70, ratio=3/5, WW=WW, WC=WC)
    # 调用模型预测
    result = model.pred(data)

    # -------- 可视化结果 --------
    "漏扫顶"
    # img = data[1, :, :]
    # t = A.CenterCrop(256, 256)

    "漏扫底"
    slice_img = data[-1, :, :]  # 从下往上第一张切片(切片索引肺顶为0)
    img = window(image=slice_img)['image']

    # -------- 绘图展示 --------
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))

    # 原始图像
    ax[0].imshow(img, cmap='gray')
    ax[0].set_title('Original CT')

    # 创建叠加图像
    result_mask = result['mask']
    overlay = np.zeros((*img.shape, 4))  # RGBA图像
    overlay[..., 0] = 1.0  # 红色通道
    overlay[..., 1] = 0.0  # 绿色通道
    overlay[..., 2] = 0.0  # 蓝色通道
    overlay[..., 3] = result_mask * 0.7  # Alpha通道（透明度）

    # 显示叠加结果
    ax[1].imshow(img, cmap='gray')
    ax[1].imshow(overlay, alpha=0.7)  # 叠加红色半透明区域

    pid = dcm_path.split('All\\')[-1].replace('/', '_')
    plt.title(pid)

    plt.tight_layout()
    plt.show()

    end_time = time.time()

    print(f"{result['pred_cls']}")
    print(f"耗时：{end_time - start_time:.4f} sec")
