# coding=utf-8
# AppV3_Xinyi/MPR_view.py
"""
多平面视图：三视图联动。
"""
import cv2

# 为 OpenCV 4.x/5.x 补回旧常量
if not hasattr(cv2, 'CV_8U'):
    cv2.CV_8U = 0

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal, QPointF, QPoint, QRect
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QWheelEvent, QTransform, QMouseEvent, QBrush, QColor, QFont
from PyQt5.QtWidgets import QWidget, QSizePolicy, QSlider, QLabel
import math, logging
from StyleManager import *


# 预定义一个 QPixmap / QSvgRenderer，避免每次 paintEvent 重新加载
EMPTY_BG_COLOR   = QColor(30, 30, 30)       # 卡片背景
EMPTY_BORDER_CLR = QColor(60, 60, 60)
EMPTY_TEXT_CLR   = QColor(Qt.gray)
EMPTY_ICON = None
def init_empty_icon():
    global EMPTY_ICON
    if EMPTY_ICON is None:
        # 方式 A：直接画一个 Unicode 字符
        EMPTY_ICON = QPixmap(64, 64)
        EMPTY_ICON.fill(Qt.transparent)
        p = QPainter(EMPTY_ICON)
        p.setPen(QPen(Qt.gray))
        p.setFont(QFont("Segoe MDL2 Assets", 48))   # Windows 系统自带图标字体
        p.drawText(EMPTY_ICON.rect(), Qt.AlignCenter, "\uE7C5")  # 一个 CT/MR 图标
        p.end()

class BaseView(QWidget):
    """视图基类，包含所有视图的公共功能"""
    mouse_info = pyqtSignal(int, int, int)  # z,y,x

    def __init__(self, plane='blank', parent=None, data_manager=None):
        super().__init__(parent)
        self.plane = plane.lower()
        self.data_manager = data_manager  # 必须传入DataManager

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # 基础属性
        self.is_static = False
        self.idx = 0
        self._show_mask = True
        self._pixmap = QPixmap()

        # 缓存
        self._cache_2D = {}
        self._last_mask2D_id = None
        self._last_2D_idx = None
        self._cached_mask3D_pixmap = None
        self._last_mask3D_id = None
        self._last_3D_idx = None

        # 坐标和CT值显示
        self.current_coords = None
        self.current_hu = None

        # 窗宽窗位
        self.window_width = None
        self.window_center = None

        # 基础UI设置
        self.setMouseTracking(True)
        self.setMinimumSize(120, 120)

        # 检查DataManager是否存在
        if data_manager is None:
            logging.error(f"[BaseView] DataManager不能为空！plane={plane}")
            raise ValueError("DataManager不能为空")

        # 连接DataManager信号
        self._connect_data_manager_signals()

        # 创建UI元素
        self._create_ui_elements()

        # 从DataManager初始化数据
        self._init_from_data_manager()

    def _connect_data_manager_signals(self):
        """连接DataManager信号"""
        self.data_manager.slice_data_updated.connect(self._on_slice_data_updated)
        self.data_manager.window_level_updated.connect(self._on_window_level_updated)
        self.data_manager.status_updated.connect(self._on_status_updated)
        self.data_manager.info_updated.connect(self.update_info_display)
        self.data_manager.mip_data_updated.connect(self._set_slice_from_data)

    def _create_ui_elements(self):
        """创建UI元素"""
        # 信息标签
        self.info_label = QLabel(self)
        self.info_label.setStyleSheet(info_label_style())
        self.info_label.setAlignment(Qt.AlignLeft)
        self.info_label.hide()

        # 状态标签
        self.status_label = QLabel("等待新患者数据输入...", self)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet(
            "background:rgba(0,0,0,150); color:white; font-size:14pt; border:none;"
        )
        self.status_label.raise_()
        self.status_label.hide()

    def _init_from_data_manager(self):
        """从DataManager初始化视图数据"""
        # 获取当前切片索引
        shape = self.data_manager.data_win.shape
        if self.plane == 'axi':
            self.idx = shape[0] // 2
            max_idx = shape[0] - 1
        elif self.plane == 'sag':
            self.idx = shape[2] // 2
            max_idx = shape[2] - 1
        elif self.plane == 'cor':
            self.idx = shape[1] // 2
            max_idx = shape[1] - 1
        else:
            self.idx = 0
            max_idx = 0

        # 设置切片数据
        self._set_slice_from_data()

        return max_idx  # 数据长度

    def _set_slice_from_data(self):
        """从图像数据设置切片"""
        if not self.data_manager or not self.data_manager.has_valid_data():
            self._pixmap = QPixmap()
            self.update()
            return

        # 获取当前平面的切片数据
        data_win = self.data_manager.data_win
        slice_data = None

        if self.plane == 'axi':
            if self.idx < data_win.shape[0]:
                slice_data = data_win[self.idx, :, :]
            else:
                slice_data = None
        elif self.plane == 'sag':
            if self.idx < data_win.shape[2]:
                slice_data = data_win[:, :, self.idx]
            else:
                slice_data = None
        elif self.plane == 'cor':
            if self.idx < data_win.shape[1]:
                slice_data = data_win[:, self.idx, :]
            else:
                slice_data = None
        elif self.plane == 'mip':
            # MIP视图从DataManager获取MIP数据（不从data_win提取）
            logging.debug(f"[MPR_view] Getting MIP data, plane={self.plane}")
            slice_data = self.data_manager.get_mip_data()
            logging.debug(
                f"[MPR_view] MIP data type: {type(slice_data)}, shape: {getattr(slice_data, 'shape', 'N/A')}, dtype: {getattr(slice_data, 'dtype', 'N/A')}")
        else:
            slice_data = None

        # 如果切片数据无效，显示空图像
        if slice_data is None:
            logging.debug(f"[MPR_view] slice_data is None, plane={self.plane}")
            self._pixmap = QPixmap()
            self.update()
            return

        # 确保是 numpy 数组
        if not isinstance(slice_data, np.ndarray):
            logging.error(f"[MPR_view] slice_data is not ndarray: {type(slice_data)}")
            self._pixmap = QPixmap()
            self.update()
            return

        # 确保数据有效
        if slice_data.size == 0:
            logging.debug(f"[MPR_view] slice_data size is 0")
            self._pixmap = QPixmap()
            self.update()
            return

        # 转换为QPixmap
        try:
            logging.debug(f"[MPR_view] Converting to pixmap, shape={slice_data.shape}, dtype={slice_data.dtype}")
            img = np.ascontiguousarray(slice_data)
            logging.debug(f"[MPR_view] ascontiguousarray done")
            h, w = img.shape
            logging.debug(f"[MPR_view] got shape: {h}x{w}")

            # 确保数据类型是 uint8
            if img.dtype != np.uint8:
                logging.debug(f"[MPR_view] Converting dtype from {img.dtype} to uint8")
                # 归一化到 0-255
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    img = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                else:
                    img = np.zeros_like(img, dtype=np.uint8)
                img = np.ascontiguousarray(img)  # 确保连续

            logging.debug(f"[MPR_view] Creating QImage")
            qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
            logging.debug(f"[MPR_view] QImage created")
            self._pixmap = QPixmap.fromImage(qimg)
            logging.debug(f"[MPR_view] QPixmap created")
        except Exception as e:
            logging.error(f"[MPR_view-_set_slice_from_data] 图像转换失败: {e}")
            import traceback
            logging.error(traceback.format_exc())
            self._pixmap = QPixmap()

        # 更新视图
        self.update()
        logging.debug(f"[MPR_view-_set_slice_from_data] 切片更新成功，plane={self.plane}, idx={self.idx}")
    # def _set_slice_from_data(self):
    #     """从图像数据设置切片"""
    #     if not self.data_manager or not self.data_manager.has_valid_data():
    #         self._pixmap = QPixmap()
    #         self.update()
    #         return
    #
    #     # 获取当前平面的切片数据
    #     data_win = self.data_manager.data_win
    #     if self.plane == 'axi':
    #         if self.idx < data_win.shape[0]:
    #             slice_data = data_win[self.idx, :, :]
    #         else:
    #             slice_data = None
    #     elif self.plane == 'sag':
    #         if self.idx < data_win.shape[2]:
    #             slice_data = data_win[:, :, self.idx]
    #         else:
    #             slice_data = None
    #     elif self.plane == 'cor':
    #         if self.idx < data_win.shape[1]:
    #             slice_data = data_win[:, self.idx, :]
    #         else:
    #             slice_data = None
    #     elif self.plane == 'mip':
    #         # MIP视图从DataManager获取MIP数据（不从data_win提取）
    #         slice_data = self.data_manager.get_mip_data()
    #     else:
    #         slice_data = None
    #
    #     # 如果切片数据无效，显示空图像
    #     if slice_data is None or slice_data.size == 0:
    #         self._pixmap = QPixmap()
    #         self.update()
    #         return
    #
    #     # 转换为QPixmap
    #     try:
    #         img = np.ascontiguousarray(slice_data)
    #         h, w = img.shape
    #
    #         # 确保图像数据有效
    #         if h > 0 and w > 0:
    #             qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
    #             self._pixmap = QPixmap.fromImage(qimg)
    #         else:
    #             self._pixmap = QPixmap()
    #     except Exception as e:
    #         logging.error(f"[MPR_view-_set_slice_from_data] 图像转换失败: {e}")
    #         self._pixmap = QPixmap()
    #
    #     # 更新视图
    #     self.update()
    #     logging.debug(f"[MPR_view-_set_slice_from_data] 切片更新成功，plane={self.plane}, idx={self.idx}")

    def _on_slice_data_updated(self, plane: str, idx: int):
        """处理切片数据更新"""
        if plane != self.plane:
            return

        self.idx = idx
        self._set_slice_from_data()

    def _on_window_level_updated(self, ww, wl):
        """处理窗宽窗位更新"""
        self.set_window_level(ww, wl)
        self._set_slice_from_data()

    @staticmethod
    def _on_status_updated(status: str):
        """处理状态更新"""
        # logging.debug(f"[BaseView] 状态更新: {status}")
        pass

    def draw_window_level_info(self, painter):
        """在右下角绘制窗宽窗位信息"""
        if self.window_width is None or self.window_center is None:
            return

        # 设置字体和颜色
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#EEE8AA"))

        # 绘制文本
        text_ww = f"WW: {self.window_width}"
        text_wc = f"WC: {self.window_center}"

        # 计算文本位置（右下角）
        margin = 10
        text_rect_ww = painter.fontMetrics().boundingRect(text_ww)
        text_rect_wc = painter.fontMetrics().boundingRect(text_wc)

        x_pos = self.width() - max(text_rect_ww.width(), text_rect_wc.width()) - margin
        y_pos_ww = self.height() - margin - text_rect_ww.height() - text_rect_wc.height()
        y_pos_wc = self.height() - margin - text_rect_wc.height()

        painter.drawText(x_pos, y_pos_ww, text_ww)
        painter.drawText(x_pos, y_pos_wc, text_wc)

    def set_window_level(self, ww, wc):
        """设置窗宽窗位值"""
        self.window_width = ww
        self.window_center = wc
        self.update()

    def draw_coordinates(self, painter):
        """在视图左下角绘制坐标信息"""
        if not self.current_coords:
            return

        # 设置字体和颜色
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#87CEFA"))

        # 绘制坐标文本
        text = self.current_coords
        if self.current_hu is not None:
            text += f" Val: {self.current_hu:.1f} HU"

        # 计算文本位置（左下角）
        text_rect = painter.fontMetrics().boundingRect(text)
        x_pos = 10
        y_pos = self.height() - 10

        painter.drawText(x_pos, y_pos, text)

    def _draw_default_placeholder(self, painter):
        """默认的占位绘制逻辑 - 使用与真实数据相同的布局"""
        init_empty_icon()

        # 获取占位图像尺寸（从 DataManager 获取）
        if self.data_manager and hasattr(self.data_manager, '_placeholder_image'):
            placeholder_image = self.data_manager._placeholder_image
            if placeholder_image is not None and placeholder_image.size > 0:
                src_h, src_w = placeholder_image.shape
            else:
                src_h, src_w = 512, 512  # 默认CT图像尺寸
        else:
            src_h, src_w = 512, 512  # 默认CT图像尺寸

        # 获取控件尺寸
        widget_w = self.width()
        widget_h = self.height()

        # 根据视图类型计算布局
        if isinstance(self, MPRView):
            # MPRView的布局逻辑
            # 计算正方形区域（和真实数据一样）
            square_size = min(widget_w, widget_h)
            x0 = int((widget_w - square_size) // 2)
            y0 = int((widget_h - square_size) // 2)

            # 计算目标绘图区域（使用占位图像的宽高比）
            src_ratio = src_h / src_w if src_w > 0 else 1.0
            dst_ratio = max(src_ratio, 0.75)

            max_side = square_size
            if dst_ratio <= 1.0:
                dst_w = max_side
                dst_h = dst_w * dst_ratio
            else:
                dst_h = max_side
                dst_w = dst_h / dst_ratio

            # 计算偏移量（模拟MPRView的布局）
            offset_x0 = x0
            offset_y0 = y0 + (square_size - dst_h) // 2

            # 绘制区域就是计算出的目标区域
            card = QRect(
                int(offset_x0),
                int(offset_y0),
                int(dst_w),
                int(dst_h)
            )

        elif isinstance(self, SingleView):
            # SingleView的布局逻辑
            # 计算等比例缩放
            scale_w = widget_w / src_w if src_w > 0 else 1.0
            scale_h = widget_h / src_h if src_h > 0 else 1.0
            scale = min(scale_w, scale_h)

            # 计算居中后的尺寸和位置
            dst_w = int(src_w * scale)
            dst_h = int(src_h * scale)

            card = QRect(
                int((widget_w - dst_w) // 2),
                int((widget_h - dst_h) // 2),
                dst_w,
                dst_h
            )
        else:
            # 基类的默认布局
            # 计算中心正方形区域，但保持一些边距
            square_size = int(min(widget_w, widget_h) * 0.9)  # 90%尺寸，留一些边距
            card = QRect(
                int((widget_w - square_size) // 2),
                int((widget_h - square_size) // 2),
                square_size,
                square_size
            )

        # 圆角矩形背景
        painter.setBrush(QBrush(EMPTY_BG_COLOR))
        painter.setPen(QPen(EMPTY_BORDER_CLR, 1))
        painter.drawRoundedRect(card, 12, 12)

        # 图标
        icon_rect = EMPTY_ICON.rect()
        icon_rect.moveCenter(card.center() - QPoint(0, 25))
        painter.drawPixmap(icon_rect.topLeft(), EMPTY_ICON)

        if self.plane == 'mip':
            text = "MIP图像未生成"
        else:
            text = "等待患者数据输入..."

        # 计算文本位置（在图标下方）
        text_center_x = card.center().x()
        text_center_y = card.center().y() + 50

        # 调用 _draw_placeholder_text 方法绘制文本
        self._draw_placeholder_text(painter, text, text_center_x, text_center_y)

    @staticmethod
    def _draw_placeholder_text(painter, text, center_x, center_y):
        """绘制占位文字的通用函数"""
        painter.setPen(QColor("#FFFFFF"))
        font = QFont("Segoe UI", 11)
        painter.setFont(font)

        text_rect = painter.fontMetrics().boundingRect(text)

        # 确保使用整数坐标
        x_int = int(center_x - text_rect.width() // 2)
        y_int = int(center_y - text_rect.height() // 2)

        # 绘制半透明背景
        painter.setBrush(QColor(0, 0, 0, 150))
        painter.setPen(Qt.NoPen)
        bg_rect = text_rect.adjusted(-10, -5, 10, 5)
        bg_rect.moveTo(x_int - 10, y_int - 5)
        painter.drawRoundedRect(bg_rect, 5, 5)

        # 绘制文字
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(x_int, y_int + text_rect.height() - painter.fontMetrics().descent(), text)

    def draw_TopBot_masks(self, painter):
        """绘制胸顶、底漏扫掩码（带缓存）"""
        if not hasattr(self, 'masks_2D') or not self.masks_2D:
            return

        for item in self.masks_2D:
            mask_data, z, color = item['mask'], item['slice_idx'], item.get('color', [0, 0, 255, 50])
            if self.idx != z:
                continue

            # [新增] 统一处理 mask 数据：支持 numpy 数组 和 数据库反序列化的字典
            mask = self._resolve_mask(mask_data)
            if mask is None:
                continue

            key = (id(mask) if isinstance(mask, np.ndarray) else hash(str(mask_data)), z)
            if key not in self._cache_2D:
                h, w = mask.shape
                rgba = np.zeros((h, w, 4), dtype=np.uint8)
                rgba[mask > 0] = color
                qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888)
                self._cache_2D[key] = QPixmap.fromImage(qimg).scaled(
                    self._draw_pixmap.width(), self._draw_pixmap.height(),
                    Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

            painter.drawPixmap(int(self.offset_x0),
                               int(self.offset_y0),
                               self._cache_2D[key])

    def _resolve_mask(self, mask_data):
        """将 mask 数据统一解析为 numpy 数组"""
        # 已经是 numpy 数组（实时推理时）
        if isinstance(mask_data, np.ndarray):
            return mask_data

        # 从数据库反序列化的字典格式
        if isinstance(mask_data, dict):
            shape = mask_data.get('shape')
            coords = mask_data.get('coords')
            if shape and coords is not None:
                mask = np.zeros(shape, dtype=np.uint8)
                if coords:  # 非空列表
                    coords_arr = np.array(coords)
                    mask[coords_arr[:, 0], coords_arr[:, 1]] = 1  # 2D mask
                return mask
            # 被截断的情况
            if mask_data.get('sparse') == 'truncated':
                logging.warning("[MPR_view-_resolve_mask] mask 数据被截断，无法重建")
                return None

        # 字符串或其他异常类型
        if isinstance(mask_data, str):
            logging.warning(f"[MPR_view-_resolve_mask] mask 为字符串: {mask_data[:50]}...")
            return None

        logging.warning(f"[MPR_view-_resolve_mask] 未知的 mask 类型: {type(mask_data)}")
        return None

    def draw_metal_mask(self, painter):
        """绘制金属掩码（带缓存）"""
        if not hasattr(self, 'mask_3D') or self.mask_3D is None:
            return

        # 提取当前平面的掩码切片
        if self.plane == 'axi':
            mask_slice = self.mask_3D[self.idx, :, :]
        elif self.plane == 'sag':
            mask_slice = self.mask_3D[:, :, self.idx]
        elif self.plane == 'cor':
            mask_slice = self.mask_3D[:, self.idx, :]
        else:
            return

        if self._cached_mask3D_pixmap is None:
            # 生成一次即可
            h, w = mask_slice.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[mask_slice > 0] = [255, 0, 0, 128]  # 红色半透明
            qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888)
            self._cached_mask3D_pixmap = QPixmap.fromImage(qimg).scaled(
                self._draw_pixmap.width(),
                self._draw_pixmap.height(),
                Qt.IgnoreAspectRatio,
                Qt.SmoothTransformation
            )

        painter.drawPixmap(
            int(self.offset_x0),
            int(self.offset_y0),
            self._cached_mask3D_pixmap
        )

    @staticmethod
    def _prepare_mask_pixmap(mask, color):
        """准备掩码的QPixmap"""
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[mask > 0] = color
        qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888)
        return QPixmap.fromImage(qimg)

    def update_info_display(self):
        """更新视图中的患者信息显示"""
        if not self.data_manager:
            return

        metadata = self.data_manager.metadata
        info_text = ""
        if 'PatientName' in metadata:
            info_text += f"Name: {metadata['PatientName']}\n"
        if 'PatientID' in metadata:
            info_text += f"ID: {metadata['PatientID']}\n"
        if 'StudyDate' in metadata:
            info_text += f"Date: {metadata['StudyDate']}\n"
        if 'StudyTime' in metadata:
            info_text += f"Time: {metadata['StudyTime']}"

        self.info_label.setText(info_text)
        self.info_label.adjustSize()

    def resizeEvent(self, event):
        """重写 resizeEvent 以保持信息标签在左上角"""
        super().resizeEvent(event)
        self.status_label.resize(self.size())
        if hasattr(self, 'info_label'):
            self.info_label.move(10, 10)

    def show_status(self, text="等待新患者数据输入..."):
        self.status_label.setText(text)
        self.status_label.show()

    def hide_status(self):
        self.status_label.hide()

    def set_mask_visible(self, visible: bool):
        """设置掩码显示/隐藏"""
        if self._show_mask != visible:
            self._show_mask = visible
            self.update()

    def clear(self):
        """清空视图"""
        self._pixmap = QPixmap()
        self.update()

    def clear_scene(self):
        """清空当前视图：切片、掩码、十字线全部置空"""
        self.idx = 0
        self._cache_2D.clear()
        self._cached_mask3D_pixmap = None
        self._last_mask2D_id = None
        self._last_2D_idx = None
        self._last_mask3D_id = None
        self._last_3D_idx = None
        self._pixmap = QPixmap()
        self.update()

    def set_slice(self, np_slice=None, plane=None, idx=0):
        """
        设置切片（子类应重写此方法）
        提供默认实现以避免 AttributeError
        """
        if plane:
            self.plane = plane.lower()
        self.idx = idx
        self._set_slice_from_data()


class MPRView(BaseView):
    """轻量多平面重建视图：显示切片 + 鼠标联动"""
    mouse_moved = pyqtSignal(QPointF)  # 传出鼠标在图像里的归一化坐标 (0~1)
    crosshair_dragged = pyqtSignal(list)  # [x_phys, y_phys, z_phys]

    def __init__(self, plane='blank', parent=None, data_manager=None):
        super().__init__(plane, parent, data_manager)

        # MPRView特有属性
        self.crosshair_pos = None
        self.crosshair_visible = True
        self._dragging = False

        # 偏移量属性
        self.x0 = 0
        self.y0 = 0
        self.offset_x0 = 0
        self.offset_y0 = 0

        # MPRView特有样式
        self.setStyleSheet(mpr_container_style())

        # 从DataManager获取数据
        self.masks_2D = self.data_manager.masks_2D
        self.mask_3D = self.data_manager.mask_3D

    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.begin(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 检查是否有有效数据
        if not self.data_manager.has_valid_data():
            self._draw_default_placeholder(painter)
            return

        if self._pixmap.isNull():
            self._draw_default_placeholder(painter)  # 使用统一的占位绘制
            painter.end()
            return

        # MIP视图的特殊绘制
        if self.plane == 'mip':
            self._draw_mip_view(painter)
            return

        # -------- 绘制窗宽窗位信息 --------
        if self.window_width and self.window_center:
            self.draw_window_level_info(painter)

        # 计算绘制区域
        self._calculate_draw_area()

        # 绘制图像
        painter.save()
        painter.drawPixmap(int(self.offset_x0), int(self.offset_y0),
                           int(self.dst_w), int(self.dst_h), self._pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.restore()

        # 保存一份供坐标转换
        self._draw_pixmap = self._pixmap.scaled(int(self.dst_w), int(self.dst_h),
                                                Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

        # 绘制十字线和掩码
        self._draw_crosshair_and_masks(painter)

        # -------- 绘制坐标信息 --------
        if self.current_coords:
            self.draw_coordinates(painter)

    def _draw_mip_view(self, painter):
        """绘制MIP视图"""
        # 计算正方形区域
        widget_w = self.width()
        widget_h = self.height()
        square_size = min(widget_w, widget_h)
        self.x0 = (widget_w - square_size) // 2
        self.y0 = (widget_h - square_size) // 2

        # 计算目标绘图区域
        src_h, src_w = self._pixmap.height(), self._pixmap.width()
        src_ratio = src_h / src_w
        dst_ratio = max(src_ratio, 0.75)

        max_side = square_size
        if dst_ratio <= 1.0:
            dst_w = max_side
            dst_h = dst_w * dst_ratio
        else:
            dst_h = max_side
            dst_w = dst_h / dst_ratio

        self.dst_w = dst_w
        self.dst_h = dst_h

        # 计算偏移量
        self.offset_x0 = self.x0 + (square_size - dst_w) // 2
        self.offset_y0 = self.y0 + (square_size - dst_h) // 2

        # 绘制图像
        painter.save()
        painter.drawPixmap(int(self.offset_x0), int(self.offset_y0),
                           int(dst_w), int(dst_h), self._pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.restore()

        # 保存一份供坐标转换
        self._draw_pixmap = self._pixmap.scaled(int(dst_w), int(dst_h),
                                                Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

    def _calculate_draw_area(self):
        """计算绘制区域"""
        widget_w = self.width()
        widget_h = self.height()

        # 计算正方形区域
        square_size = min(widget_w, widget_h)
        self.x0 = (widget_w - square_size) // 2
        self.y0 = (widget_h - square_size) // 2

        # 检查 pixmap 是否有效
        if self._pixmap.isNull():
            # 如果 pixmap 为空，使用占位图像尺寸
            if self.data_manager and hasattr(self.data_manager, '_placeholder_image'):
                placeholder_image = self.data_manager._placeholder_image
                if placeholder_image is not None and placeholder_image.size > 0:
                    src_h, src_w = placeholder_image.shape
                else:
                    src_h, src_w = 512, 512  # 默认CT图像尺寸
            else:
                src_h, src_w = 512, 512  # 默认CT图像尺寸
        else:
            src_h, src_w = self._pixmap.height(), self._pixmap.width()

        # 确保 src_w 不为零
        src_w = max(src_w, 1)

        src_ratio = src_h / src_w
        dst_ratio = max(src_ratio, 0.75)

        max_side = min(self.width(), self.height())
        if dst_ratio <= 1.0:
            dst_w = max_side
            dst_h = dst_w * dst_ratio
        else:
            dst_h = max_side
            dst_w = dst_h / dst_ratio

        self.dst_w = dst_w
        self.dst_h = dst_h

        # 计算偏移量
        self.offset_x0 = self.x0
        self.offset_y0 = self.y0 + (widget_h - dst_h) // 2

    def _draw_crosshair_and_masks(self, painter):
        """绘制十字线和掩码"""
        # 绘制掩码（与十字线状态无关）
        if self._show_mask:
            if self.plane == 'axi' and hasattr(self, 'masks_2D') and self.masks_2D:
                self.draw_TopBot_masks(painter)

            if hasattr(self, 'mask_3D') and self.mask_3D is not None:
                self.draw_metal_mask(painter)

        # 绘制十字线
        if self.crosshair_pos is None or not self.crosshair_visible:
            return

        vz, vy, vx = self.crosshair_pos

        if self.plane == 'axi':
            # 水平线（粉红色 - 冠状面位置）
            _, py = self._vox_to_pix_global(vz, vy, vx)
            if py is not None:
                painter.setPen(QPen(Qt.magenta, 1))
                painter.drawLine(0, int(py), self.width(), int(py))

            # 垂直线（蓝色 - 矢状面位置）
            px, _ = self._vox_to_pix_global(vz, vy, vx)
            if px is not None:
                painter.setPen(QPen(Qt.blue, 1))
                painter.drawLine(int(px), 0, int(px), self.height())

        elif self.plane == 'sag':
            # 水平线（黄色 - 轴位面位置）
            _, py = self._vox_to_pix_global(vz, vy, vx)
            if py is not None:
                painter.setPen(QPen(Qt.yellow, 1))
                painter.drawLine(0, int(py), self.width(), int(py))

            # 垂直线（粉红色 - 冠状面位置）
            px, _ = self._vox_to_pix_global(vz, vy, vx)
            if px is not None:
                painter.setPen(QPen(Qt.magenta, 1))
                painter.drawLine(int(px), 0, int(px), self.height())

        elif self.plane == 'cor':
            # 水平线（黄色 - 轴位面位置）
            _, py = self._vox_to_pix_global(vz, vy, vx)
            if py is not None:
                painter.setPen(QPen(Qt.yellow, 1))
                painter.drawLine(0, int(py), self.width(), int(py))

            # 垂直线（蓝色 - 矢状面位置）
            px, _ = self._vox_to_pix_global(vz, vy, vx)
            if px is not None:
                painter.setPen(QPen(Qt.blue, 1))
                painter.drawLine(int(px), 0, int(px), self.height())

    def _vox_to_pix_global(self, vz, vy, vx):
        px, py = self._vox_to_pix_local(vz, vy, vx)
        if px is None or py is None:
            return None, None

        px_global = self.offset_x0 + px
        py_global = self.offset_y0 + py

        return px_global, py_global

    def _vox_to_pix_local(self, vz, vy, vx):
        """将体素索引转换为图像内部坐标"""
        if self._pixmap.isNull():
            return None, None

        # 归一化 0~1
        shape = self.data_manager.data.shape
        if self.plane == 'axi':
            norm_x = (vx + 0.5) / shape[2]
            norm_y = (vy + 0.5) / shape[1]
        elif self.plane == 'sag':
            norm_x = (vy + 0.5) / shape[1]
            norm_y = (vz + 0.5) / shape[0]
        elif self.plane == 'cor':
            norm_x = (vx + 0.5) / shape[2]
            norm_y = (vz + 0.5) / shape[0]
        else:
            return None, None

        # 转换为图像内部坐标
        px = norm_x * self.dst_w
        py = norm_y * self.dst_h

        return px, py

    def _mouse_to_vox(self, ev):
        """将鼠标位置转换为体素索引坐标"""
        if self._pixmap.isNull() or not hasattr(self, '_draw_pixmap') or self._draw_pixmap is None:
            return None

        # 计算鼠标在图像坐标系中的位置
        gx = ev.x() - self.offset_x0
        gy = ev.y() - self.offset_y0

        # 归一化 0~1
        norm_x = max(0, min(1, gx / self._draw_pixmap.width()))
        norm_y = max(0, min(1, gy / self._draw_pixmap.height()))

        # 转换为体素坐标
        size = np.array(self.data_manager.data.shape)

        if self.plane == 'axi':
            x = int(np.clip(norm_x * size[2], 0, size[2] - 1))
            y = int(np.clip(norm_y * size[1], 0, size[1] - 1))
            z = self.idx
        elif self.plane == 'sag':
            x = self.idx
            y = int(np.clip(norm_x * size[1], 0, size[1] - 1))
            z = int(np.clip(norm_y * size[0], 0, size[0] - 1))
        elif self.plane == 'cor':
            x = int(np.clip(norm_x * size[2], 0, size[2] - 1))
            y = self.idx
            z = int(np.clip(norm_y * size[0], 0, size[0] - 1))
        else:
            return None

        return [z, y, x]

    # -------- 鼠标操作事件 --------
    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return super().mousePressEvent(ev)

        self._dragging = True
        self._update_crosshair(ev)

        return None

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = False

    def mouseMoveEvent(self, ev):
        if self.is_static:
            return

        if ev.buttons() & Qt.LeftButton:
            self._update_crosshair(ev)
        else:
            self._show_ct_info(ev)

    def _update_crosshair(self, ev):
        """更新十字准线显示"""
        pos_vox = self._mouse_to_vox(ev)
        if pos_vox is not None:
            self.crosshair_dragged.emit(pos_vox)

    def _show_ct_info(self, ev):
        """显示鼠标所在位置的图像坐标，用于查看CT值"""
        pos_vox = self._mouse_to_vox(ev)
        if pos_vox is None:
            return

        z, y, x = pos_vox
        self.mouse_info.emit(z, y, x)

    def set_crosshair(self, pos_vox):
        """设置十字准线"""
        self.crosshair_pos = pos_vox
        self.update()

    def set_crosshair_visible(self, visible: bool):
        """设置十字线是否显示"""
        if self.crosshair_visible != visible:
            self.crosshair_visible = visible
            self.update()

    def reset(self):
        """复位：十字线回到当前显示区域的中心"""
        if self.data_manager.data is None or not hasattr(self, '_draw_pixmap') or self._draw_pixmap is None:
            return

        # 计算图像中心
        norm_x = 0.5
        norm_y = 0.5

        size = np.array(self.data_manager.data.shape)

        if self.plane == 'axi':
            x = int(np.clip(norm_x * size[2], 0, size[2] - 1))
            y = int(np.clip(norm_y * size[1], 0, size[1] - 1))
            z = self.idx
        elif self.plane == 'sag':
            x = self.idx
            y = int(np.clip(norm_x * size[1], 0, size[1] - 1))
            z = int(np.clip(norm_y * size[0], 0, size[0] - 1))
        elif self.plane == 'cor':
            x = int(np.clip(norm_x * size[2], 0, size[2] - 1))
            y = self.idx
            z = int(np.clip(norm_y * size[0], 0, size[0] - 1))
        else:
            return

        self.set_crosshair([z, y, x])

    def set_slice(self, np_slice=None, plane=None, idx=0):
        """设置切片"""
        self.plane = plane.lower() if plane else self.plane
        self.idx = idx

        # # 所有视图都设置扩展策略
        # self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # MIP视图特殊处理
        if self.plane == 'mip':
            self.is_static = True
            self.crosshair_visible = False
            self._show_mask = False

            if np_slice is not None and np_slice.size > 0:
                img = np.ascontiguousarray(np_slice)
                h, w = img.shape

                try:
                    qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
                    self._pixmap = QPixmap.fromImage(qimg)
                except Exception as e:
                    logging.error(f"[MPRView.set_slice] MIP图像转换失败: {e}")
                    self._pixmap = QPixmap()
            else:
                self._pixmap = QPixmap()

            self._draw_pixmap = None
            self.update()
            return

        if np_slice is None or np_slice.size == 0:
            self._pixmap = QPixmap()
            self.show_status("等待新患者数据输入...")
            self.update()
            return

        # 有图 → 隐藏提示
        self.hide_status()

        img = np.ascontiguousarray(np_slice)
        h, w = img.shape
        qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
        self._pixmap = QPixmap.fromImage(qimg)

        # 更新掩码数据
        masks_2D = self.data_manager.masks_2D
        mask_3D = self.data_manager.mask_3D

        # 掩码缓存失效标记
        mask2D_id = id(masks_2D)
        if mask2D_id != self._last_mask2D_id or idx != self._last_2D_idx:
            self._cache_2D.clear()
            self._last_mask2D_id = mask2D_id
            self._last_2D_idx = idx

        mask3D_id = id(mask_3D)
        if mask3D_id != self._last_mask3D_id or idx != self._last_3D_idx:
            self._cached_mask3D_pixmap = None
            self._last_mask3D_id = mask3D_id
            self._last_3D_idx = idx

        # 显示或隐藏病人信息标签
        if self.plane == 'mip':
            self.info_label.hide()
        else:
            self.info_label.show()

        # 刷新视图
        self.update()
        self.repaint()
        self.show()

        # 预缓存金属掩码
        if mask_3D is not None:
            if self.plane == 'axi':
                mask_slice = mask_3D[self.idx, :, :]
            elif self.plane == 'sag':
                mask_slice = mask_3D[:, :, self.idx]
            elif self.plane == 'cor':
                mask_slice = mask_3D[:, self.idx, :]
            else:
                mask_slice = None

            if mask_slice is not None:
                key = (id(mask_3D), self.idx)
                if key not in self._cache_2D:
                    rgba = np.zeros((*mask_slice.shape, 4), dtype=np.uint8)
                    rgba[mask_slice > 0] = [255, 0, 0, 128]
                    qimg = QImage(rgba.tobytes(), *mask_slice.shape[::-1],
                                  4 * mask_slice.shape[1], QImage.Format_RGBA8888)
                    self._cache_2D[key] = QPixmap.fromImage(qimg).scaled(
                        self._pixmap.width(), self._pixmap.height(),
                        Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


class SingleView(BaseView):
    """单视图：实现缩放/平移"""
    def __init__(self, plane='axi', parent=None, data_manager=None):
        super().__init__(plane, parent, data_manager)

        # SingleView特有属性
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        self._mouse_mode = None
        self._v_stretch_ratio = 1.0

        # 缩放相关
        self._zoom_anchor_y = 0
        self._zoom_base_scale = 1.0
        self._zoom_sensitivity = 0.01

        # 样式
        self.setStyleSheet(single_container_style())
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(200, 200)
        # self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # 添加滑块
        self.slider = QSlider(Qt.Vertical)
        self.slider.setStyleSheet(slice_slider_style_V())
        self.slider.setRange(0, 0)  # 初始为0，后续根据数据形状设置
        self.slider.setValue(0)
        self.slider.valueChanged.connect(self._on_slider_changed)   # 滑块值更新->切片索引更新
        self.slider.setInvertedAppearance(True)

        # 显示信息标签
        self.info_label.show()

    def _init_from_data_manager(self):
        """重写：从DataManager初始化视图数据，并更新滑块范围"""
        max_idx = super()._init_from_data_manager()

        # 更新滑块范围
        if hasattr(self, 'slider'):
            self.slider.setRange(0, max(max_idx, 0))
            self.slider.setValue(self.idx)

        return max_idx

    def _on_slider_changed(self, value):
        """从DataManager获取当前切片数据并更新显示"""
        # 更新当前索引
        old_idx = self.idx
        self.idx = value

        # 重新获取并显示切片
        self._set_slice_from_data()

        if not self.data_manager or self.data_manager.data_win is None:
            # 计算当前切片中心的体素坐标
            shape = self.data_manager.data.shape
            if self.plane == 'axi':
                z, y, x = self.idx, shape[1] // 2, shape[2] // 2
            elif self.plane == 'sag':
                z, y, x = shape[0] // 2, shape[1] // 2, self.idx
            elif self.plane == 'cor':
                z, y, x = shape[0] // 2, self.idx, shape[2] // 2
            else:
                return

            # 发出信号，更新坐标显示
            self.mouse_info.emit(z, y, x)

        logging.debug(f"[SingleView] 滑块变化: {old_idx} -> {value}, plane={self.plane}")

    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.begin(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 检查是否有有效数据
        if (self.data_manager is None or
                not self.data_manager.has_valid_data()):
            self._draw_default_placeholder(painter)
            painter.end()
            return

        # 检查是否有有效的 pixmap，如果没有也显示占位符
        if self._pixmap.isNull() or self._pixmap.width() == 0 or self._pixmap.height() == 0:
            self._draw_default_placeholder(painter)
            painter.end()
            return

        # MIP视图的特殊绘制
        if self.plane == 'mip':
            self._draw_mip_view(painter)
            painter.end()
            return

        # 计算正方形区域
        vw, vh = self.width(), self.height()

        # 计算等比例缩放
        pm_w = self._pixmap.width()
        pm_h = self._pixmap.height()

        scale_w = vw / pm_w
        scale_h = vh / pm_h
        scale = min(scale_w, scale_h)

        # 图像缩放
        final_scale = scale * self._scale

        # 控件几何中心
        cx = vw // 2
        cy = vh // 2

        transform = QTransform()
        transform.translate(cx + self._offset.x(), cy + self._offset.y())
        transform.scale(final_scale, final_scale)
        transform.translate(-pm_w / 2.0, -pm_h / 2.0)

        # 画背景图
        painter.setTransform(transform)
        painter.drawPixmap(0, 0, self._pixmap)

        # 画掩码
        if self._show_mask:
            self._draw_masks(painter)

        # 恢复变换
        painter.resetTransform()

        # 绘制坐标信息
        if self.current_coords:
            self.draw_coordinates(painter)

        # 绘制窗宽窗位信息
        if self.window_width and self.window_center:
            self.draw_window_level_info(painter)

    def _draw_masks(self, painter):
        """绘制所有掩码"""
        # 绘制胸顶、底漏扫掩码
        if hasattr(self.data_manager, 'masks_2D') and self.data_manager.masks_2D and self.plane == 'axi':
            self._draw_TopBot_masks(painter)

        # 绘制金属伪影掩码
        if hasattr(self.data_manager, 'mask_3D'):
            self._draw_metal_mask(painter)

    def _draw_TopBot_masks(self, painter):
        """绘制胸顶、底漏扫掩码"""
        masks_2D = self.data_manager.masks_2D
        for item in masks_2D:
            mask_data, z, color = item['mask'], item['slice_idx'], item.get('color', [0, 0, 255, 50])
            if z != self.idx:
                continue

            # [新增] 统一处理 mask 数据
            mask = self._resolve_mask(mask_data)
            if mask is None:
                continue

            if self._v_stretch_ratio != 1.0:
                h, w = mask.shape
                new_h = int(h * self._v_stretch_ratio)
                mask = mask.astype(np.uint8)
                mask = cv2.resize(mask, (w, new_h), interpolation=cv2.INTER_NEAREST)

            key = (id(mask) if isinstance(mask, np.ndarray) else hash(str(mask_data)), z, self._v_stretch_ratio)
            if key not in self._cache_2D:
                self._cache_2D[key] = self._prepare_mask_pixmap(mask, color)

            pm = self._cache_2D[key]
            painter.drawPixmap(0, 0, pm.scaled(self._pixmap.width(), self._pixmap.height(),
                                               Qt.IgnoreAspectRatio, Qt.SmoothTransformation))

    def _resolve_mask(self, mask_data):
        """将 mask 数据统一解析为 numpy 数组"""
        # 已经是 numpy 数组（实时推理时）
        if isinstance(mask_data, np.ndarray):
            return mask_data

        # 从数据库反序列化的字典格式
        if isinstance(mask_data, dict):
            shape = mask_data.get('shape')
            coords = mask_data.get('coords')
            if shape and coords is not None:
                mask = np.zeros(shape, dtype=np.uint8)
                if coords:  # 非空列表
                    coords_arr = np.array(coords)
                    mask[coords_arr[:, 0], coords_arr[:, 1]] = 1  # 2D mask
                return mask
            # 被截断的情况
            if mask_data.get('sparse') == 'truncated':
                logging.warning("[MPR_view-_resolve_mask] mask 数据被截断，无法重建")
                return None

        # 字符串或其他异常类型
        if isinstance(mask_data, str):
            logging.warning(f"[MPR_view-_resolve_mask] mask 为字符串: {mask_data[:50]}...")
            return None

        logging.warning(f"[MPR_view-_resolve_mask] 未知的 mask 类型: {type(mask_data)}")
        return None

    def _draw_metal_mask(self, painter):
        """绘制金属伪影掩码"""
        mask_3D = self.data_manager.mask_3D
        if mask_3D is None:
            return

        # 提取当前平面的掩码切片
        if self.plane == 'axi':
            mask = mask_3D[self.idx, :, :]
        elif self.plane == 'sag':
            mask = mask_3D[:, :, self.idx]
        elif self.plane == 'cor':
            mask = mask_3D[:, self.idx, :]
        else:
            return

        if self._v_stretch_ratio != 1.0:
            h, w = mask.shape
            new_h = int(h * self._v_stretch_ratio)
            mask = mask.astype(np.uint8)
            mask = cv2.resize(mask, (w, new_h), interpolation=cv2.INTER_NEAREST)

        key = (id(mask_3D), self.idx, self._v_stretch_ratio)
        if key not in self._cache_2D:
            self._cache_2D[key] = self._prepare_mask_pixmap(mask, [255, 0, 0, 128])

        pm = self._cache_2D[key]
        painter.drawPixmap(0, 0, pm.scaled(self._pixmap.width(), self._pixmap.height(),
                                           Qt.IgnoreAspectRatio, Qt.SmoothTransformation))

    def _mouse_to_vox(self, pos):
        """将鼠标位置转换为体素索引坐标"""
        if self._pixmap.isNull():
            return None

        # 计算相对图像左上角坐标
        vw, vh = self.width(), self.height()
        square = min(vw, vh)
        x0 = (vw - square) // 2
        y0 = (vh - square) // 2

        lx = (pos.x() - x0 - self._offset.x()) / self._scale
        ly = (pos.y() - y0 - self._offset.y()) / self._scale

        pw, ph = self._pixmap.width(), self._pixmap.height()

        # 归一化 0~1
        nx = lx / pw
        ny = ly / ph

        sz, sy, sx = self.data_manager.data.shape
        if self.plane == 'axi':
            x = int(np.clip(nx * sx, 0, sx - 1))
            y = int(np.clip(ny * sy, 0, sy - 1))
            z = self.idx
        elif self.plane == 'sag':
            y = int(np.clip(nx * sy, 0, sy - 1))
            z = int(np.clip(ny * sz, 0, sz - 1))
            x = self.idx
        elif self.plane == 'cor':
            x = int(np.clip(nx * sx, 0, sx - 1))
            z = int(np.clip(ny * sz, 0, sz - 1))
            y = self.idx
        else:
            return None

        return [z, y, x]

    def setMouseMode(self, mode):
        """设置鼠标模式"""
        self._mouse_mode = mode
        if mode == 'pan':
            self.setCursor(Qt.OpenHandCursor)
        elif mode == 'zoom':
            self.setCursor(Qt.CrossCursor)
        else:
            self.unsetCursor()

    def reset(self):
        """复位：取消缩放平移"""
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        self.update()

    def wheelEvent(self, ev: QWheelEvent):
        """滚轮事件：切换切片"""
        data = self.data_manager.data
        if data is None:
            super().wheelEvent(ev)
            return

        shape = data.shape
        max_idx = 0
        if self.plane == 'axi':
            max_idx = shape[0] - 1
        elif self.plane == 'sag':
            max_idx = shape[2] - 1
        elif self.plane == 'cor':
            max_idx = shape[1] - 1

        # 确保滑块范围与数据一致
        if hasattr(self, 'slider'):
            current_max = self.slider.maximum()
            if current_max != max_idx:
                self.slider.setRange(0, max_idx)

        current_idx = self.idx
        if ev.angleDelta().y() > 0:
            new_idx = max(current_idx - 1, 0) # 头部索引=0，滚轮向上 -> 索引减小 -> 往头部移动
        else:
            new_idx = min(current_idx + 1, max_idx)

        if new_idx != current_idx:
            # 更新滑块值，这会触发_on_slider_changed
            self.slider.blockSignals(True)  # 临时阻塞信号，避免重复触发
            self.slider.setValue(new_idx)
            self.slider.blockSignals(False)

            # 直接更新索引和切片
            self.idx = new_idx
            self._set_slice_from_data()

        ev.accept()

    def set_slice(self, np_slice=None, plane=None, idx=0):
        """设置切片并更新滑块"""
        if plane:
            self.plane = plane.lower()
        self.idx = idx

        # MIP视图特殊处理（虽然SingleView可能用不到，但保持一致性）
        if self.plane == 'mip':
            self.is_static = True
            self._show_mask = False

            if np_slice is not None and np_slice.size > 0:
                img = np.ascontiguousarray(np_slice)
                h, w = img.shape
                try:
                    qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
                    self._pixmap = QPixmap.fromImage(qimg)
                except Exception as e:
                    logging.error(f"[SingleView.set_slice] MIP图像转换失败: {e}")
                    self._pixmap = QPixmap()
            else:
                self._pixmap = QPixmap()

            self.update()

            # 更新滑块
            if hasattr(self, 'slider'):
                self.slider.blockSignals(True)
                self.slider.setValue(0)
                self.slider.blockSignals(False)
            return

        # 普通视图处理
        if np_slice is None or np_slice.size == 0:
            self._pixmap = QPixmap()
            self.show_status("等待新患者数据输入...")
            self.update()
            return

        # 有图 → 隐藏提示
        self.hide_status()

        # 转换为QPixmap（参考MPRView的实现）
        img = np.ascontiguousarray(np_slice)
        h, w = img.shape
        qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
        self._pixmap = QPixmap.fromImage(qimg)

        # 更新掩码缓存标记（参考MPRView）
        masks_2D = self.data_manager.masks_2D
        mask_3D = self.data_manager.mask_3D

        mask2D_id = id(masks_2D)
        if mask2D_id != self._last_mask2D_id or idx != self._last_2D_idx:
            self._cache_2D.clear()
            self._last_mask2D_id = mask2D_id
            self._last_2D_idx = idx

        mask3D_id = id(mask_3D)
        if mask3D_id != self._last_mask3D_id or idx != self._last_3D_idx:
            self._cached_mask3D_pixmap = None
            self._last_mask3D_id = mask3D_id
            self._last_3D_idx = idx

        # 刷新视图
        self.update()
        self.repaint()
        self.show()

        # 更新滑块
        if hasattr(self, 'slider'):
            # 设置滑块范围
            if self.data_manager and self.data_manager.data is not None:
                shape = self.data_manager.data.shape
                max_idx = 0
                if self.plane == 'axi':
                    max_idx = shape[0] - 1
                elif self.plane == 'sag':
                    max_idx = shape[2] - 1
                elif self.plane == 'cor':
                    max_idx = shape[1] - 1

                self.slider.setRange(0, max_idx)

            # 更新滑块值（不触发信号）
            self.slider.blockSignals(True)
            self.slider.setValue(self.idx)
            self.slider.blockSignals(False)

    def mousePressEvent(self, ev: QMouseEvent):
        if ev.button() != Qt.LeftButton:
            super().mousePressEvent(ev)
            return

        if self._mouse_mode == 'pan':
            self._last_pan_point = ev.pos()
            self.setCursor(Qt.ClosedHandCursor)
        elif self._mouse_mode == 'zoom':
            self._zoom_anchor_y = ev.pos().y()
            self._zoom_base_scale = self._scale
            self.setCursor(Qt.SizeVerCursor)
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent):
        if ev.buttons() & Qt.LeftButton:
            if self._mouse_mode == 'pan':
                delta = ev.pos() - self._last_pan_point
                self._offset += delta
                self._last_pan_point = ev.pos()
                self.update()
            elif self._mouse_mode == 'zoom':
                dy = self._zoom_anchor_y - ev.pos().y()
                factor = math.exp(dy * self._zoom_sensitivity)
                self._scale = max(0.05, min(self._zoom_base_scale * factor, 50.0))
                self.update()
        else:
            # 不在拖拽时，实时显示体素坐标
            pos_vox = self._mouse_to_vox(ev.pos())
            if pos_vox:
                z, y, x = pos_vox
                self.mouse_info.emit(z, y, x)

        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent):
        if ev.button() != Qt.LeftButton:
            super().mouseReleaseEvent(ev)
            return

        if self._mouse_mode == 'pan':
            self.setCursor(Qt.OpenHandCursor)
        elif self._mouse_mode == 'zoom':
            self.setCursor(Qt.CrossCursor)
        else:
            super().mouseReleaseEvent(ev)

    def clear_scene(self):
        """清空当前视图"""
        super().clear_scene()
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        # 重置滑块范围
        if hasattr(self, 'slider'):
            self.slider.setRange(0, 0)
            self.slider.setValue(0)
