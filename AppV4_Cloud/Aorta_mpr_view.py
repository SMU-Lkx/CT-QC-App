# coding=utf-8
# AppV4_Cloud/Aorta_mpr_view.py
"""
多平面视图：三视图联动。
"""
import cv2
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal, QPointF, QPoint
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QWheelEvent, QTransform, QMouseEvent, QFont, QColor
from PyQt5.QtWidgets import QWidget, QSizePolicy, QSlider, QLabel
import math
from StyleManager import slice_slider_style_V

# 为 OpenCV 4.x/5.x 补回旧常量
if not hasattr(cv2, 'CV_8U'):
    cv2.CV_8U = 0


class MPRView(QWidget):
    """
    轻量多平面重建视图：显示切片 + 鼠标联动
    """
    mouse_moved = pyqtSignal(QPointF)  # 传出鼠标在图像里的归一化坐标 (0~1)
    mouse_info = pyqtSignal(int, int, int)  # x, y, z三维图像坐标所对应的CT值
    crosshair_dragged = pyqtSignal(list)  # [x_phys, y_phys, z_phys]十字线坐标
    slice_index_changed = pyqtSignal(str, int)  # 切片索引变化的信息

    def __init__(self, plane='', parent=None, metadata=None):
        super().__init__(parent)
        self.plane = plane.lower()  # 视图类型：'axi','sag','cor','3d'
        self._pixmap = QPixmap()
        self._scaled_pixmap = None   # 缩放后的图像，用于坐标转换
        self.setMinimumSize(120, 120)
        self.setMouseTracking(True)
        self.setStyleSheet("background-color:black;")
        self.setAttribute(Qt.WA_StyledBackground, True)

        self.metadata = metadata  # 存储患者信息

        # 画图属性
        self.data = None
        self.idx = 0  # 当前平面的索引
        self.mask_3D = None  # 病灶掩码
        self.mask_slice = None

        # 掩码缓存（仅3D）
        self._cached_mask3D_pixmap = None
        self._last_mask3D_id = None
        self._last_3D_idx = None

        # 视图功能
        self._dragging = False
        self.crosshair_pos = None  # 十字准线位置 (x_phys, y_phys, z_phys)
        self._show_mask = True  # 是否绘制掩码

        # 偏移量属性（内部使用）
        self._offset_x = 0
        self._offset_y = 0
        self._dst_w = 0
        self._dst_h = 0

        self.crosshair_visible = True  # 十字线是否显示

        # 默认窗宽窗位信息
        self.window_width = 400
        self.window_level = 100

        # 字体设置（坐标信息用）
        self.coord_font = QFont("Arial", 12)
        self.coord_font.setBold(True)

    # ---------------- 对外接口 ----------------
    def set_slice(self, np_slice=None, plane=None, data=None, idx=0, masks_2D=None, mask_3D=None):
        """
        传入 2D numpy 切片绘制默认视图，转成 QPixmap 显示。
        根据平面plane绘制对应的十字线。
        记录三维数据data、索引idx、掩码mask用于绘图paintEvent。
        注：masks_2D 参数保留以兼容外部调用，但内部不再使用。
        """
        self.plane = plane.lower()
        self.data = data
        self.idx = idx
        self.mask_3D = mask_3D

        if np_slice is None or np_slice.size == 0:
            self._pixmap = QPixmap()
            self.update()
            return

        img = np.ascontiguousarray(np_slice)  # 连续内存
        h, w = img.shape
        qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
        self._pixmap = QPixmap.fromImage(qimg)

        # 掩码缓存失效标记（仅3D）
        mask3D_id = id(self.mask_3D)
        if mask3D_id != self._last_mask3D_id or idx != self._last_3D_idx:
            self._cached_mask3D_pixmap = None
            self._last_mask3D_id = mask3D_id
            self._last_3D_idx = idx

        # 刷新视图
        self.update()

    def set_window_info(self, ww, wl):
        """设置窗宽窗位信息"""
        self.window_width = ww
        self.window_level = wl
        self.update()

    def set_mask_visible(self, visible: bool):
        """外部调用：设置掩码显示/隐藏"""
        if self._show_mask != visible:
            self._show_mask = visible
            self.update()

    def set_crosshair_visible(self, visible: bool):
        """外部调用：设置十字线显示/隐藏"""
        if self.crosshair_visible != visible:
            self.crosshair_visible = visible
            self.update()

    # ---------------- 内部 ----------------
    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._pixmap.isNull():
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "等待患者数据加载")
            return

        widget_w = self.width()
        widget_h = self.height()

        # 计算正方形区域（以较短边为基准）
        square_size = min(widget_w, widget_h)
        x0 = (widget_w - square_size) // 2
        y0 = (widget_h - square_size) // 2

        # 计算目标绘图区域（保持原始比例，但限制最小为widget尺寸的0.75）
        src_h, src_w = self._pixmap.height(), self._pixmap.width()
        src_ratio = src_h / src_w
        dst_ratio = max(src_ratio, 0.75)

        max_side = min(self.width(), self.height())
        if dst_ratio <= 1.0:
            self._dst_w = max_side
            self._dst_h = self._dst_w * dst_ratio
        else:
            self._dst_h = max_side
            self._dst_w = self._dst_h / dst_ratio

        # 图像绘制起点（居中）
        self._offset_x = x0
        self._offset_y = y0 + (widget_h - self._dst_h) // 2

        painter.save()
        painter.drawPixmap(self._offset_x, self._offset_y, self._dst_w, self._dst_h, self._pixmap)
        painter.restore()

        # 保存缩放后的图像供坐标转换
        self._scaled_pixmap = self._pixmap.scaled(self._dst_w, self._dst_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

        # 绘制十字线
        if self.crosshair_pos is not None and self.crosshair_visible:
            vz, vy, vx = self.crosshair_pos
            if self.plane == 'axi':
                _, py = self._vox_to_pix_global(vz, vy, vx)
                if py is not None:
                    painter.setPen(QPen(Qt.magenta, 1))
                    painter.drawLine(0, py, self.width(), py)
                px, _ = self._vox_to_pix_global(vz, vy, vx)
                if px is not None:
                    painter.setPen(QPen(Qt.blue, 1))
                    painter.drawLine(px, 0, px, self.height())
            elif self.plane == 'sag':
                _, py = self._vox_to_pix_global(vz, vy, vx)
                if py is not None:
                    painter.setPen(QPen(Qt.yellow, 1))
                    painter.drawLine(0, py, self.width(), py)
                px, _ = self._vox_to_pix_global(vz, vy, vx)
                if px is not None:
                    painter.setPen(QPen(Qt.magenta, 1))
                    painter.drawLine(px, 0, px, self.height())
            elif self.plane == 'cor':
                _, py = self._vox_to_pix_global(vz, vy, vx)
                if py is not None:
                    painter.setPen(QPen(Qt.yellow, 1))
                    painter.drawLine(0, py, self.width(), py)
                px, _ = self._vox_to_pix_global(vz, vy, vx)
                if px is not None:
                    painter.setPen(QPen(Qt.blue, 1))
                    painter.drawLine(px, 0, px, self.height())

        # -------- 绘制主动脉掩码 --------
        if self.mask_3D is not None and self._show_mask:
            if self.plane == 'axi':
                self.mask_slice = self.mask_3D[self.idx, :, :]
            elif self.plane == 'sag':
                self.mask_slice = self.mask_3D[:, :, self.idx]
            elif self.plane == 'cor':
                self.mask_slice = self.mask_3D[:, self.idx, :]
            else:
                self.mask_slice = None

            if self.mask_slice is not None:
                self.draw_aorta_mask(painter)

        # -------- 绘制坐标信息（左下角） --------
        if self.data is not None and self.crosshair_pos is not None and self.plane != 'blank':
            vz, vy, vx = self.crosshair_pos
            painter.save()
            painter.setBrush(QColor(0, 0, 0, 180))
            painter.setPen(Qt.NoPen)

            coord_text = f"X:{vx:3d} Y:{vy:3d} Z:{vz:3d}"
            painter.setFont(self.coord_font)
            text_rect = painter.fontMetrics().boundingRect(coord_text)
            text_width = text_rect.width() + 20
            text_height = text_rect.height() + 10

            rect_x = 10
            rect_y = widget_h - text_height - 10
            painter.drawRect(rect_x, rect_y, text_width, text_height)

            painter.setPen(QColor(0, 150, 255))
            painter.drawText(rect_x + 10, rect_y + text_rect.height() + 5, coord_text)
            painter.restore()

        # -------- 绘制窗宽窗位信息（右上角） --------
        if self.data is not None and self.plane != 'blank':
            painter.save()
            painter.setBrush(QColor(0, 0, 0, 180))
            painter.setPen(Qt.NoPen)

            ww_wc_text = f"WW:{self.window_width:4d} WC:{self.window_level:4d}"
            painter.setFont(self.coord_font)
            text_rect = painter.fontMetrics().boundingRect(ww_wc_text)
            text_width = text_rect.width() + 20
            text_height = text_rect.height() + 10

            rect_x = widget_w - text_width - 10
            if rect_x < 0:
                rect_x = 10
            rect_y = 10
            painter.drawRect(rect_x, rect_y, text_width, text_height)

            painter.setPen(QColor(255, 255, 0))
            painter.drawText(rect_x + 10, rect_y + text_rect.height() + 5, ww_wc_text)
            painter.restore()

    def draw_aorta_mask(self, painter):
        """绘制主动脉掩码（带缓存）- 区分真腔和假腔"""
        if self._cached_mask3D_pixmap is None:
            h, w = self.mask_slice.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)

            mask_slice = self.mask_slice.copy()
            if self.plane == 'axi':
                mask_slice = np.fliplr(mask_slice)
                mask_slice = np.flipud(mask_slice)
            elif self.plane in ('sag', 'cor'):
                mask_slice = np.fliplr(mask_slice)
                mask_slice = np.flipud(mask_slice)

            true_lumen_mask = mask_slice == 1
            false_lumen_mask = mask_slice == 2

            rgba[true_lumen_mask] = [255, 0, 0, 128]
            rgba[false_lumen_mask] = [0, 255, 0, 128]

            qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888)
            self._cached_mask3D_pixmap = QPixmap.fromImage(qimg).scaled(
                self._scaled_pixmap.width(),
                self._scaled_pixmap.height(),
                Qt.IgnoreAspectRatio,
                Qt.SmoothTransformation
            )

        painter.drawPixmap(self._offset_x, self._offset_y, self._cached_mask3D_pixmap)

    def _vox_to_pix_global(self, vz, vy, vx):
        """将体素坐标转换为全局像素坐标（包含偏移量）"""
        px, py = self._vox_to_pix_local(vz, vy, vx)
        if px is None or py is None:
            return None, None
        return self._offset_x + px, self._offset_y + py

    def _vox_to_pix_local(self, vz, vy, vx):
        """将体素索引转换为图像内部坐标（不包含全局偏移）"""
        if self._pixmap.isNull():
            return None, None

        if self.plane == 'axi':
            # 轴位切片显示经过 fliplr + flipud，屏幕 X/Y 方向均与体素索引相反
            norm_x = 1.0 - (vx + 0.5) / self.data.shape[2]
            norm_y = 1.0 - (vy + 0.5) / self.data.shape[1]
        elif self.plane == 'sag':
            # 矢状面切片显示经过 fliplr + flipud，屏幕 X(Y轴) 与体素 Y 相反，屏幕 Y(Z轴) 与体素 Z 相反
            norm_x = 1.0 - (vy + 0.5) / self.data.shape[1]
            norm_y = 1.0 - (vz + 0.5) / self.data.shape[0]
        elif self.plane == 'cor':
            # 冠状面切片显示经过 fliplr + flipud，屏幕 X(X轴) 与体素 X 相反，屏幕 Y(Z轴) 与体素 Z 相反
            norm_x = 1.0 - (vx + 0.5) / self.data.shape[2]
            norm_y = 1.0 - (vz + 0.5) / self.data.shape[0]
        else:
            return None, None

        px = norm_x * self._dst_w
        py = norm_y * self._dst_h
        return px, py

    # -------- 鼠标操作事件 --------
    def wheelEvent(self, event):
        if self.data is None:
            return

        delta = event.angleDelta().y()
        max_idx = 0
        current_idx = self.idx

        if self.plane == 'axi':
            max_idx = self.data.shape[0] - 1
        elif self.plane == 'sag':
            max_idx = self.data.shape[2] - 1
        elif self.plane == 'cor':
            max_idx = self.data.shape[1] - 1
        else:
            return

        if delta > 0:
            new_idx = min(current_idx + 1, max_idx)
        else:
            new_idx = max(current_idx - 1, 0)

        if new_idx != current_idx:
            self.idx = new_idx
            self.slice_index_changed.emit(self.plane, new_idx)
            self.update()

        event.accept()

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return super().mousePressEvent(ev)

        self._dragging = True
        self._update_crosshair(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = False

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            self._update_crosshair(ev)

    def _mouse_to_vox(self, ev):
        if self._pixmap.isNull() or self._scaled_pixmap is None:
            return None

        gx = ev.x() - self._offset_x
        gy = ev.y() - self._offset_y

        norm_x = max(0, min(1, gx / self._scaled_pixmap.width()))
        norm_y = max(0, min(1, gy / self._scaled_pixmap.height()))

        size = np.array(self.data.shape)

        if self.plane == 'axi':
            x = size[2] - 1 - int(np.clip(norm_x * size[2], 0, size[2] - 1))
            y = size[1] - 1 - int(np.clip(norm_y * size[1], 0, size[1] - 1))
            z = self.idx
        elif self.plane == 'sag':
            x = self.idx
            y = size[1] - 1 - int(np.clip(norm_x * size[1], 0, size[1] - 1))
            z = size[0] - 1 - int(np.clip(norm_y * size[0], 0, size[0] - 1))
        elif self.plane == 'cor':
            x = size[2] - 1 - int(np.clip(norm_x * size[2], 0, size[2] - 1))
            y = self.idx
            z = size[0] - 1 - int(np.clip(norm_y * size[0], 0, size[0] - 1))
        else:
            return None

        return [z, y, x]

    def _update_crosshair(self, ev):
        pos_vox = self._mouse_to_vox(ev)
        if pos_vox is not None:
            self.set_crosshair(pos_vox)
            self.crosshair_dragged.emit(pos_vox)

    def set_crosshair(self, pos_vox):
        self.crosshair_pos = pos_vox
        self.update()

    def reset(self):
        if self.data is None or self._scaled_pixmap is None:
            return

        norm_x = 0.5
        norm_y = 0.5
        size = np.array(self.data.shape)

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

    def clear(self):
        self.set_slice()


class SingleView(QWidget):
    """单视图：实现缩放/平移"""
    mouse_info = pyqtSignal(int, int, int)
    slice_index_changed = pyqtSignal(str, int)

    def __init__(self, plane='axi', parent=None, metadata=None):
        super().__init__(parent)
        self.plane = plane.lower()

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color:black;")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.metadata = metadata

        # 数据
        self.data = None
        self.idx = 0
        self.mask_3D = None
        self._show_mask = True

        # 显示
        self._pixmap = QPixmap()
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        self._mouse_mode = None

        # 默认窗宽窗位
        self.window_width = 400
        self.window_level = 100

        # 十字线位置
        self.crosshair_pos = None

        # 字体
        self.coord_font = QFont("Arial", 12)
        self.coord_font.setBold(True)

        # 图像拉伸比例
        self._stretch_ratio = 1.0

        # 鼠标交互状态
        self._last_pan_point = None
        self._zoom_anchor_y = 0
        self._zoom_base_scale = 1.0
        self._zoom_sensitivity = 0.005

        # 原始图像（用于缩放平移）
        self.original_pixmap = None

        # 右侧切片滑块（与主系统单视图一致）
        self.slider = QSlider(Qt.Vertical)
        self.slider.setStyleSheet(slice_slider_style_V())
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.slider.setInvertedAppearance(True)
        self.slider.valueChanged.connect(self._on_slider_changed)

        self.setFocusPolicy(Qt.StrongFocus)

    def _slider_max_index(self):
        if self.data is None:
            return 0
        if self.plane == 'axi':
            return max(0, self.data.shape[0] - 1)
        if self.plane == 'sag':
            return max(0, self.data.shape[2] - 1)
        if self.plane == 'cor':
            return max(0, self.data.shape[1] - 1)
        return 0

    def _sync_slider(self):
        """同步滑块范围与当前切片索引（不触发信号）"""
        max_idx = self._slider_max_index()
        self.slider.blockSignals(True)
        self.slider.setRange(0, max_idx)
        self.slider.setValue(max(0, min(int(self.idx), max_idx)))
        self.slider.blockSignals(False)

    def _update_crosshair_for_slice(self, new_idx):
        if self.crosshair_pos is None:
            return
        if self.plane == 'axi':
            self.crosshair_pos = [new_idx, self.crosshair_pos[1], self.crosshair_pos[2]]
        elif self.plane == 'cor':
            self.crosshair_pos = [self.crosshair_pos[0], new_idx, self.crosshair_pos[2]]
        elif self.plane == 'sag':
            self.crosshair_pos = [self.crosshair_pos[0], self.crosshair_pos[1], new_idx]

    def _on_slider_changed(self, value):
        """拖动右侧滑块切换切片，保留当前缩放/平移状态"""
        if self.data is None:
            return
        if value == self.idx:
            return
        max_idx = self._slider_max_index()
        if value < 0 or value > max_idx:
            return
        self.idx = value
        self._update_crosshair_for_slice(value)
        self.slice_index_changed.emit(self.plane, value)
        self.update()

    def set_window_info(self, ww, wl):
        self.window_width = ww
        self.window_level = wl
        self.update()

    def set_crosshair(self, pos_vox):
        self.crosshair_pos = pos_vox
        self.update()

    # -------- 外部接口 --------
    def set_slice(self, np_slice, plane, data, idx, masks_2D=None, mask_3D=None):
        self.plane = plane.lower()
        self.data = data
        self.idx = idx
        self.mask_3D = mask_3D
        self._stretch_ratio = 1.0

        if np_slice is None or np_slice.size == 0:
            self._pixmap = QPixmap()
            self._sync_slider()
            self.update()
            return

        img = np.ascontiguousarray(np_slice)
        h0, w0 = img.shape
        ratio = h0 / w0

        if ratio < 0.75:
            self._stretch_ratio = 0.75 / ratio
        else:
            self._stretch_ratio = 1.0

        qimg = QImage(img.tobytes(), w0, h0, w0, QImage.Format_Grayscale8)
        self._pixmap = QPixmap.fromImage(qimg)
        self.original_pixmap = QPixmap.fromImage(qimg)

        self._sync_slider()
        self.update()

    def setMouseMode(self, mode):
        self._mouse_mode = mode
        if mode == 'pan':
            self.setCursor(Qt.OpenHandCursor)
        elif mode == 'zoom':
            self.setCursor(Qt.CrossCursor)
        else:
            self.unsetCursor()

    def reset(self):
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        self.update()

    def set_mask_visible(self, visible: bool):
        if self._show_mask != visible:
            self._show_mask = visible
            self.update()

    def _mouse_to_vox(self, pos):
        if self._pixmap.isNull():
            return None

        vw, vh = self.width(), self.height()
        square = min(vw, vh)
        x0 = (vw - square) // 2
        y0 = (vh - square) // 2

        lx = (pos.x() - x0 - self._offset.x()) / self._scale
        ly = (pos.y() - y0 - self._offset.y()) / self._scale

        pw, ph = self._pixmap.width(), self._pixmap.height()

        nx = lx / pw
        ny = ly / ph

        sz, sy, sx = self.data.shape
        if self.plane == 'axi':
            x = sx - 1 - int(np.clip(nx * sx, 0, sx - 1))
            y = sy - 1 - int(np.clip(ny * sy, 0, sy - 1))
            z = self.idx
        elif self.plane == 'sag':
            y = sy - 1 - int(np.clip(nx * sy, 0, sy - 1))
            z = sz - 1 - int(np.clip(ny * sz, 0, sz - 1))
            x = self.idx
        elif self.plane == 'cor':
            x = sx - 1 - int(np.clip(nx * sx, 0, sx - 1))
            z = sz - 1 - int(np.clip(ny * sz, 0, sz - 1))
            y = self.idx
        else:
            return None
        return [z, y, x]

    # -------- 绘图 --------
    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._pixmap.isNull():
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "等待患者数据加载")
            return

        vw, vh = self.width(), self.height()

        if self.original_pixmap:
            pm_w = self.original_pixmap.width()
            pm_h = self.original_pixmap.height()
        else:
            pm_w = self._pixmap.width()
            pm_h = self._pixmap.height()

        scale_w = vw / pm_w
        scale_h = vh / pm_h
        scale = min(scale_w, scale_h)
        final_scale = scale * self._scale

        cx = vw // 2
        cy = vh // 2

        transform = QTransform()
        transform.translate(cx + self._offset.x(), cy + self._offset.y())
        transform.scale(final_scale, final_scale)

        if self._stretch_ratio != 1.0:
            transform.scale(1.0, self._stretch_ratio)

        transform.translate(-pm_w / 2.0, -pm_h / 2.0)

        painter.setTransform(transform)
        if self.original_pixmap:
            painter.drawPixmap(0, 0, self.original_pixmap)
        else:
            painter.drawPixmap(0, 0, self._pixmap)

        # 绘制掩码
        if self._show_mask and self.mask_3D is not None:
            self.draw_aorta_mask(painter)

        painter.resetTransform()

        # 坐标信息
        if self.data is not None and self.crosshair_pos is not None:
            vz, vy, vx = self.crosshair_pos
            painter.save()
            painter.setBrush(QColor(0, 0, 0, 180))
            painter.setPen(Qt.NoPen)

            coord_text = f"X:{vx:3d} Y:{vy:3d} Z:{vz:3d}"
            painter.setFont(self.coord_font)
            text_rect = painter.fontMetrics().boundingRect(coord_text)
            text_width = text_rect.width() + 20
            text_height = text_rect.height() + 10

            rect_x = 5
            rect_y = vh - text_height - 5
            painter.drawRect(rect_x, rect_y, text_width, text_height)

            painter.setPen(QColor(0, 150, 255))
            painter.drawText(rect_x + 10, rect_y + text_rect.height() + 5, coord_text)
            painter.restore()

        # 窗宽窗位
        if self.data is not None:
            painter.save()
            painter.setBrush(QColor(0, 0, 0, 180))
            painter.setPen(Qt.NoPen)

            ww_wc_text = f"WW:{self.window_width:4d} WC:{self.window_level:4d}"
            painter.setFont(self.coord_font)
            text_rect = painter.fontMetrics().boundingRect(ww_wc_text)
            text_width = text_rect.width() + 20
            text_height = text_rect.height() + 10

            rect_x = vw - text_width - 10
            if rect_x < 0:
                rect_x = 10
            rect_y = 10
            painter.drawRect(rect_x, rect_y, text_width, text_height)

            painter.setPen(QColor(255, 255, 0))
            painter.drawText(rect_x + 10, rect_y + text_rect.height() + 5, ww_wc_text)
            painter.restore()

    def draw_aorta_mask(self, painter):
        if self.mask_3D is None:
            return

        try:
            if self.plane == 'axi' and self.idx < self.mask_3D.shape[0]:
                mask_slice = self.mask_3D[self.idx, :, :]
                mask_slice = np.fliplr(mask_slice)
                mask_slice = np.flipud(mask_slice)
            elif self.plane == 'cor' and self.idx < self.mask_3D.shape[1]:
                mask_slice = self.mask_3D[:, self.idx, :]
                mask_slice = np.fliplr(mask_slice)
                mask_slice = np.flipud(mask_slice)
            elif self.plane == 'sag' and self.idx < self.mask_3D.shape[2]:
                mask_slice = self.mask_3D[:, :, self.idx]
                mask_slice = np.fliplr(mask_slice)
                mask_slice = np.flipud(mask_slice)
            else:
                return

            true_lumen_mask = mask_slice == 1
            false_lumen_mask = mask_slice == 2

            if not np.any(true_lumen_mask) and not np.any(false_lumen_mask):
                return

            h, w = mask_slice.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[true_lumen_mask] = [255, 0, 0, 100]
            rgba[false_lumen_mask] = [0, 255, 0, 100]

            qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888)
            mask_pixmap = QPixmap.fromImage(qimg)

            painter.save()

            vw, vh = self.width(), self.height()
            if self.original_pixmap:
                pm_w = self.original_pixmap.width()
                pm_h = self.original_pixmap.height()
            else:
                pm_w = self._pixmap.width()
                pm_h = self._pixmap.height()

            scale_w = vw / pm_w
            scale_h = vh / pm_h
            scale = min(scale_w, scale_h)
            final_scale = scale * self._scale

            cx = vw // 2
            cy = vh // 2

            transform = QTransform()
            transform.translate(cx + self._offset.x(), cy + self._offset.y())
            transform.scale(final_scale, final_scale)

            if self._stretch_ratio != 1.0:
                transform.scale(1.0, self._stretch_ratio)

            transform.translate(-pm_w / 2.0, -pm_h / 2.0)

            painter.setTransform(transform)
            painter.drawPixmap(0, 0, mask_pixmap)
            painter.restore()

        except Exception as e:
            print(f"SingleView绘制掩码失败: {e}")

    # ---------- 交互 ----------
    def wheelEvent(self, ev):
        if self.data is None:
            super().wheelEvent(ev)
            return

        max_idx = 0
        current_idx = self.idx

        if self.plane == 'axi':
            max_idx = self.data.shape[0] - 1
        elif self.plane == 'sag':
            max_idx = self.data.shape[2] - 1
        elif self.plane == 'cor':
            max_idx = self.data.shape[1] - 1
        else:
            super().wheelEvent(ev)
            return

        new_idx = current_idx
        if ev.angleDelta().y() > 0:
            new_idx = min(current_idx + 1, max_idx)
        else:
            new_idx = max(current_idx - 1, 0)

        if new_idx != current_idx:
            self.idx = new_idx
            self.slider.blockSignals(True)
            self.slider.setValue(new_idx)
            self.slider.blockSignals(False)
            self.slice_index_changed.emit(self.plane, new_idx)

            if self.crosshair_pos is not None:
                self._update_crosshair_for_slice(new_idx)

            self.update()

        ev.accept()

    def mousePressEvent(self, ev):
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

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            if self._mouse_mode == 'pan' and self._last_pan_point is not None:
                delta = ev.pos() - self._last_pan_point
                self._offset += delta
                self._last_pan_point = ev.pos()
                self.update()
                return
            elif self._mouse_mode == 'zoom':
                dy = self._zoom_anchor_y - ev.pos().y()
                factor = math.exp(dy * self._zoom_sensitivity)
                self._scale = max(0.05, min(self._zoom_base_scale * factor, 50.0))
                self.update()
                return

        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            super().mouseReleaseEvent(ev)
            return

        if self._mouse_mode == 'pan':
            self.setCursor(Qt.OpenHandCursor)
            self._last_pan_point = None
        elif self._mouse_mode == 'zoom':
            self.setCursor(Qt.CrossCursor)
        else:
            super().mouseReleaseEvent(ev)
