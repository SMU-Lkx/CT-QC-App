# AppV4_Cloud/EventManager.py
"""
事件管理：处理鼠标、键盘事件和信号连接。
"""
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtWidgets import QShortcut
from PyQt5.QtGui import QKeySequence
import logging
import numpy as np

class EventManager(QObject):
    """管理事件和信号连接"""

    # 信号
    view_mode_changed = pyqtSignal(str)  # mpr, axi, sag, cor
    tool_mode_changed = pyqtSignal(str)  # view, hand, zoom
    crosshair_dragged = pyqtSignal(list)  # [z, y, x]
    mouse_moved = pyqtSignal(int, int, int)  # z, y, x

    # 工具栏相关
    reset_view_requested = pyqtSignal()
    mask_visibility_toggled = pyqtSignal(bool)
    crosshair_visibility_toggled = pyqtSignal(bool)

    # 数据相关
    load_data_requested = pyqtSignal(str, str, list)  # folder_path, study_uid, file_list
    start_evaluation_requested = pyqtSignal()
    window_level_changed = pyqtSignal(int, int)  # WW, WL

    # 进度条相关
    evaluation_progress = pyqtSignal(int)
    evaluation_finished = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self._shortcuts = {}

        # 当前状态
        self.current_view_mode = "mpr"
        self.current_tool_mode = "view"
        self.mask_visible = True
        self.crosshair_visible = True

        # 连接内部信号
        self._connect_internal_signals()

    def _connect_internal_signals(self):
        """连接内部信号"""
        # 工具模式变化
        self.tool_mode_changed.connect(self._on_tool_mode_changed)

        # 视图模式变化
        self.view_mode_changed.connect(self._on_view_mode_changed)

        # 掩码可见性变化
        self.mask_visibility_toggled.connect(self._on_mask_visibility_toggled)

        # 十字线可见性变化
        self.crosshair_visibility_toggled.connect(self._on_crosshair_visibility_toggled)

    def setup_shortcuts(self):
        """设置快捷键"""
        # 空格键 - 开始评估
        self._shortcuts['space'] = QShortcut(QKeySequence("Space"), self.parent)
        self._shortcuts['space'].activated.connect(
            self.start_evaluation_requested.emit
        )

        # Ctrl+R - 重置视图
        self._shortcuts['reset'] = QShortcut(QKeySequence("Ctrl+R"), self.parent)
        self._shortcuts['reset'].activated.connect(
            self.reset_view_requested.emit
        )

        # M - 切换掩码显示
        self._shortcuts['mask'] = QShortcut(QKeySequence("M"), self.parent)
        self._shortcuts['mask'].activated.connect(
            lambda: self.mask_visibility_toggled.emit(not self.mask_visible)
        )

        # C - 切换十字线显示
        self._shortcuts['crosshair'] = QShortcut(QKeySequence("C"), self.parent)
        self._shortcuts['crosshair'].activated.connect(
            lambda: self.crosshair_visibility_toggled.emit(not self.crosshair_visible)
        )

    def connect_view_signals(self, mpr_views, single_views):
        """连接视图信号到EventManager的处理方法"""
        # 连接MPR视图信号
        for view_name, view in mpr_views.items():
            if view_name != "mip":  # MIP视图不需要连接
                # 十字线拖拽，使用lambda捕获view_name
                view.crosshair_dragged.connect(
                    lambda pos, name=view_name: self._handle_crosshair_dragged(name, pos)
                )
                # 鼠标移动
                view.mouse_info.connect(self._handle_mouse_moved)

        # 连接单视图信号
        for view_name, view in single_views.items():
            # 鼠标移动
            view.mouse_info.connect(self._handle_mouse_moved)

    def _handle_crosshair_dragged(self, view_name, pos_vox):
        """处理十字线拖拽，包含视图标识"""
        # 转发给UI_main.py
        self.crosshair_dragged.emit(pos_vox)

        # 通知UI_main.py更新其他视图切片
        if hasattr(self, 'parent') and hasattr(self.parent, 'view_manager'):
            self.parent.view_manager.update_crosshair_with_slices(view_name, pos_vox)
        # logging.debug(f"[EventManager-_handle_crosshair_dragged] 十字线拖拽: {pos_vox}")

    def _handle_mouse_moved(self, z, y, x):
        """处理鼠标移动"""
        # 转发给UI_main.py
        self.mouse_moved.emit(z, y, x)
        # logging.debug(f"[EventManager-_handle_mouse_moved] 鼠标移动: Z={z}, Y={y}, X={x}")

    def connect_data_signals(self, data_manager):
        """连接数据管理器信号"""
        if not data_manager:
            return

        # 窗宽窗位变化
        self.window_level_changed.connect(data_manager.apply_window_level)

    def _on_tool_mode_changed(self, mode):
        """处理工具模式变化"""
        self.current_tool_mode = mode
        logging.info(f"[EventManager-_on_tool_mode_changed] 工具模式已切换: {mode}")

        # 更新UI状态
        if hasattr(self.parent, 'ui_tab'):
            self.parent.ui_tab.update_tool_buttons_state(mode)

    def _on_view_mode_changed(self, mode):
        """处理视图模式变化"""
        self.current_view_mode = mode
        logging.info(f"[EventManager-_on_view_mode_changed] 视图模式已切换: {mode}")

        # 更新工具按钮状态
        if hasattr(self.parent, 'ui_tab'):
            self.parent.ui_tab.update_tool_buttons_state(mode)

    def _on_mask_visibility_toggled(self, visible):
        """处理掩码可见性变化"""
        self.mask_visible = visible
        logging.info(f"[EventManager-_on_mask_visibility_toggled] 掩码显示: {'开' if visible else '关'}")

        # 通知视图更新
        if hasattr(self.parent, 'view_manager'):
            for view in self.parent.view_manager.mpr_views.values():
                view.set_mask_visible(visible)
            for view in self.parent.view_manager.single_views.values():
                view.set_mask_visible(visible)

    def _on_crosshair_visibility_toggled(self, visible):
        """处理十字线可见性变化"""
        self.crosshair_visible = visible
        logging.info(f"[EventManager-_on_crosshair_visibility_toggled] 十字线显示: {'开' if visible else '关'}")

        # 通知视图更新
        if hasattr(self.parent, 'view_manager'):
            for view in self.parent.view_manager.mpr_views.values():
                if view != self.parent.view_manager.mpr_views.get("mip"):
                    view.set_crosshair_visible(visible)

    def handle_mouse_info(self, z, y, x, data_manager):
        """处理鼠标信息显示"""
        if not data_manager or data_manager.data is None:
            return

        # 获取CT值
        try:
            hu = float(data_manager.data[z, y, x]) \
                if 0 <= x < data_manager.data.shape[2] and \
                   0 <= y < data_manager.data.shape[1] and \
                   0 <= z < data_manager.data.shape[0] else float('nan')

            # 更新状态栏
            if hasattr(self.parent, 'status_bar'):
                if np.isnan(hu):
                    self.parent.status_bar.showMessage(f"Z: {z} Y: {y} X: {x}")
                else:
                    self.parent.status_bar.showMessage(f"Z: {z} Y: {y} X: {x} Val: {hu:.1f} HU")

        except Exception as e:
            logging.error(f"[EventManager-handle_mouse_info] 处理鼠标信息失败: {e}")

    def disconnect_all(self):
        """断开所有连接"""
        # 断开快捷键
        for shortcut in self._shortcuts.values():
            shortcut.activated.disconnect()

        # 清空字典
        self._shortcuts.clear()

        # 断开内部信号
        try:
            self.tool_mode_changed.disconnect()
            self.view_mode_changed.disconnect()
            self.mask_visibility_toggled.disconnect()
            self.crosshair_visibility_toggled.disconnect()
        except:
            pass

        logging.info("[EventManager-disconnect_all] 事件管理器已断开所有连接")

    def connect_model_thread_signals(self, model_thread):
        """连接模型线程信号"""
        if model_thread is None:
            logging.warning("[EventManager-connect_model_thread_signals] 模型线程为空")
            return

        try:
            # 连接进度更新信号
            if hasattr(model_thread, 'update_progress'):
                # 先断开之前的连接（避免重复连接）
                try:
                    model_thread.update_progress.disconnect(self.evaluation_progress)
                except (TypeError, RuntimeError):
                    pass
                model_thread.update_progress.connect(self.evaluation_progress.emit)
                logging.debug("[EventManager-connect_model_thread_signals] 已连接模型线程进度信号")

            # 连接评估完成信号
            if hasattr(model_thread, 'pred_finished'):
                # 先断开之前的连接
                try:
                    model_thread.pred_finished.disconnect(self.evaluation_finished)
                except (TypeError, RuntimeError):
                    pass
                model_thread.pred_finished.connect(self.evaluation_finished.emit)
                logging.debug("[EventManager-connect_model_thread_signals] 已连接模型线程完成信号")

        except Exception as e:
            logging.error(f"[EventManager-connect_model_thread_signals] 连接模型线程信号失败: {e}")

    def disconnect_model_thread_signals(self, model_thread):
        """断开模型线程信号连接"""
        if model_thread is None:
            return

        try:
            # 断开进度更新信号
            if hasattr(model_thread, 'update_progress'):
                try:
                    model_thread.update_progress.disconnect(self.evaluation_progress)
                except (TypeError, RuntimeError):
                    pass

            # 断开评估完成信号
            if hasattr(model_thread, 'pred_finished'):
                try:
                    model_thread.pred_finished.disconnect(self.evaluation_finished)
                except (TypeError, RuntimeError):
                    pass

            logging.debug("[EventManager-disconnect_model_thread_signals] 已断开模型线程信号")
        except Exception as e:
            logging.error(f"[EventManager-disconnect_model_thread_signals] 断开模型线程信号失败: {e}")