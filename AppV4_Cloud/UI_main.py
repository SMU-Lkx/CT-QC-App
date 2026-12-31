# AppV4_Cloud/UI_main.py
"""
主窗口类
"""
import logging, os
from pathlib import Path
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtGui import QTextCursor
from threading import Thread
from PyQt5.QtWidgets import *
import numpy as np
import traceback
from LogHandler import global_handler
from InfoWidget import InfoWidget, format_date, format_time
from StyleManager import *
from UI_view import ViewManager
from EventManager import EventManager
from DialogManager import DialogManager
from UI_components import create_mpr_page, create_single_pages
from UI_TAB import UI_TAB
from UI_aorta import Ui_AortaMainWidget
from DcmProcessor import load_dcm_data, determine_body_part
from Transforms import Seg2Zero, MIP


class DICOMViewer(QMainWindow):
    """主窗口类"""

    # 信号
    resume_scan_signal = pyqtSignal()
    manual_load_done = pyqtSignal(dict, dict, str)
    manual_load_error = pyqtSignal(str)
    # force_evaluation_signal = pyqtSignal(Path, str, list)

    def __init__(self, thread, data_manager, series_watcher, app_manager, issue_key):
        super().__init__()

        # 基础设置
        self.setWindowTitle("CT图像质控-教学使用")
        self.app_manager = app_manager
        self._allow_close = False

        # 使用共享的DataManager
        self.data_manager = data_manager

        # 屏幕分辨率自适应高度 - 正确获取屏幕信息
        screen = QDesktopWidget().screenGeometry()
        self.screen = screen

        # 获取主屏幕
        primary_screen = QApplication.primaryScreen()
        if primary_screen:
            self.dpi = primary_screen.logicalDotsPerInch()  # 当前屏幕 DPI
            self.dpr = primary_screen.devicePixelRatio()  # 倍率（Retina 为 2 等）
        else:
            # 如果没有获取到屏幕，使用默认值
            self.dpi = 96
            self.dpr = 1.0
        self.base = 96  # 传统 100% 缩放基准

        # 初始化管理器
        self.event_manager = EventManager(self)
        self.dialog_manager = app_manager.dialog_manager    # 使用 AppManager 的 DialogManager
        self.view_manager = None

        # 初始化UI
        self._init_ui()

        # 连接信号
        self._connect_signals()

        # 直接从DataManager初始化视图
        self._init_views_from_data_manager(issue_key)

        # 设置后台扫描
        self.series_watcher = series_watcher

    def _init_ui(self):
        """初始化UI界面"""
        # 设置窗口大小
        self.setGeometry(0, 0, int(self.screen.width() * 0.9), int(self.screen.height() * 0.9))

        # 主部件和布局
        main_widget = QWidget()
        main_widget.setStyleSheet(main_widget_style())
        self.setCentralWidget(main_widget)

        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(2, 2, 2, 2)
        main_layout.setSpacing(0)

        # Ribbon菜单栏
        self._init_ribbon_menu(main_layout)

        # 主要内容区域
        self._init_main_content(main_layout)

        # 状态栏和日志
        self._init_status_bar()
        self._init_log_dock(main_layout)

    def _init_ribbon_menu(self, layout):
        """初始化Ribbon菜单栏"""
        self.ribbon_tabs = QTabWidget()
        self.ribbon_tabs.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.ribbon_tabs.setStyleSheet(Ribbon_menu_style())
        self.ribbon_tabs.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        self.ui_tab = UI_TAB(self.ribbon_tabs, self)

        # [新增] 总院模式：添加多院统计标签页
        self._init_multi_branch_tab()

        layout.addWidget(self.ribbon_tabs)

    def _init_multi_branch_tab(self):
        """初始化多院统计标签页（仅总院）"""
        if not hasattr(self, 'app_manager') or not self.app_manager:
            return

        identity = getattr(self.app_manager, 'identity', 'branch')
        if identity != 'headquarters':
            return

        multi_branch_widget = getattr(self.app_manager, 'multi_branch_widget', None)
        if not multi_branch_widget:
            logging.warning("[DICOMViewer] 总院模式但 multi_branch_widget 未初始化")
            return

        # [关键修改] 不直接添加到 ribbon_tabs，而是保存引用
        # 主内容区域由 QStackedWidget 统一管理
        self.multi_branch_widget = multi_branch_widget

        # 在 Ribbon 上只添加一个占位标签，用于触发页面切换
        self.ribbon_tabs.addTab(QWidget(), "多院统计")

    def _init_main_content(self, main_layout):
        """初始化主要内容区域 - 使用 QStackedWidget 管理页面切换"""
        self.content_stack = QStackedWidget()

        # ===== 页面1：图像视图（原有主界面） =====
        self.view_page = QWidget()
        view_layout = QHBoxLayout(self.view_page)
        view_layout.setContentsMargins(2, 2, 2, 2)
        view_layout.setSpacing(0)

        self._init_view_area(view_layout)
        self._init_info_panel(view_layout)

        self.content_stack.addWidget(self.view_page)

        # ===== 页面2：主动脉诊断 =====
        self.aorta_page = QWidget()
        self.aorta_ui = Ui_AortaMainWidget()
        self.aorta_ui.setupUi(self.aorta_page, main_window=self)
        self.content_stack.addWidget(self.aorta_page)

        # ===== 页面3：多院统计（总院模式） =====
        if hasattr(self, 'multi_branch_widget') and self.multi_branch_widget:
            self.content_stack.addWidget(self.multi_branch_widget)
            logging.info("[DICOMViewer] 多院统计页面已添加到内容堆栈")

        main_layout.addWidget(self.content_stack, 1)

        # 连接 Ribbon 标签切换信号
        self.ribbon_tabs.currentChanged.connect(self._on_ribbon_tab_changed)

    def _on_ribbon_tab_changed(self, index):
        """Ribbon 标签切换时，同步切换主内容区域"""
        tab_text = self.ribbon_tabs.tabText(index)

        if tab_text == "多院统计":
            multi_branch_widget = getattr(self, 'multi_branch_widget', None)
            if multi_branch_widget is not None:
                self.content_stack.setCurrentWidget(multi_branch_widget)
                logging.debug("[DICOMViewer] 切换到多院统计页面")
        elif tab_text == "启动夹层诊断":
            self.switch_to_aorta_page()
        else:
            self.content_stack.setCurrentWidget(self.view_page)
            logging.debug(f"[DICOMViewer] 切换到 {tab_text} 页面")

    def set_ribbon_tabs_enabled(self, enabled, except_tab_text=None):
        """设置Ribbon标签页启用状态"""
        for i in range(self.ribbon_tabs.count()):
            tab_text = self.ribbon_tabs.tabText(i)
            if except_tab_text and tab_text == except_tab_text:
                continue
            self.ribbon_tabs.setTabEnabled(i, enabled)

    def switch_to_aorta_page(self):
        """切换到诊断页面并禁用其他标签页"""
        self.set_ribbon_tabs_enabled(False, except_tab_text="启动夹层诊断")
        if getattr(self, 'aorta_page', None) is not None:
            self.content_stack.setCurrentWidget(self.aorta_page)
        self.status_bar.showMessage("已切换到主动脉夹层诊断模式")

    def _cleanup_aorta_vtk(self):
        """清理主动脉页面VTK资源"""
        aorta_ui = getattr(self, 'aorta_ui', None)
        if aorta_ui is not None:
            try:
                aorta_ui.cleanup_vtk()
            except Exception as e:
                logging.warning("[DICOMViewer] 清理主动脉VTK失败: %s", e)

    def is_aorta_manual_busy(self) -> bool:
        """手动脉冲分割/分类线程是否正在运行"""
        aorta_ui = getattr(self, 'aorta_ui', None)
        return bool(
            aorta_ui is not None
            and (getattr(aorta_ui, '_seg_busy', False)
                 or getattr(aorta_ui, '_cls_busy', False))
        )

    def on_aorta_exit(self):
        """退出诊断模式，返回主界面并恢复Ribbon菜单"""
        if self.is_aorta_manual_busy():
            QMessageBox.information(
                self,
                "正在处理中",
                "主动脉分割/分类正在进行，请等待完成后再退出诊断系统。"
            )
            return

        if getattr(self, 'aorta_page', None) is not None:
            self.content_stack.removeWidget(self.aorta_page)
            self._cleanup_aorta_vtk()
            self.aorta_page.deleteLater()
            self.aorta_page = None
            self.aorta_ui = None

        self.aorta_page = QWidget()
        self.aorta_ui = Ui_AortaMainWidget()
        self.aorta_ui.setupUi(self.aorta_page, main_window=self)
        self.content_stack.addWidget(self.aorta_page)

        self.set_ribbon_tabs_enabled(True)
        self.ribbon_tabs.setCurrentIndex(0)
        self.content_stack.setCurrentWidget(self.view_page)
        self.status_bar.showMessage("已退出诊断模式")

    def _init_view_area(self, horizontal_layout):
        """初始化视图区域"""
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # 视图堆栈
        self.view_stack = QStackedLayout()
        self._page_indices = {"mpr": 0, "axi": 1, "sag": 2, "cor": 3}

        # 视图容器
        view_container = QWidget()
        view_container.setLayout(self.view_stack)
        left_layout.addWidget(view_container, 1)

        horizontal_layout.addWidget(left_container)

    def _init_info_panel(self, horizontal_layout):
        """初始化信息面板"""
        self.result_widget = InfoWidget(self, self.app_manager)

        self.result_widget.issue_clicked.connect(self.handle_issue_click)
        self.result_widget.setMinimumWidth(300)

        horizontal_layout.addWidget(self.result_widget)
        horizontal_layout.setStretch(0, 4)
        horizontal_layout.setStretch(1, 1)

    def _init_status_bar(self):
        """初始化状态栏"""
        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet(status_bar_style())
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

    def _init_log_dock(self, layout):
        """初始化日志窗口"""
        self.log_dock = QTextEdit()
        self.log_dock.setReadOnly(True)
        self.log_dock.setMaximumHeight(150)
        self.log_dock.setStyleSheet("background-color: #1e1e1e; color: #cccccc;")
        self.log_dock.setVisible(False)
        layout.addWidget(self.log_dock)

    def _add_view_pages(self):
        """添加视图页面"""
        # 确保 view_stack 已初始化
        if not hasattr(self, 'view_stack') or self.view_stack is None:
            logging.error("view_stack 未初始化！")
            return

        # 确保 view_manager 已初始化
        if not self.view_manager:
            logging.error("view_manager 未初始化！")
            return

        # 添加MPR页面
        self.view_stack.addWidget(create_mpr_page(self.view_manager.mpr_views))

        # 添加单视图页面
        single_pages = create_single_pages(self.view_manager.single_views)
        for name in ("axi", "sag", "cor"):
            self.view_stack.addWidget(single_pages[name])

    def _init_views(self, issue_key):
        """初始化视图"""
        if not self.view_manager or not self.data_manager.has_valid_data():
            return

        current_data = self.data_manager.current_data
        if current_data is None:
            return

        if isinstance(current_data, np.ndarray) and current_data.size == 0:
            return

        # 调试日志：检查覆盖层数据
        logging.debug(f"[UI_main._init_views] masks_2D: {len(self.data_manager.masks_2D)}")
        logging.debug(f"[UI_main._init_views] mask_3D: {self.data_manager.mask_3D is not None}")
        logging.debug(f"[UI_main._init_views] mip_image: {self.data_manager.mip_image is not None}")

        if self.data_manager.mip_image is not None:
            logging.debug(f"[UI_main._init_views] mip_image shape: {self.data_manager.mip_image.shape}")
            logging.debug(f"[UI_main._init_views] mip_image dtype: {self.data_manager.mip_image.dtype}")
            logging.debug(
                f"[UI_main._init_views] mip_image range: {self.data_manager.mip_image.min()}~{self.data_manager.mip_image.max()}")

        # 获取初始位置
        pos_vox = self.data_manager.get_initial_position(issue_key)

        # 初始化视图
        self.view_manager.init_views(pos_vox)

        # 设置窗宽窗位
        self.view_manager.set_window_level_all(
            self.data_manager.WW,
            self.data_manager.WL
        )

        # 切换到MPR视图
        self.switch_view_mode("mpr")

    def _connect_signals(self):
        """连接所有信号"""
        self.event_manager.evaluation_finished.connect(self._on_evaluation_finished)

        # 连接事件管理器信号
        self.event_manager.setup_shortcuts()
        self.event_manager.mouse_moved.connect(self._on_mouse_moved)
        self.event_manager.reset_view_requested.connect(self.reset_view)
        self.event_manager.start_evaluation_requested.connect(self.start_eval_with_cache)
        self.event_manager.window_level_changed.connect(
            lambda ww, wl: self.data_manager.apply_window_level(ww, wl, emit_signal=True)
        )

        # 连接评估进度信号
        self.event_manager.evaluation_progress.connect(self._on_evaluation_progress)

        # 连接数据管理器信号
        self.data_manager.data_updated.connect(self._on_data_updated)
        self.data_manager.info_updated.connect(self._on_info_updated)
        self.data_manager.window_level_updated.connect(self._on_window_level_updated)
        self.data_manager.overlays_updated.connect(self._on_overlays_updated)

        # 连接视图信号到事件管理器
        if self.view_manager:
            self.event_manager.connect_view_signals(
                self.view_manager.mpr_views,
                self.view_manager.single_views
            )

        # 设置日志显示
        self.setup_log_display()

    def switch_view_mode(self, mode: str):
        """切换视图模式"""
        if mode not in self._page_indices:
            return

        idx = self._page_indices[mode]
        self.view_stack.setCurrentIndex(idx)

        # 更新视图管理器
        if self.view_manager:
            show_crosshair = (mode == "mpr")
            self.view_manager.update_view_mode(mode, show_crosshair)

        # 更新UI标签
        if hasattr(self, 'ui_tab'):
            self.ui_tab.update_tool_buttons_state(mode)

        # 发射信号
        self.event_manager.view_mode_changed.emit(mode)

    def handle_issue_click(self, issue_key):
        """处理问题点击"""
        if not self.data_manager.has_valid_data():
            return

        # 获取位置
        pos_vox = self.data_manager.get_initial_position(issue_key) # list

        # 更新视图
        if self.view_manager:
            self.view_manager.init_views(pos_vox)

        logging.info(f"已跳转到问题: {issue_key}")

    def reset_view(self):
        """重置视图"""
        if self.view_manager:
            self.view_manager.reset_all_views()

        self.status_bar.showMessage("视图已重置")
        logging.info("[UI_main-reset_view] 视图已重置")

    def _on_mouse_moved(self, z, y, x):
        """处理鼠标移动"""
        self.event_manager.handle_mouse_info(z, y, x, self.data_manager)

    def _on_data_updated(self):
        """处理数据更新"""
        # 如果视图管理器还未初始化，现在初始化它
        if self.view_manager is None:
            logging.debug("[DICOMViewer-_on_data_updated] 数据更新时初始化视图管理器")
            self._init_views_from_data_manager(None)

    def _on_info_updated(self):
        """更新信息面板"""  # 2._init_views_from_data_manager(不需要，视图是视图，信息是信息两块分开)
        # 检查是否有有效数据
        if not self.data_manager.has_valid_data():
            # 如果没有有效数据，让InfoWidget显示空状态
            self.result_widget.clear_info()
            return

        metadata = self.data_manager.metadata
        pred_results = self.data_manager.pred_results

        # 更新信息显示
        self.result_widget.display_info([
            f"患者姓名：\n{metadata.get('PatientName', '未知')}",
            f"患者编号：\n{metadata.get('PatientID', '未知')}",
            f"检查日期：\n{format_date(metadata.get('StudyDate', 'N/A'))}",
            f"检查时间：\n{format_time(metadata.get('StudyTime', 'N/A'))}",
        ])

    def _on_window_level_updated(self, ww, wl):
        """处理窗宽窗位更新"""
        # 更新本地的窗宽窗位值f
        self.WW, self.WL = ww, wl
        # 更新状态栏
        self.status_bar.showMessage(f"窗宽/窗位已更新：WW={ww} WL={wl}")

    def _on_overlays_updated(self):
        """处理覆盖层更新"""
        if self.view_manager:
            logging.debug(f"[UI_main._on_overlays_updated] 调用view_manager.update_overlays")
            self.view_manager.update_overlays()

    def start_eval_with_cache(self):
        """触发评估的逻辑（调用 AppManager 版本）"""
        self.app_manager.start_eval_with_cache()

    def closeEvent(self, event):
        """窗口关闭事件：普通关闭隐藏到后台，真正退出时再清理资源"""
        if not self._allow_close:
            event.ignore()
            self.hide()
            return

        # 清理主动脉VTK资源
        self._cleanup_aorta_vtk()

        # 清理资源
        if self.event_manager:
            self.event_manager.disconnect_all()

        # 断开模型线程信号
        if hasattr(self.app_manager, 'current_thread') and self.app_manager.current_thread:
            self.event_manager.disconnect_model_thread_signals(self.app_manager.current_thread)

        # 断开日志信号
        try:
            self.log_handler.log_signal.disconnect(self.append_log)
        except (TypeError, AttributeError):
            pass

        event.accept()

    def shutdown(self):
        """真正退出程序时清理资源并关闭窗口"""
        self._allow_close = True
        self.close()

    def append_log(self, msg):
        """添加日志"""
        if self.log_dock.isVisible():
            self.log_dock.append(msg)
            self.log_dock.moveCursor(QTextCursor.End)

    def open_study_directory(self):
        """手动选择 Study 目录 → 立即调用模型线程"""
        study_dir = QFileDialog.getExistingDirectory(
            self,
            "选择 Study 目录",
            str(self.series_watcher.scan_dir) if self.series_watcher else os.getcwd(),
            QFileDialog.ShowDirsOnly
        )

        if not study_dir:
            return

        # 保存上下文，供异步回调使用
        self._manual_load_study_dir = study_dir
        self._manual_load_metadata = None

        # 使用与自动评估相同的进度条系统
        self.dialog_manager.show_evaluation_progress()
        self.dialog_manager.update_eval_progress(0, "正在启动评估...")

        # 先断开之前的临时连接，防止重复
        self._disconnect_manual_load_signals()

        # 连接加载完成/错误信号
        self.manual_load_done.connect(self._on_manual_load_done, Qt.QueuedConnection)
        self.manual_load_error.connect(self._on_manual_load_error, Qt.QueuedConnection)

        def _load_in_bg():
            thread = None
            try:
                # 加载 DICOM
                logging.info(f"[DICOMViewer-open_study_directory] 开始手动加载DICOM: {study_dir}")
                data, metadata, filtered_files = load_dcm_data(Path(study_dir))

                if data is None:
                    self.manual_load_error.emit("无法加载该目录数据")
                    return

                # 把新数据同步到共享DataManager
                success = self.data_manager.set_dcm_data(
                    image_data=data,
                    metadata=metadata,
                    study_dir=study_dir,
                    study_uid=metadata.get('StudyInstanceUID', ''),
                    file_list=filtered_files
                )

                if not success:
                    self.manual_load_error.emit("数据加载到DataManager失败")
                    return

                # 更新app_manager文件列表
                self.app_manager.current_file_list = filtered_files
                self._manual_load_metadata = metadata

                body = determine_body_part(metadata)
                thread = (self.app_manager.HEAD_thread
                          if body == 'HEAD' else self.app_manager.CHEST_thread)

                # 存储当前线程引用（与自动评估相同）
                self.app_manager.current_thread = thread

                # 连接模型线程的进度信号
                self.event_manager.connect_model_thread_signals(thread)

                # 断开旧的 pred_finished 连接（如果存在）
                if hasattr(self, '_pred_finished_conn'):
                    try:
                        thread.pred_finished.disconnect(self._pred_finished_conn)
                    except (TypeError, RuntimeError):
                        pass

                # 只连接一次 pred_finished，使用实例方法避免 lambda 闭包
                self._pred_finished_conn = thread.pred_finished.connect(
                    self._on_manual_pred_finished,
                    type=Qt.QueuedConnection
                )

                # 运行模型
                thread.pred(data=data)

            except Exception as e:
                logging.error(f"[DICOMViewer-open_study_directory] 手动加载数据过程中出现错误: {e}")
                self.manual_load_error.emit(str(e))
            finally:
                thread = None

        Thread(target=_load_in_bg, daemon=True).start()

    # -------- 以下三个方法添加到类中（与 open_study_directory 同级）--------

    def _disconnect_manual_load_signals(self):
        """断开手动加载的临时信号连接"""
        try:
            self.manual_load_done.disconnect(self._on_manual_load_done)
        except (TypeError, RuntimeError):
            pass
        try:
            self.manual_load_error.disconnect(self._on_manual_load_error)
        except (TypeError, RuntimeError):
            pass

    def _on_manual_load_done(self, results, metadata, study_path):
        """手动加载完成处理"""
        self.dialog_manager.close_loading_dialog()
        logging.info(f"[DICOMViewer] 手动加载完成: {study_path}")
        self._disconnect_manual_load_signals()

    def _on_manual_load_error(self, msg):
        """手动加载错误处理"""
        self.dialog_manager.close_loading_dialog()
        self.dialog_manager.show_error_box("错误", msg)
        self._disconnect_manual_load_signals()

    def _on_manual_pred_finished(self, results, inference_time_ms):
        """
        模型推理完成后的统一处理。
        pred_finished 信号发射 (results, inference_time_ms)，
        这里转发给 manual_load_done，带上之前保存的 metadata 和 study_dir。
        """
        self.manual_load_done.emit(results, self._manual_load_metadata, self._manual_load_study_dir)

    def select_scan_directory(self):
        """选择扫描目录"""
        # 获取当前扫描目录
        current_dir = self.series_watcher.scan_dir if self.series_watcher else os.getcwd()

        # 打开目录选择对话框
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择扫描目录",
            current_dir,
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )

        if directory:
            # 验证目录
            if not os.path.exists(directory):
                reply = self.dialog_manager.show_question_box(
                    "目录不存在",
                    f"目录 '{directory}' 不存在，是否创建?"
                )
                if reply == QMessageBox.Yes:
                    try:
                        os.makedirs(directory, exist_ok=True)
                    except Exception as e:
                        self.dialog_manager.show_error_box("错误", f"无法创建目录: {str(e)}")
                        return
                else:
                    return

            # 通过AppManager统一更新扫描目录（同步模板/配置/SeriesWatcher/分系统）
            if hasattr(self, 'app_manager') and self.app_manager is not None:
                self.app_manager.update_scan_dir(directory)
            else:
                self.series_watcher.update_scan_dir(directory)

            # 提示用户
            self.dialog_manager.show_message_box(
                "设置已更新",
                f"扫描目录已更新为: {directory}\n监控已重新启动"
            )

    def setup_log_display(self):
        """设置日志显示 - 初始化但不连接信号（避免重复连接）"""
        if getattr(self, '_log_handler_installed', False):
            return

        self.log_handler = global_handler()
        self._log_handler_installed = True

    def toggle_log_view(self):
        """切换日志显示 - 显示时从文件加载历史记录"""
        visible = not self.log_dock.isVisible()
        self.log_dock.setVisible(visible)

        if visible:
            if hasattr(self, 'view_log_btn'):
                self.view_log_btn.setText("隐藏日志")

            # 关键修改：先加载历史日志，再连接实时信号
            self._load_log_history_from_file()

            # 连接实时信号（确保只连接一次）
            try:
                self.log_handler.log_signal.disconnect(self.append_log)
            except TypeError:
                pass  # 信号未连接时会抛出异常，忽略
            self.log_handler.log_signal.connect(self.append_log)

            self.log_dock.moveCursor(QTextCursor.End)
        else:
            if hasattr(self, 'view_log_btn'):
                self.view_log_btn.setText("运行日志")
            # 隐藏时断开信号，避免后台持续更新消耗资源
            try:
                self.log_handler.log_signal.disconnect(self.append_log)
            except TypeError:
                pass

    def _load_log_history_from_file(self):
        """从日志文件加载历史记录到文本框"""
        from AppV3_Xinyi.LogHandler import read_current_log_content

        # 清空当前显示
        self.log_dock.clear()

        # 读取日志文件最后1000行
        content = read_current_log_content(max_lines=1000)
        self.log_dock.setPlainText(content)

        # 滚动到底部
        self.log_dock.moveCursor(QTextCursor.End)

    def toggle_mask(self, checked: bool):
        """把掩码显示开关同步到所有视图"""
        if not self.view_manager:
            return

        for view in (*self.view_manager.mpr_views.values(), *self.view_manager.single_views.values()):
            view.set_mask_visible(checked)

    def on_axis_triggered(self, checked):
        """切换十字线显示状态"""
        if not self.view_manager:
            return

        # 更新多平面视图的十字线可见状态
        for view in self.view_manager.mpr_views.values():
            if view != self.view_manager.mpr_views.get("mip"):  # MIP视图不需要十字线
                view.set_crosshair_visible(checked)

    def open_window_level_settings(self):
        """弹出窗宽窗位设置对话框"""
        # 从DataManager获取当前窗宽窗位
        current_ww = self.data_manager.WW
        current_wl = self.data_manager.WL

        # 使用DialogManager显示设置对话框
        result = self.dialog_manager.show_window_level_dialog(current_ww, current_wl)

        if result[0] is not None:  # 用户点击了确定
            new_ww, new_wl = result
            # 通过EventManager更新窗宽窗位
            self.event_manager.window_level_changed.emit(new_ww, new_wl)

    # -------- 工具栏相关功能 --------
    def _current_views(self):
        """返回当前可见的所有 MPRView 实例"""
        idx = self.view_stack.currentIndex()
        if idx == self._page_indices["mpr"]:
            return [self.view_manager.mpr_views[k] for k in ("axi", "sag", "cor", "mip")]
        else:
            for k, v in self._page_indices.items():
                if v == idx:
                    return [self.view_manager.single_views[k]]
        return []

    def set_tool_mode(self, mode):
        """mode: 'view' | 'hand' | 'zoom'"""
        idx = self.view_stack.currentIndex()
        if idx != self._page_indices["mpr"]:  # 只在单视图模式下生效
            for v in self._current_views():
                v.setMouseMode(mode)
        self.status_bar.showMessage(f"已切换到模式：{mode}")

    def show_eval_dialog(self):
        """展示弹窗提示并开始评估，防止重复点击"""
        # 使用DialogManager显示评估确认对话框
        self.dialog_manager.show_eval_dialog()

    def apply_window_level(self):
        """用新的窗宽窗位重新生成 current_data，并重绘所有视图"""
        # 通过事件管理器发射信号来更新窗宽窗位
        self.event_manager.window_level_changed.emit(self.WW, self.WL)

        # 更新状态栏显示
        self.status_bar.showMessage(f"窗宽/窗位已更新：WW={self.WW} WL={self.WL}")

    def _on_evaluation_progress(self, progress_value):
        """处理评估进度更新"""
        status_text = self._get_progress_status_text(progress_value)
        self.dialog_manager.update_eval_progress(progress_value, status_text)

    @staticmethod
    def _get_progress_status_text(progress_value):
        """根据进度值获取状态文本"""
        if progress_value < 20:
            return "正在加载模型..."
        elif progress_value < 50:
            return "正在运行图像分析..."
        elif progress_value < 80:
            return "正在生成结果..."
        else:
            return "正在完成评估..."

    def _on_evaluation_finished(self, results):
        """处理评估完成"""
        # 更新数据管理器
        self.data_manager.pred_results = results

        # 启用评估按钮
        self.result_widget.eval_button.setEnabled(True)

        # 更新状态栏
        self.status_bar.showMessage("评估完成")

        # 断开模型线程信号
        if hasattr(self.app_manager, 'current_thread') and self.app_manager.current_thread:
            self.event_manager.disconnect_model_thread_signals(self.app_manager.current_thread)

    def _init_views_from_data_manager(self, issue_key):
        """从共享DataManager初始化视图"""
        # 调试：检查数据状态
        logging.debug(f"[DICOMViewer._init_views_from_data_manager] 开始初始化")
        # logging.debug(f"[DICOMViewer] data: {self.data_manager.data is not None}")
        # logging.debug(f"[DICOMViewer] metadata: {len(self.data_manager.metadata)} items")
        # logging.debug(f"[DICOMViewer] pred_results: {len(self.data_manager.pred_results)} items")
        # logging.debug(f"[DICOMViewer] mip_image: {self.data_manager.mip_image is not None}")
        # logging.debug(f"[DICOMViewer] masks_2D: {len(self.data_manager.masks_2D)}")
        # logging.debug(f"[DICOMViewer] mask_3D: {self.data_manager.mask_3D is not None}")

        # 检查DataManager
        if self.data_manager is None:
            logging.error("[DICOMViewer] DataManager为空，无法初始化视图")
            return

        # 先清理旧的视图资源
        if self.view_manager is not None:
            self._cleanup_view_manager()

        self.view_manager = ViewManager(self.data_manager)
        self._add_view_pages()

        # 连接视图信号
        self.event_manager.connect_view_signals(
            self.view_manager.mpr_views,
            self.view_manager.single_views
        )

        # 切换到MPR视图
        self.switch_view_mode("mpr")

        logging.debug("[DICOMViewer._init_views_from_data_manager] 初始化完成")

    def _cleanup_view_manager(self):
        """清理旧的 ViewManager 和视图页面，防止内存泄漏"""
        if not hasattr(self, 'view_stack') or self.view_stack is None:
            return

        # 断开旧视图的信号
        if self.event_manager and self.view_manager:
            try:
                self.event_manager.disconnect_view_signals(
                    self.view_manager.mpr_views,
                    self.view_manager.single_views
                )
            except Exception:
                pass

        # 从 view_stack 中移除并删除所有旧页面
        while self.view_stack.count() > 0:
            widget = self.view_stack.widget(0)
            self.view_stack.removeWidget(widget)
            widget.deleteLater()

        # 释放旧 ViewManager
        if self.view_manager:
            self.view_manager.deleteLater()
            self.view_manager = None

        # 强制垃圾回收
        import gc
        gc.collect()

        logging.info("[UI_main] 旧视图资源已清理")

    def _init_empty_views(self):
        """初始化空视图 - 现在通过DataManager管理占位数据"""
        # 检查DataManager
        if self.data_manager is None:
            logging.error("[DICOMViewer] DataManager为空，无法初始化空视图")
            return

        # 初始化视图管理器，传入DataManager
        self.view_manager = ViewManager(self.data_manager)

        # 添加视图页面
        self._add_view_pages()

        # 连接视图信号
        self.event_manager.connect_view_signals(
            self.view_manager.mpr_views,
            self.view_manager.single_views
        )

        # 更新状态栏
        self.status_bar.showMessage("等待加载数据...")

        logging.debug("[DICOMViewer-_init_empty_views] 空视图初始化完成")

    def _ensure_aorta_page(self):
        """确保主动脉诊断页面存在"""
        if getattr(self, 'aorta_page', None) is None or getattr(self, 'aorta_ui', None) is None:
            self.aorta_page = QWidget()
            self.aorta_ui = Ui_AortaMainWidget()
            self.aorta_ui.setupUi(self.aorta_page, main_window=self)
            self.content_stack.addWidget(self.aorta_page)

    def _switch_to_aorta_tab(self):
        """切换到启动夹层诊断标签页"""
        target_idx = -1
        for i in range(self.ribbon_tabs.count()):
            if self.ribbon_tabs.tabText(i) == "启动夹层诊断":
                target_idx = i
                break
        if target_idx >= 0:
            if self.ribbon_tabs.currentIndex() == target_idx:
                self.switch_to_aorta_page()
            else:
                self.ribbon_tabs.setCurrentIndex(target_idx)
        else:
            self.switch_to_aorta_page()

    def show_aorta_case_result(self, study_uid: str, slide_info=None):
        """从数据库恢复指定病例的 DICOM + 分割 mask + 分类结果并展示到分系统页面"""
        from AortaDataLoader import load_aorta_case
        from AortaFunction import apply_aorta_case, restore_aorta_stored_result

        try:
            self._ensure_aorta_page()

            # 当前页面有未保存操作或正在显示其他病例时，先确认是否覆盖
            current_ui = getattr(self, 'aorta_ui', None)
            if current_ui is not None:
                if getattr(current_ui, '_seg_busy', False) or getattr(current_ui, '_cls_busy', False):
                    QMessageBox.information(
                        self, "正在处理中",
                        "主动脉分割/分类正在进行，请等待完成后再查看其他病例。"
                    )
                    return
                current_uid = getattr(current_ui, 'study_uid', None)
                has_data = getattr(current_ui, 'processed_data', None) is not None
                has_unsaved_seg = (
                    getattr(current_ui, '_unsaved_result', False)
                    or (getattr(current_ui, 'mask_data', None) is not None
                        and getattr(current_ui, 'classification_result', None) is None)
                )
                need_confirm = False
                if has_data and current_uid and current_uid != study_uid:
                    need_confirm = True
                elif has_data and current_uid == study_uid and has_unsaved_seg:
                    need_confirm = True
                if need_confirm:
                    reply = QMessageBox.question(
                        self,
                        "确认切换病例",
                        "分系统当前正在显示其他病例或存在未保存的分析结果，\n"
                        "是否覆盖当前页面并查看目标病例？",
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    if reply != QMessageBox.Yes:
                        return

            self._switch_to_aorta_tab()
            self.showMaximized()
            self.activateWindow()
            self.raise_()

            app_manager = getattr(self, 'app_manager', None)
            db = getattr(app_manager, 'aorta_db', None)
            stored = None
            if db is not None:
                try:
                    stored = db.get_result(study_uid)
                except Exception as e:
                    logging.exception("[DICOMViewer] 读取主动脉结果失败")
                    QMessageBox.warning(self, "错误", f"读取主动脉结果失败:\n{e}")
                    return

            if stored is None:
                # 手动“仅分割完成”滑窗的查看细节：若当前页面仍是该病例则直接保持显示
                if slide_info and slide_info.get('manual_seg_only'):
                    aorta_ui = getattr(self, 'aorta_ui', None)
                    if (aorta_ui is not None
                            and getattr(aorta_ui, 'study_uid', None) == study_uid
                            and getattr(aorta_ui, 'mask_data', None) is not None):
                        self.status_bar.showMessage(f"当前已显示该病例分割结果: {study_uid}")
                        return
                    case_info = slide_info.get('case_info') or {}
                    study_dir = case_info.get('study_dir')
                    if study_dir:
                        try:
                            case = load_aorta_case(
                                study_dir,
                                file_list=case_info.get('file_list') or None,
                                study_uid=study_uid or None,
                            )
                            if case_info.get('metadata'):
                                case.metadata = case_info['metadata']
                            apply_aorta_case(self, case)
                            self.status_bar.showMessage(f"已加载病例影像（尚未分类）: {study_uid}")
                            return
                        except Exception as e:
                            logging.exception("[DICOMViewer] 加载病例影像失败")
                            QMessageBox.warning(self, "提示", f"加载病例影像失败:\n{e}")
                            return
                    QMessageBox.information(self, "提示", "该病例尚未完成分类，无法加载完整结果。")
                    return

                QMessageBox.warning(self, "提示", f"未找到该病例的主动脉分析结果：\n{study_uid}")
                return

            dicom_dir = getattr(stored, 'dicom_dir', '') or ''
            if not dicom_dir:
                QMessageBox.warning(self, "提示", "数据库结果未记录原始DICOM目录，无法加载图像。")
                return

            try:
                case = load_aorta_case(
                    dicom_dir,
                    file_list=getattr(stored, 'file_list', None) or None,
                    study_uid=study_uid or None,
                )
            except Exception as e:
                logging.exception("[DICOMViewer] 加载数据库结果对应DICOM失败")
                QMessageBox.warning(self, "提示", f"加载原始DICOM数据失败:\n{e}")
                return

            if getattr(stored, 'metadata', None):
                case.metadata = stored.metadata
            if getattr(stored, 'study_uid', None):
                case.study_uid = stored.study_uid
            if getattr(stored, 'series_uid', None):
                case.series_uid = stored.series_uid
            if getattr(stored, 'folder_name', None):
                case.folder_name = stored.folder_name or case.folder_name
            if getattr(stored, 'dicom_dir', None):
                case.study_dir = stored.dicom_dir or case.study_dir
            if getattr(stored, 'file_list', None):
                case.file_list = list(stored.file_list)

            if tuple(stored.mask.shape) != tuple(case.data.shape):
                QMessageBox.warning(
                    self, "提示",
                    f"数据库 mask 尺寸与原始 DICOM 不一致:\n"
                    f"mask={stored.mask.shape}, dicom={case.data.shape}"
                )
                return

            apply_aorta_case(self, case)
            restore_aorta_stored_result(self, case, stored)

            self.status_bar.showMessage(f"已加载主动脉分析结果: {study_uid}")
            logging.info("[DICOMViewer] 已从数据库加载主动脉结果: %s", study_uid)
        except Exception as e:
            logging.exception("[DICOMViewer] 打开主动脉病例详情失败")
            QMessageBox.warning(self, "错误", f"打开主动脉病例详情失败:\n{e}")

    def load_history_case(self, study_uid: str):
        """加载历史记录病例"""
        logging.info("[DICOMViewer-load_history_case] 用户选择历史记录")
        # 1. 从历史管理器查找记录
        record = self.app_manager.history_manager.get_case_by_study_uid(study_uid)

        if not record:
            self.dialog_manager.show_error_box("错误", f"未找到历史记录: {study_uid}")
            return

        try:
            # 2. 加载DICOM数据（仅文件读取，无模型推理）
            study_dir = Path(record['dicom_dir'])
            file_list = [Path(p) for p in record['file_list']]

            image_data, metadata, _ = load_dcm_data(
                study_dir,
                study_uid=study_uid,
                file_list=file_list
            )

            if image_data is None:
                self.dialog_manager.show_error_box("错误", "无法加载历史DICOM数据")
                return

            results = record.get('results', {})
            # 还原 mask_3D
            for task_name, result in results.items():
                if isinstance(result, dict) and 'mask_3D' in result:
                    coords = result['mask_3D']
                    if isinstance(coords, list):  # 是坐标列表
                        z, y, x = image_data.shape
                        mask = np.zeros((z, y, x), dtype=np.uint8)
                        for coord in coords:
                            mask[tuple(coord)] = 1
                        result['mask_3D'] = mask
                    elif isinstance(coords, (str, type(None))):
                        result['mask_3D'] = None

            # 还原肺尖、肺底掩码mask_2D（从稀疏坐标还原）
            for task_name in ['CHEST_MissArea_Top', 'CHEST_MissArea_Bot']:
                if task_name in results:
                    result = results[task_name]
                    if isinstance(result, dict) and 'mask' in result:
                        coords = result['mask']
                        if isinstance(coords, list) and len(coords) > 0:  # 稀疏坐标列表
                            # 2D掩码形状与图像的xy维度相同
                            h, w = image_data.shape[1], image_data.shape[2]
                            mask = np.zeros((h, w), dtype=np.uint8)
                            for coord in coords:
                                if len(coord) >= 2:
                                    # 坐标可能是[y, x]或[z, y, x]，取最后两维
                                    y, x = coord[-2], coord[-1]
                                    if 0 <= y < h and 0 <= x < w:
                                        mask[y, x] = 1
                            result['mask'] = mask
                        else:
                            # mask不是列表或为空，设为None
                            result['mask'] = None

            body_part = record.get('body_part', 'CHEST')
            if body_part == 'CHEST':
                # 胸部：骨头分割后MIP
                bone_seg = Seg2Zero(threshold=200)
                mip_generator = MIP(axis=0)
                image_processed = bone_seg(image_data)
                mip_array = mip_generator(image_processed)
                mip_image = mip_array  # 已是uint8

            elif body_part == 'HEAD':
                # 颅脑：直接MIP，然后归一化到0-255
                mip_generator = MIP(axis=0)
                mip_array = mip_generator(image_data)

                # 归一化到0-255
                mip_float = mip_array.astype(np.float32)
                mip_float -= mip_float.min()
                if mip_float.max() > 0:
                    mip_float /= mip_float.max()
                mip_image = (mip_float * 255).astype(np.uint8)
            else:
                mip_image = None

            # 将MIP放入对应结果中
            if mip_image is not None:
                if 'HEAD_MissAlign' in results:
                    results['HEAD_MissAlign']['MIP'] = mip_image
                if 'CHEST_MissAlign' in results:
                    results['CHEST_MissAlign']['MIP'] = mip_image

            # 3. 设置到DataManager（直接赋值预测结果，不启动模型）
            self.data_manager.set_dcm_data(
                image_data=image_data,
                metadata=metadata,
                study_dir=str(study_dir),
                study_uid=study_uid,
                file_list=file_list
            )
            self.data_manager.pred_results = results  # 使用还原后的结果（含MIP）

            # 4. 更新AppManager的当前文件列表（保持状态一致）
            self.app_manager.current_file_list = record.get('file_list', [])
            self.app_manager.current_study_dir = study_dir
            self.app_manager.current_study_uid = study_uid

            # 5. 初始化视图（如果视图管理器未初始化则创建）
            if self.view_manager is None:
                self._init_views_from_data_manager(issue_key=None)
            else:
                # 视图已存在，更新数据即可
                self.view_manager.init_views(pos_vox=self.data_manager.get_initial_position(None))

            # 6. 更新UI显示
            self.result_widget.fill_results_table(results)
            patient_name = record.get('patient_name', 'Unknown')
            timestamp = record.get('timestamp', 'N/A')
            self.status_bar.showMessage(f"已加载历史记录: {patient_name} ({timestamp})")
            logging.info(f"[DICOMViewer-load_history_case] 历史记录加载完成: {study_uid}")

        except Exception as e:
            tb_str = traceback.format_exc()
            logging.error(f"[DICOMViewer-load_history_case] 加载历史记录失败: {e}\n{tb_str}")
            self.dialog_manager.show_error_box("错误", f"加载历史记录失败: {str(e)}\n\n详情见日志")
