# AppV4_Cloud/UI_TAB.py
"""
工具栏中的各个标签页
"""
from PyQt5.QtCore import QSize, Qt, QDate
from PyQt5.QtWidgets import (QWidget, QHBoxLayout, QToolBar, QVBoxLayout, QActionGroup, QToolButton, QMenu, QAction,
                             QLabel, QDialog, QTableWidget, QAbstractItemView, QPushButton, QTableWidgetItem, QDateEdit,
                             QButtonGroup, QRadioButton, QHeaderView, QGroupBox, QTextEdit, QMessageBox, QFileDialog)
from PyQt5.QtGui import QPixmap, QIcon, QColor
from user_settings import KeywordDialog
import sys, logging
from pathlib import Path
import json, os
from typing import List, Dict
from datetime import datetime


def resource_path(relative_path: str) -> Path:
    """返回开发/打包后都能用的绝对路径"""
    if hasattr(sys, '_MEIPASS'):                 # 被打包后的临时目录
        base = Path(sys._MEIPASS)
    else:                                        # 源码阶段
        base = Path(__file__).parent.parent      # 你的项目根
    return base / relative_path


class UI_TAB:
    def __init__(self, tab_widget, parent):
        self.tab_widget = tab_widget
        self.parent = parent
        self.ico_size = self.calculate_icon_size()  # 通用图标尺寸计算
        # 图标路径
        self.ICON_DIR = resource_path('Icon')

        # 初始化所有标签页
        self.setup_file_tab()
        self.setup_common_tools_tab()
        self.setup_view_tab()
        self.setup_monitor_tab()
        self.setup_aorta_tab()

        self.add_logo_to_top_right()    # 添加logo

        self.history_dlg = None  # 避免重复创建窗口
        self.database_dlg = None  # 

    def calculate_icon_size(self):
        """计算图标尺寸（使用DICOMViewer的DPI参数）"""
        return int(28 * self.parent.dpi / self.parent.base * self.parent.dpr)

    def setup_file_tab(self):
        """设置"文件"标签页"""
        self.file_tab = QWidget()
        self.tab_widget.addTab(self.file_tab, "文件")

        # 布局设置
        file_layout = QHBoxLayout(self.file_tab)
        file_layout.setContentsMargins(1, 1, 1, 1)
        file_layout.setSpacing(0)

        # 工具栏
        self.file_toolbar = QToolBar()
        self.file_toolbar.setIconSize(QSize(self.ico_size, self.ico_size))
        self.file_toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        file_layout.addWidget(self.file_toolbar)
        file_layout.addStretch()
        file_layout.setAlignment(Qt.AlignTop)

        # "选择数据"按钮
        self.action_study = self.file_toolbar.addAction(
            QIcon(str(self.ICON_DIR / "PatientData.png")), "选择数据"
        )
        self.action_study.triggered.connect(self.parent.open_study_directory)

        # [删除] "历史记录"按钮已移除，功能由"数据库"替代

        # "数据库"按钮（原"历史记录"位置）
        self.action_database = self.file_toolbar.addAction(
            QIcon(str(self.ICON_DIR / "Database.png")), "数据库"
        )
        self.action_database.triggered.connect(self.open_database_dialog)

    # 打开数据库对话框
    def open_database_dialog(self):
        if self.database_dlg is None:
            self.database_dlg = DatabaseDialog(self.parent)
        self.database_dlg.refresh_data()  # 每次打开刷新数据
        self.database_dlg.show()

    def setup_common_tools_tab(self):
        """设置"常用工具"标签页"""
        self.common_tools_tab = QWidget()
        self.tab_widget.addTab(self.common_tools_tab, "常用工具")

        # 布局设置
        common_tools_layout = QVBoxLayout(self.common_tools_tab)
        common_tools_layout.setContentsMargins(1, 1, 1, 1)
        common_tools_layout.setSpacing(0)

        # 工具栏
        self.common_tools_toolbar = QToolBar()
        self.common_tools_toolbar.setIconSize(QSize(self.ico_size, self.ico_size))
        self.common_tools_toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        common_tools_layout.addWidget(self.common_tools_toolbar)
        common_tools_layout.addStretch()
        common_tools_layout.setAlignment(Qt.AlignTop)

        # 工具操作动作
        self.action_hand = self.common_tools_toolbar.addAction(
            QIcon(str(self.ICON_DIR / "translation.png")), "平移图像"
        )
        self.action_hand.setCheckable(True)
        self.action_hand.triggered.connect(lambda: self.parent.set_tool_mode("pan"))

        self.action_zoom = self.common_tools_toolbar.addAction(
            QIcon(str(self.ICON_DIR / "resize.png")), "缩放图像"
        )
        self.action_zoom.setCheckable(True)
        self.action_zoom.triggered.connect(lambda: self.parent.set_tool_mode("zoom"))

        self.action_reset = self.common_tools_toolbar.addAction(
            QIcon(str(self.ICON_DIR / "reset.png")), "重置视图"
        )
        self.action_reset.triggered.connect(self.parent.reset_view)

        self.action_mask = self.common_tools_toolbar.addAction(
            QIcon(str(self.ICON_DIR / "mask.png")), "显示掩码"
        )
        self.action_mask.setCheckable(True)
        self.action_mask.setChecked(True)
        self.action_mask.triggered.connect(self.parent.toggle_mask)

        # 互斥按钮组
        self.tool_group = QActionGroup(self.parent)
        self.tool_group.setExclusive(True)
        self.tool_group.addAction(self.action_hand)
        self.tool_group.addAction(self.action_zoom)

    def setup_view_tab(self):
        view_tab = QWidget()
        self.tab_widget.addTab(view_tab, "窗口视图")

        lay = QHBoxLayout(view_tab)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        lay.setAlignment(Qt.AlignTop)

        bar = self.build_toolbar()
        lay.addWidget(bar)
        lay.addStretch()

        # —— 工具按钮 ——
        self.tool_axis = bar.addAction(QIcon(os.fspath(self.ICON_DIR / "Axis.png")), "显示轴线")
        self.tool_axis.setCheckable(True)
        self.tool_axis.setChecked(True)
        self.tool_axis.triggered.connect(self.parent.on_axis_triggered)

        self.tool_ww_wl = bar.addAction(QIcon(os.fspath(self.ICON_DIR / "WindowSetting.png")), "窗宽位设置")
        self.tool_ww_wl.triggered.connect(lambda: self.parent.open_window_level_settings())

        # 下拉“切换视图”
        switch_btn = QToolButton()
        switch_btn.setText("切换视图")
        switch_btn.setIcon(QIcon(os.fspath(self.ICON_DIR / "SwitchView.png")))
        switch_btn.setPopupMode(QToolButton.InstantPopup)
        switch_btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        menu = QMenu(switch_btn)
        for name, mode in [("横断面", "axi"), ("矢状面", "sag"),
                           ("冠状面", "cor"), ("多视图", "mpr")]:
            act = QAction(name, self.parent)
            act.triggered.connect(lambda _, m=mode: self.parent.switch_view_mode(m))
            menu.addAction(act)
        switch_btn.setMenu(menu)
        bar.addWidget(switch_btn)

        # 统一存个成员，方便外面调用（如 update_tool_buttons_state）
        self.view_toolbar = bar

        self.tool_axis.setChecked(True)  # 保证初始为按下

    def setup_monitor_tab(self):
        """设置"设置"标签页 - 精简入口，点击打开SettingsDialog"""
        settings_tab = QWidget()
        self.tab_widget.addTab(settings_tab, "更多设置")

        lay = QHBoxLayout(settings_tab)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        lay.setAlignment(Qt.AlignTop)

        bar = self.build_toolbar()
        lay.addWidget(bar)
        lay.addStretch()

        # 只保留"设置"按钮，点击打开SettingsDialog
        # 注：如果没有 settings.png 图标，可去掉 QIcon(...) 参数，只保留 "设置"
        self.action_settings = bar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "settings.png")), "更多设置"
        )
        self.action_settings.triggered.connect(self.parent.app_manager.open_settings)

        self.settings_toolbar = bar


    def _invoke_aorta_action(self, action_name, *args):
        """延迟调用主动脉功能模块，布局阶段允许功能模块尚未接入"""
        try:
            import AortaFunction
            action = getattr(AortaFunction, action_name)
        except (ImportError, AttributeError) as e:
            logging.warning("主动脉功能模块尚未接入: %s", e)
            QMessageBox.information(self.parent, "提示", "该功能将在后续任务接入")
            return

        action(self.parent, *args)

    def _switch_aorta_view_mode(self, mode):
        aorta_ui = getattr(self.parent, 'aorta_ui', None)
        if aorta_ui is not None:
            aorta_ui.switch_view_mode(mode)

    def setup_aorta_tab(self):
        """创建主动脉功能标签页"""
        aorta_tab_widget = QWidget()
        self.tab_widget.addTab(aorta_tab_widget, "启动夹层诊断")

        layout = QHBoxLayout(aorta_tab_widget)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        layout.setAlignment(Qt.AlignTop)

        self.aorta_toolbar = self.build_toolbar()
        layout.addWidget(self.aorta_toolbar)
        layout.addStretch()

        self.action_aorta_file = self.aorta_toolbar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "PatientData.png")), "文件"
        )
        self.action_aorta_file.triggered.connect(
            lambda: self._invoke_aorta_action("on_aorta_file_clicked")
        )

        self.btn_aorta_view_switch = QToolButton()
        self.btn_aorta_view_switch.setText("切换视图")
        self.btn_aorta_view_switch.setIcon(QIcon(os.fspath(self.ICON_DIR / "SwitchView.png")))
        self.btn_aorta_view_switch.setPopupMode(QToolButton.InstantPopup)
        self.btn_aorta_view_switch.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        menu = QMenu(self.btn_aorta_view_switch)
        for text, mode in [
            ("多视图", "mpr"),
            ("横断面", "axi"),
            ("冠状面", "cor"),
            ("矢状面", "sag"),
            ("三维重建", "3d")
        ]:
            action = menu.addAction(text)
            action.triggered.connect(lambda checked, m=mode: self._switch_aorta_view_mode(m))
        self.btn_aorta_view_switch.setMenu(menu)
        self.aorta_toolbar.addWidget(self.btn_aorta_view_switch)

        self.action_aorta_zoom = self.aorta_toolbar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "resize.png")), "缩放"
        )
        self.action_aorta_zoom.setCheckable(True)
        self.action_aorta_zoom.triggered.connect(
            lambda checked: self._invoke_aorta_action("on_aorta_zoom", checked)
        )

        self.action_aorta_pan = self.aorta_toolbar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "translation.png")), "移动"
        )
        self.action_aorta_pan.setCheckable(True)
        self.action_aorta_pan.triggered.connect(
            lambda checked: self._invoke_aorta_action("on_aorta_pan", checked)
        )

        self.action_aorta_reset = self.aorta_toolbar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "reset.png")), "重置"
        )
        self.action_aorta_reset.triggered.connect(
            lambda: self._invoke_aorta_action("on_aorta_reset")
        )

        self.action_aorta_ww = self.aorta_toolbar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "WindowSetting.png")), "窗宽窗位"
        )
        self.action_aorta_ww.triggered.connect(
            lambda: self._invoke_aorta_action("on_aorta_ww")
        )

        self.action_aorta_mask = self.aorta_toolbar.addAction(
            QIcon(os.fspath(self.ICON_DIR / "mask.png")), "隐藏掩码"
        )
        self.action_aorta_mask.triggered.connect(
            lambda: self._invoke_aorta_action("on_aorta_mask")
        )

        self.action_aorta_exit = self.aorta_toolbar.addAction("退出诊断系统")
        self.action_aorta_exit.setIcon(QIcon())
        self.action_aorta_exit.triggered.connect(self.parent.on_aorta_exit)

    def build_toolbar(self) -> QToolBar:
        """统一建工具栏：图标尺寸、高度、样式"""
        bar = QToolBar()
        bar.setIconSize(QSize(self.ico_size, self.ico_size))
        bar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        # 高度与 UI_Old.py 保持同步
        h = int(56 * self.parent.dpi / self.parent.base * self.parent.dpr)
        bar.setFixedHeight(h)
        return bar

    def update_tool_buttons_state(self, mode):
        """根据当前模式更新工具按钮状态"""
        is_single = (mode != "mpr")
        self.action_hand.setEnabled(is_single)
        self.action_zoom.setEnabled(is_single)

        # 如果当前模式是mpr（多视图模式），则重置按钮状态
        if not is_single:
            self.action_hand.setChecked(False)
            self.action_zoom.setChecked(False)
            # 切换回view模式（由DICOMViewer处理）
            self.parent.set_tool_mode("view")

    def add_logo_to_top_right(self):
        """在菜单栏最右侧添加两个 LOGO 图标"""
        # 创建一个容器 widget
        logo_widget = QWidget()
        layout = QHBoxLayout(logo_widget)
        layout.setContentsMargins(0, 0, 6, 0)  # 右留 6 px 边距
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        # 图标路径
        logo1_path = str(self.ICON_DIR / "Xinyi_logo.png")
        logo2_path = str(self.ICON_DIR / "SMU_logo.png")

        # 创建两个 QLabel 显示图标
        target_h = int(50 * self.parent.dpi / self.parent.base * self.parent.dpr)

        for path in (logo1_path, logo2_path):
            px = QPixmap(path)
            if px.isNull():
                continue
            # 按高度等比例缩放
            px = px.scaledToHeight(target_h, Qt.SmoothTransformation)
            lab = QLabel()
            lab.setPixmap(px)
            lab.setAttribute(Qt.WA_TranslucentBackground)  # 关键：透明背景
            lab.setStyleSheet("background:transparent; margin:0px; border:0px; padding:0px;")
            # ↓↓↓ 关键：定死大小，禁止再缩放
            lab.setFixedSize(px.width(), px.height())
            lab.setScaledContents(False)
            layout.addWidget(lab)

        # 4. 放到右上角
        self.tab_widget.setCornerWidget(logo_widget, Qt.TopRightCorner)


# DatabaseDialog 类
class DatabaseDialog(QDialog):
    """数据库管理器对话框"""

    TASK_LABEL_MAP = {
        'HEAD_MissArea_Top': '颅脑-顶部漏扫',
        'HEAD_MissArea_Bot': '颅脑-底部漏扫',
        'HEAD_MissAlign': '颅脑-摆位不正',
        'HEAD_MotionArti': '颅脑-运动伪影',
        'CHEST_MissArea_Top': '胸部-肺尖漏扫',
        'CHEST_MissArea_Bot': '胸部-肺底漏扫',
        'CHEST_MissAlign': '胸部-摆位不正',
        'CHEST_MotionArti_Bth': '胸部-呼吸运动伪影',
        'MetalArti': '金属伪影',
    }

    BODY_PART_MAP = {'HEAD': '颅脑', 'CHEST': '胸部', 'UNKNOWN': '未知'}

    STATUS_DISPLAY = {
        'passed': ('✅ 通过', '#28a745'),
        'rejected': ('❌ 拒绝', '#dc3545'),
        'failed': ('⚠️ 失败', '#ffc107'),
        'unknown': ('❓ 未知', '#6c757d'),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_win = parent
        self.setWindowTitle("数据库管理器")
        self.resize(900, 600)

        # 分页状态
        self.current_page = 1
        self.page_size = 20
        self.total_records = 0

        # [新增] 刷新状态
        self._pending_refresh = False  # 有待刷新标志

        self._init_ui()
        self._connect_signals()
        self._connect_app_signals()  # [新增] 连接应用级信号

    def _init_ui(self):
        """初始化界面"""
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(10)

        # ====== 左侧筛选面板 ======
        filter_panel = QWidget()
        filter_panel.setFixedWidth(200)
        filter_layout = QVBoxLayout(filter_panel)
        filter_layout.setAlignment(Qt.AlignTop)

        # 日期范围
        filter_layout.addWidget(QLabel("日期范围:"))
        date_layout = QVBoxLayout()
        self.start_date_edit = QDateEdit()
        self.start_date_edit.setCalendarPopup(True)
        self.start_date_edit.setDate(QDate.currentDate().addDays(-7))
        self.end_date_edit = QDateEdit()
        self.end_date_edit.setCalendarPopup(True)
        self.end_date_edit.setDate(QDate.currentDate())
        date_layout.addWidget(QLabel("开始:"))
        date_layout.addWidget(self.start_date_edit)
        date_layout.addWidget(QLabel("结束:"))
        date_layout.addWidget(self.end_date_edit)
        filter_layout.addLayout(date_layout)

        # 检查部位
        filter_layout.addWidget(QLabel("检查部位:"))
        self.body_part_group = QButtonGroup(self)
        self.radio_all = QRadioButton("全部")
        self.radio_head = QRadioButton("颅脑(HEAD)")
        self.radio_chest = QRadioButton("胸部(CHEST)")
        self.radio_all.setChecked(True)
        self.body_part_group.addButton(self.radio_all, 0)
        self.body_part_group.addButton(self.radio_head, 1)
        self.body_part_group.addButton(self.radio_chest, 2)
        filter_layout.addWidget(self.radio_all)
        filter_layout.addWidget(self.radio_head)
        filter_layout.addWidget(self.radio_chest)

        # 质控结果
        filter_layout.addWidget(QLabel("质控结果:"))
        self.qc_result_group = QButtonGroup(self)
        self.radio_qc_all = QRadioButton("全部")
        self.radio_qc_pass = QRadioButton("通过")
        self.radio_qc_reject = QRadioButton("拒绝")
        self.radio_qc_fail = QRadioButton("失败")
        self.radio_qc_all.setChecked(True)
        self.qc_result_group.addButton(self.radio_qc_all, 0)
        self.qc_result_group.addButton(self.radio_qc_pass, 1)
        self.qc_result_group.addButton(self.radio_qc_reject, 2)
        self.qc_result_group.addButton(self.radio_qc_fail, 3)
        filter_layout.addWidget(self.radio_qc_all)
        filter_layout.addWidget(self.radio_qc_pass)
        filter_layout.addWidget(self.radio_qc_reject)
        filter_layout.addWidget(self.radio_qc_fail)

        # 查询按钮
        self.query_btn = QPushButton("查询")
        self.query_btn.clicked.connect(self._on_query)
        filter_layout.addWidget(self.query_btn)

        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self._on_reset)
        filter_layout.addWidget(self.reset_btn)

        filter_layout.addStretch()

        # 统计摘要
        filter_layout.addWidget(QLabel("─── 统计摘要 ───"))
        self.stats_label = QLabel("总例数: 0\n通过: 0\n拒绝: 0")
        self.stats_label.setStyleSheet("color: #666; font-size: 0.75em;")
        filter_layout.addWidget(self.stats_label)

        main_layout.addWidget(filter_panel)

        # ====== 右侧内容区域 ======
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # 状态栏（显示刷新提示）
        self.status_bar = QLabel("")
        self.status_bar.setStyleSheet("color: #0066cc; font-size: 0.75em;")
        right_layout.addWidget(self.status_bar)

        # 病例列表
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["患者姓名", "检查时间", "部位", "结果", "设备"])

        # 允许用户调整列宽
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.cellClicked.connect(self._on_row_selected)
        right_layout.addWidget(self.table)

        # 分页控件
        page_layout = QHBoxLayout()
        page_layout.addStretch()
        self.page_label = QLabel("第 0 条 / 共 0 条")
        page_layout.addWidget(self.page_label)

        self.btn_first = QPushButton("首页")
        self.btn_prev = QPushButton("上页")
        self.btn_next = QPushButton("下页")
        self.btn_last = QPushButton("末页")
        page_layout.addWidget(self.btn_first)
        page_layout.addWidget(self.btn_prev)
        page_layout.addWidget(self.btn_next)
        page_layout.addWidget(self.btn_last)
        right_layout.addLayout(page_layout)

        # 详情面板
        detail_group = QGroupBox("病例详情")
        detail_layout = QVBoxLayout(detail_group)

        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setMaximumHeight(150)
        detail_layout.addWidget(self.detail_text)

        # 操作按钮
        btn_layout = QHBoxLayout()
        self.load_dicom_btn = QPushButton("加载DICOM")
        self.load_dicom_btn.setEnabled(False)
        self.load_dicom_btn.clicked.connect(self._on_load_dicom)

        self.export_btn = QPushButton("导出记录")
        self.export_btn.clicked.connect(self._on_export)

        self.delete_btn = QPushButton("删除记录")
        self.delete_btn.setStyleSheet("color: red;")
        self.delete_btn.clicked.connect(self._on_delete)

        btn_layout.addWidget(self.load_dicom_btn)
        btn_layout.addWidget(self.export_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.delete_btn)
        detail_layout.addLayout(btn_layout)

        right_layout.addWidget(detail_group)
        main_layout.addWidget(right_panel, 1)

    def _connect_signals(self):
        """连接内部分页按钮信号"""
        self.btn_first.clicked.connect(lambda: self._change_page(1))
        self.btn_prev.clicked.connect(lambda: self._change_page(self.current_page - 1))
        self.btn_next.clicked.connect(lambda: self._change_page(self.current_page + 1))
        self.btn_last.clicked.connect(lambda: self._change_page(self._get_total_pages()))

    def _connect_app_signals(self):
        """[新增] 连接应用级信号，实现自动刷新"""
        app_manager = self.main_win.app_manager
        app_manager.case_saved.connect(self._on_case_saved)

    def _on_case_saved(self):
        """[新增] 收到新病例保存信号"""
        if self.isVisible():
            # 对话框可见时，立即刷新
            self._pending_refresh = False
            self.status_bar.setText("")
            self._execute_query()
        else:
            # 对话框不可见时，标记待刷新
            self._pending_refresh = True

    def showEvent(self, event):
        """[新增] 对话框显示时检查是否需要刷新"""
        super().showEvent(event)
        if self._pending_refresh:
            self._pending_refresh = False
            self.status_bar.setText("")
            self._execute_query()
        else:
            self._execute_query()  # 首次打开也刷新

    def _get_filter_params(self):
        """获取当前筛选参数"""
        start_date = self.start_date_edit.date().toString("yyyy-MM-dd")
        end_date = self.end_date_edit.date().toString("yyyy-MM-dd")

        # 部位
        body_part_map = {0: None, 1: 'HEAD', 2: 'CHEST'}
        body_part = body_part_map.get(self.body_part_group.checkedId())

        # 质控结果
        qc_status_map = {
            0: None,  # 全部
            1: 'passed',  # 通过
            2: 'rejected',  # 拒绝
            3: 'failed',  # 失败
        }
        qc_status = qc_status_map.get(self.qc_result_group.checkedId())

        return {
            'start_date': start_date,
            'end_date': end_date,
            'body_part': body_part,
            'qc_status': qc_status,
        }

    def refresh_data(self):
        """刷新数据（默认查询）"""
        self.current_page = 1
        self._execute_query()

    def _on_query(self):
        """查询按钮点击"""
        self.current_page = 1
        self._execute_query()

    def _on_reset(self):
        """重置按钮点击"""
        self.start_date_edit.setDate(QDate.currentDate().addDays(-7))
        self.end_date_edit.setDate(QDate.currentDate())
        self.radio_all.setChecked(True)
        self.radio_qc_all.setChecked(True)
        self.current_page = 1
        self._execute_query()

    def _execute_query(self):
        """执行查询并更新界面"""
        params = self._get_filter_params()
        db = self.main_win.app_manager.history_manager

        try:
            # 查询分页数据
            records, total = db.query_cases_paginated(
                start_date=params['start_date'],
                end_date=params['end_date'],
                body_part=params['body_part'],
                page=self.current_page,
                page_size=self.page_size
            )

            # 按 qc_status 筛选
            qc_status = params.get('qc_status')
            if qc_status:
                records = [r for r in records if r.get('qc_status') == qc_status]
                total = len(records)

            self.total_records = total

            # 更新统计摘要
            stats = db.get_stats_summary(
                start_date=params['start_date'],
                end_date=params['end_date']
            )
            self.stats_label.setText(
                f"总例数: {stats['total_cases']}\n"
                f"通过: {stats['passed_cases']}\n"
                f"拒绝: {stats['failed_cases']}"
            )

            # 更新表格
            self._update_table(records)
            self._update_pagination()

        except Exception as e:
            logging.error(f"[DatabaseDialog] 查询失败: {e}")
            QMessageBox.warning(self, "查询失败", str(e))

    def _update_table(self, records: List[Dict]):
        """更新病例列表表格"""
        self.table.setRowCount(0)

        for rec in records:
            row = self.table.rowCount()
            self.table.insertRow(row)

            # 患者姓名
            name = rec.get('patient_name', 'Unknown')
            self.table.setItem(row, 0, QTableWidgetItem(name))

            # 检查时间（格式化）
            ts = rec.get('check_timestamp', '')
            if ts:
                try:
                    dt = datetime.fromisoformat(ts)
                    time_str = dt.strftime("%m-%d %H:%M")
                except:
                    time_str = ts[:16]
            else:
                time_str = 'N/A'
            self.table.setItem(row, 1, QTableWidgetItem(time_str))

            # 部位（使用映射）
            body = rec.get('body_part', 'UNKNOWN')
            display_body = self.BODY_PART_MAP.get(body, body)
            self.table.setItem(row, 2, QTableWidgetItem(display_body))

            # 结果（使用 qc_status）
            status = rec.get('qc_status', 'unknown')
            text, color = self.STATUS_DISPLAY.get(status, ('❓ 未知', '#6c757d'))
            result_item = QTableWidgetItem(text)
            result_item.setForeground(QColor(color))
            self.table.setItem(row, 3, result_item)

            # 设备
            device = rec.get('device_id', 'UNKNOWN')
            self.table.setItem(row, 4, QTableWidgetItem(device))

            # 绑定完整数据
            self.table.item(row, 0).setData(Qt.UserRole, rec)

    def _update_pagination(self):
        """更新分页控件状态"""
        total_pages = self._get_total_pages()
        start = (self.current_page - 1) * self.page_size + 1
        end = min(self.current_page * self.page_size, self.total_records)

        self.page_label.setText(f"第 {start}-{end} 条 / 共 {self.total_records} 条")

        self.btn_first.setEnabled(self.current_page > 1)
        self.btn_prev.setEnabled(self.current_page > 1)
        self.btn_next.setEnabled(self.current_page < total_pages)
        self.btn_last.setEnabled(self.current_page < total_pages)

    def _get_total_pages(self):
        """获取总页数"""
        return max(1, (self.total_records + self.page_size - 1) // self.page_size)

    def _change_page(self, page: int):
        """切换页面"""
        total_pages = self._get_total_pages()
        if page < 1 or page > total_pages:
            return
        self.current_page = page
        self._execute_query()

    def _on_row_selected(self, row, column):
        """点击表格行，显示详情"""
        item = self.table.item(row, 0)
        if not item:
            return

        rec = item.data(Qt.UserRole)
        self.current_record = rec

        # 更新详情文本
        details = self._format_details(rec)
        self.detail_text.setHtml(details)

        # 启用加载按钮
        self.load_dicom_btn.setEnabled(True)

    def _format_details(self, rec: Dict) -> str:
        """格式化病例详情为HTML"""
        lines = []
        lines.append(f"<b>患者姓名:</b> {rec.get('patient_name', 'Unknown')}<br>")
        lines.append(f"<b>患者ID:</b> {rec.get('patient_id', 'N/A')}<br>")
        lines.append(f"<b>检查时间:</b> {rec.get('check_timestamp', 'N/A')[:19]}<br>")
        lines.append(
            f"<b>检查部位:</b> {self.BODY_PART_MAP.get(rec.get('body_part', 'UNKNOWN'), rec.get('body_part', 'UNKNOWN'))}<br>")
        lines.append(f"<b>设备:</b> {rec.get('device_id', 'UNKNOWN')}<br>")
        lines.append(f"<b>分院:</b> {rec.get('branch_name', 'UNKNOWN')}<br>")

        status = rec.get('qc_status', 'unknown')
        display_text, color = self.STATUS_DISPLAY.get(status, ('❓ 未知', '#6c757d'))
        lines.append(f"<b>质控结果:</b> <span style='color:{color}'>{display_text}</span><br>")

        results = rec.get('results', {})
        if results:
            lines.append("<br><b>详细结果:</b><br>")
            for task_name, result in results.items():
                if not isinstance(result, dict):
                    continue

                display_task = self.TASK_LABEL_MAP.get(task_name, task_name)
                task_status = result.get('status')
                label = result.get('label', '未知')
                confidence = result.get('confidence')
                code = result.get('code')

                if task_status == 'PASS':
                    icon, result_color, display_result = "✅", "green", "正常"
                elif task_status == 'FAIL':
                    icon, result_color, display_result = "❌", "red", label
                else:
                    icon, result_color, display_result = "❓", "#6c757d", "未知"

                lines.append(
                    f"  {icon} <b>{display_task}:</b> <span style='color:{result_color}'>{display_result}</span>")

                if code == 'METAL_ARTIFACT':
                    ratio = result.get('high_density_ratio')
                    if ratio is not None:
                        lines.append(f" (占比: {float(ratio) * 100:.2f}%)")
                    else:
                        lines.append(" (占比: —)")
                elif confidence is not None:
                    lines.append(f" (概率: {float(confidence) * 100:.1f}%)")
                else:
                    lines.append(" (概率: —)")

                lines.append("<br>")

        return "".join(lines)

    def _on_load_dicom(self):
        """加载选中病例的DICOM"""
        if not hasattr(self, 'current_record'):
            return

        study_uid = self.current_record.get('study_uid')
        if study_uid:
            self.main_win.load_history_case(study_uid)

    def _on_export(self):
        """导出当前筛选结果"""
        params = self._get_filter_params()
        db = self.main_win.app_manager.history_manager

        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出记录", "qc_records.json", "JSON (*.json)"
        )

        if not file_path:
            return

        try:
            records, _ = db.query_cases_paginated(
                start_date=params['start_date'],
                end_date=params['end_date'],
                body_part=params['body_part'],
                page=1,
                page_size=999999
            )

            # 同样应用 qc_status 筛选
            qc_status = params.get('qc_status')
            if qc_status:
                records = [r for r in records if r.get('qc_status') == qc_status]

            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(records, f, ensure_ascii=False, indent=2)

            QMessageBox.information(self, "导出成功", f"已导出 {len(records)} 条记录")

        except Exception as e:
            QMessageBox.warning(self, "导出失败", str(e))

    def _on_delete(self):
        """删除选中记录"""
        if not hasattr(self, 'current_record'):
            QMessageBox.warning(self, "提示", "请先选择一条记录")
            return

        study_uid = self.current_record.get('study_uid')
        patient_name = self.current_record.get('patient_name', 'Unknown')

        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除患者 [{patient_name}] 的记录吗？\n此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            db = self.main_win.app_manager.history_manager
            if db.delete_case(study_uid):
                QMessageBox.information(self, "删除成功", "记录已删除")
                self._execute_query()
                self.detail_text.clear()
                self.load_dicom_btn.setEnabled(False)
            else:
                QMessageBox.warning(self, "删除失败", "请查看日志")

    def closeEvent(self, event):
        """关闭时清理"""
        # 断开信号，避免内存泄漏
        try:
            app_manager = self.main_win.app_manager
            app_manager.case_saved.disconnect(self._on_case_saved)
        except (TypeError, RuntimeError):
            pass  # 信号未连接或已断开
        event.accept()


