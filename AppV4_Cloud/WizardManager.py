# coding=utf-8
# AppV3_Xinyi/WizardManager.py
import logging, os
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QIntValidator


class WizardManager:
    """向导管理器"""

    def __init__(self, app_manager):
        self.app_manager = app_manager
        self.logger = logging.getLogger('WizardManager')

    def first_run_wizard(self):
        """显示首次运行向导"""
        self.logger.info("[WizardManager-first_run_wizard] 首次运行，显示设置向导")

        dialog = QDialog(self.app_manager)
        dialog.setWindowTitle("首次运行设置")
        dialog.setFixedSize(600, 450)

        layout = QVBoxLayout()

        # 创建滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)

        # 1. 基本设置
        basic_group = QGroupBox("基本设置")
        basic_layout = QVBoxLayout()

        basic_layout.addWidget(QLabel("请选择要监控的 CT 数据目录:"))
        dir_layout = QHBoxLayout()
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText("请选择待监控目录...")
        dir_layout.addWidget(self.dir_edit)

        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self.browse_directory)
        dir_layout.addWidget(browse_btn)

        basic_layout.addLayout(dir_layout)
        basic_group.setLayout(basic_layout)
        scroll_layout.addWidget(basic_group)

        # 2. DICOM SCP设置
        scp_group = QGroupBox("DICOM接收服务设置")
        scp_layout = QVBoxLayout()

        # 启用SCP
        self.scp_enabled = QCheckBox("启用DICOM接收服务(SCP)")
        self.scp_enabled.setChecked(True)
        self.scp_enabled.stateChanged.connect(self.on_wizard_scp_enabled_changed)
        scp_layout.addWidget(self.scp_enabled)

        # AE Title
        scp_layout.addWidget(QLabel("AE Title:"))
        self.ae_title_edit = QLineEdit("CONQUESTSRV1")
        scp_layout.addWidget(self.ae_title_edit)

        # 端口
        scp_layout.addWidget(QLabel("监听端口:"))
        self.port_edit = QLineEdit("5678")
        self.port_edit.setValidator(QIntValidator(1024, 65535))
        scp_layout.addWidget(self.port_edit)

        scp_group.setLayout(scp_layout)
        scroll_layout.addWidget(scp_group)

        # 添加弹性空间
        scroll_layout.addStretch()

        # 设置滚动区域
        scroll_area.setWidget(scroll_widget)
        layout.addWidget(scroll_area)

        # 保存按钮
        save_btn = QPushButton("保存并启动")
        save_btn.clicked.connect(lambda: self.save_wizard_settings(dialog))
        layout.addWidget(save_btn)

        dialog.setLayout(layout)

        # 初始状态设置
        self.on_wizard_scp_enabled_changed(True)

        dialog.exec_()

    def browse_directory(self):
        """浏览目录"""
        directory = QFileDialog.getExistingDirectory(
            self.app_manager,
            "选择扫描目录",
            os.path.expanduser("~")
        )

        if directory:
            self.dir_edit.setText(directory)

    def on_wizard_scp_enabled_changed(self, enabled):
        """向导中SCP启用状态改变"""
        is_enabled = bool(enabled)
        self.ae_title_edit.setEnabled(is_enabled)
        self.port_edit.setEnabled(is_enabled)

    def save_wizard_settings(self, dialog):
        """保存向导设置"""
        scan_dir = self.dir_edit.text()

        if not scan_dir:
            QMessageBox.warning(self.app_manager, "警告", "请选择扫描目录")
            return

        if not os.path.exists(scan_dir):
            reply = QMessageBox.question(
                self.app_manager,
                "目录不存在",
                f"目录 '{scan_dir}' 不存在，是否创建?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                try:
                    os.makedirs(scan_dir, exist_ok=True)
                except Exception as e:
                    QMessageBox.critical(self.app_manager, "错误", f"无法创建目录: {str(e)}")
                    return
            else:
                return

        # SCP设置
        scp_enabled = self.scp_enabled.isChecked()
        ae_title = self.ae_title_edit.text().strip()
        port = self.port_edit.text().strip()

        # 验证端口
        if scp_enabled:
            if not port.isdigit() or not (1024 <= int(port) <= 65535):
                QMessageBox.warning(self.app_manager, "警告", "端口号必须在1024-65535之间")
                return
            if not ae_title:
                QMessageBox.warning(self.app_manager, "警告", "请输入AE Title")
                return

        # 保存配置
        self.app_manager.config_manager.config.set('Settings', 'scan_dir', scan_dir)
        self.app_manager.config_manager.config.set('DICOM_SCP', 'enabled', 'true' if scp_enabled else 'false')
        self.app_manager.config_manager.config.set('DICOM_SCP', 'ae_title', ae_title)
        self.app_manager.config_manager.config.set('DICOM_SCP', 'port', port)

        self.app_manager.config_manager.save_config()

        # 重新初始化
        self.app_manager.scan_dir = scan_dir

        if hasattr(self.app_manager, 'scp_manager') and self.app_manager.scp_manager:
            self.app_manager.scp_manager.restart()

        # 更新后台任务
        if hasattr(self.app_manager, 'series_watcher'):
            self.app_manager.series_watcher.update_scan_dir(scan_dir)

        dialog.accept()