# coding=utf-8
# AppV3_Xinyi/TrayManager.py
from PyQt5.QtWidgets import QSystemTrayIcon, QMenu, QAction
from PyQt5.QtGui import QIcon
import logging, os


class TrayManager:
    """系统托盘管理器"""

    def __init__(self, app_manager, resource_path_func):
        self.app_manager = app_manager
        self.resource_path = resource_path_func
        self.tray_icon = QSystemTrayIcon(self.app_manager)
        self.logger = logging.getLogger('TrayManager')

    def setup_tray_icon(self):
        """设置系统托盘图标"""
        icon_path = self.resource_path("logo.ico")
        self.logger.info(f"[TrayManager-setup_tray_icon] 尝试加载托盘图标: {icon_path}")

        if not os.path.exists(icon_path):
            self.logger.error("[TrayManager-setup_tray_icon] 图标文件不存在！使用默认系统图标")
            icon = QIcon.fromTheme("system")
        else:
            icon = QIcon(icon_path)

        self.tray_icon.setIcon(icon)
        self.tray_icon.setToolTip("CT图像质控")
        self.tray_icon.activated.connect(self.app_manager.on_tray_icon_activated)

        # 创建托盘菜单
        tray_menu = QMenu()

        # 打开主界面
        open_action = QAction("打开", self.app_manager)
        open_action.triggered.connect(self.app_manager.show_ui)
        tray_menu.addAction(open_action)

        # 设置
        settings_action = QAction("设置", self.app_manager)
        settings_action.triggered.connect(self.app_manager.open_settings)
        tray_menu.addAction(settings_action)

        # 退出应用程序
        quit_action = QAction("退出", self.app_manager)
        quit_action.triggered.connect(self.app_manager.quit_app)
        tray_menu.addAction(quit_action)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.show()
        self.tray_icon.setVisible(True)

        self.logger.info("托盘图标设置完成")

    def show_notification(self, title, message, duration=5000):
        """显示通知"""
        self.tray_icon.showMessage(title, message, QSystemTrayIcon.Information, duration)

    def hide(self):
        """隐藏托盘图标"""
        self.tray_icon.setVisible(False)