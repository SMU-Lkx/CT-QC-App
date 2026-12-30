# AppV4_Cloud/UIManager.py
import logging
from UI_main import DICOMViewer


class UIManager:
    """UI管理器"""

    def __init__(self, app_manager):
        self.app_manager = app_manager
        self.ui_window = None
        self.logger = logging.getLogger('UIManager')
        self._ui_window_closed = True

    def create_window(self, issue_key=None):
        """创建窗口"""
        if self.ui_window is not None:
            try:
                if hasattr(self.ui_window, 'shutdown'):
                    self.ui_window.shutdown()
                else:
                    self.ui_window.close()
                self.ui_window.deleteLater()
            except:
                pass

        self.ui_window = DICOMViewer(
            thread=None,
            data_manager=self.app_manager.data_manager,
            series_watcher=self.app_manager.series_watcher,
            app_manager=self.app_manager,  # 传入 app_manager
            issue_key=issue_key
        )
        self.ui_window.window_closed.connect(self._on_window_closed)
        self._ui_window_closed = False

    def _on_window_closed(self):
        self._ui_window_closed = True

    def should_use_slide_window(self):
        return self.ui_window is None or self._ui_window_closed

    # def is_window_valid(self):
    #     return self.ui_window is not None and not self._ui_window_closed

    def show_ui(self):
        """显示UI主界面"""
        self.logger.info('[UIManager-show_ui] 从托盘打开UI主界面...')

        # 确保窗口存在（单例模式）
        self.ensure_window_exists()

        if self.ui_window:
            if self.ui_window.isMinimized():
                self.ui_window.showNormal()
            self.ui_window.showMaximized()
            self.ui_window.activateWindow()
            self.ui_window.raise_()

            # 如果是占位数据，提示用户
            if self._is_placeholder_data():
                self.ui_window.status_bar.showMessage("等待加载数据...")

    def open_ui(self, issue_key=None):
        """打开UI主界面（复用现有实例）"""
        self.logger.info(f'[UIManager-open_ui] 打开UI界面，触发来源：{issue_key}...')

        # 确保窗口存在（单例模式）
        self.ensure_window_exists()

        if not self.ui_window:
            self.logger.error('[UIManager-open_ui] 无法创建或找到UI窗口')
            return None

        # 如果有问题键，跳转到对应问题
        if issue_key and hasattr(self.ui_window, 'handle_issue_click'):
            self.logger.info(f'[UIManager-open_ui] 跳转到问题: {issue_key}')
            self.ui_window.handle_issue_click(issue_key)

        # 显示窗口
        self.ui_window.showMaximized()
        self.ui_window.activateWindow()
        self.ui_window.raise_()

        return self.ui_window

    def ensure_window_exists(self):
        """确保窗口存在（单例模式）"""
        if self.ui_window is None:
            self.logger.info('[UIManager] 创建DICOMViewer实例...')

            # 创建窗口，使用共享DataManager
            self.ui_window = DICOMViewer(
                thread=None,
                data_manager=self.app_manager.data_manager,  # 共享DataManager
                series_watcher=self.app_manager.series_watcher,
                app_manager=self.app_manager,
                issue_key=None
            )
            self.logger.info('[UIManager] DICOMViewer实例创建完成')
        else:
            self.logger.debug('[UIManager] 窗口已存在，不重复创建')

    def _is_placeholder_data(self):
        """检查是否是占位数据"""
        if not self.ui_window or not hasattr(self.ui_window, 'data_manager'):
            return True

        try:
            # 检查数据形状是否为占位数据
            if hasattr(self.ui_window.data_manager, 'data'):
                data = self.ui_window.data_manager.data
                if data is not None and data.shape == (1, 512, 512):
                    return True
        except:
            pass

        return False

    def update_window_with_results(self, results):
        """用模型结果更新UI窗口"""
        if self.ui_window is None:
            self.logger.warning('[UIManager] UI窗口不存在，无法更新结果')
            return

        self.logger.info('[UIManager] 更新UI窗口的预测结果...')

        # 窗口应该通过DataManager的信号自动更新
        # 我们只需要确保窗口显示出来
        self.show_ui()

    def close_window(self):
        """关闭UI窗口"""
        if self.ui_window:
            self.logger.info('[UIManager] 关闭UI窗口...')
            if hasattr(self.ui_window, 'shutdown'):
                self.ui_window.shutdown()
            else:
                self.ui_window.close()
            self.ui_window.deleteLater()
            self.ui_window = None

    def is_window_visible(self):
        """检查窗口是否可见"""
        return self.ui_window is not None and self.ui_window.isVisible()

    def bring_to_front(self):
        """将窗口提到最前面"""
        if self.ui_window:
            self.ui_window.showMaximized()
            self.ui_window.activateWindow()
            self.ui_window.raise_()
