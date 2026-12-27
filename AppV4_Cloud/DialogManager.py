# AppV4_Cloud/DialogManager.py
"""
管理系统级对话框（评估、加载、设置）
"""
import logging
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QPushButton, QHBoxLayout,
    QProgressDialog, QInputDialog, QMessageBox, QFileDialog,
    QFormLayout, QLineEdit, QDialogButtonBox
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut, QApplication
from StyleManager import *


class DialogManager(QObject):
    """管理所有对话框"""

    eval_confirmed = pyqtSignal()  # 评估确认信号

    def __init__(self, parent=None):
        super().__init__(parent)  # 调用 QObject 的初始化
        self.parent = parent
        self._eval_dialog_active = False
        self._eval_progress_dialog = None
        self._loading = None
        self._silent_mode = False  # [新增] 静默模式标志

    # [新增] 静默模式控制
    def set_silent_mode(self, enabled: bool):
        """设置静默模式"""
        self._silent_mode = enabled
        logging.info(f"[DialogManager] 静默模式已{'开启' if enabled else '关闭'}")

    def _should_show_ui(self) -> bool:
        """判断是否应该显示UI"""
        return not self._silent_mode

    def show_eval_dialog(self):
        """展示评估确认对话框"""
        if not self._should_show_ui():  # [修改]
            logging.info("[DialogManager-show_eval_dialog] 静默模式：跳过评估确认对话框")
            # 静默模式下自动确认
            self.eval_confirmed.emit()
            return

        if self._eval_dialog_active:
            logging.warning("[DialogManager-show_eval_dialog] 对话框已在激活状态，跳过")
            return

        self._eval_dialog_active = True
        logging.info("[DialogManager-show_eval_dialog] ====== 开始弹出评估对话框 ======")

        dialog = QDialog(self.parent)
        dialog.setWindowTitle("模型已就绪")
        dialog.setModal(True)
        dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowStaysOnTopHint)

        layout = QVBoxLayout(dialog)
        label = QLabel("模型已就绪，确认数据传输完毕后，请按空格键或点击'开始评估'按钮进行评估")
        layout.addWidget(label)

        button_layout = QHBoxLayout()
        start_button = QPushButton("开始评估")
        cancel_button = QPushButton("取消")
        button_layout.addWidget(start_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        start_shortcut = QShortcut(QKeySequence("Space"), dialog)

        def handle_eval_action(start_evaluation=True):
            """处理评估动作"""
            logging.info(f"[DialogManager-handle_eval_action] 用户操作: {'开始评估' if start_evaluation else '取消'}, handled={getattr(dialog, '_action_handled', False)}")
            if hasattr(dialog, '_action_handled') and dialog._action_handled:
                logging.warning("[DialogManager-handle_eval_action] 已被处理过，忽略")
                return

            dialog._action_handled = True
            start_button.setEnabled(False)
            cancel_button.setEnabled(False)
            start_button.setText("评估中...")

            QTimer.singleShot(300, lambda: close_and_start(start_evaluation))

        def close_and_start(start_evaluation):
            dialog.accept()
            self._eval_dialog_active = False
            if start_evaluation:
                logging.info("[DialogManager-close_and_start] 发射 eval_confirmed 信号")
                self.eval_confirmed.emit()
            else:
                logging.info("[DialogManager-close_and_start] 用户取消，不发射信号")

        start_button.clicked.connect(lambda: handle_eval_action(True))
        cancel_button.clicked.connect(lambda: handle_eval_action(False))
        start_shortcut.activated.connect(lambda: handle_eval_action(True))

        dialog.finished.connect(lambda: setattr(self, '_eval_dialog_active', False))
        logging.info("[DialogManager-show_eval_dialog] 对话框已构建，准备 exec_()")
        result = dialog.exec_()
        logging.info(f"[DialogManager-show_eval_dialog] 对话框关闭，返回码: {result}")

    def show_evaluation_progress(self):
        """显示评估进度对话框"""
        if not self._should_show_ui():  # [修改]
            logging.info("[DialogManager-show_evaluation_progress] 静默模式：跳过进度对话框")
            return

        self._safe_close_progress_dialog()

        self._eval_progress_dialog = QProgressDialog("正在运行模型评估...", "取消", 0, 100, self.parent)
        self._eval_progress_dialog.setWindowTitle("评估中")
        self._eval_progress_dialog.setWindowModality(Qt.ApplicationModal)
        self._eval_progress_dialog.setAutoClose(False)  # [修改] 关闭自动关闭
        self._eval_progress_dialog.setAutoReset(False)  # [新增] 关闭自动重置
        self._eval_progress_dialog.setMinimumWidth(400)
        self._eval_progress_dialog.setMinimumHeight(120)

        # 设置样式
        self._eval_progress_dialog.setStyleSheet(eval_progress_dialog_style())

        # 连接取消按钮 - 只在用户点击时触发
        self._eval_progress_dialog.canceled.connect(self._on_progress_cancelled)

        self._eval_progress_dialog.show()
        QApplication.processEvents()  # 强制立即显示

    def update_eval_progress(self, progress_value, status_text=None):
        """更新评估进度"""
        # [新增] 线程安全检查：如果不在主线程，忽略
        from PyQt5.QtCore import QThread
        if QThread.currentThread() != QApplication.instance().thread():
            logging.warning("[DialogManager-update_eval_progress] 从非主线程调用，忽略")
            return

        if self._eval_progress_dialog is None:
            return

        self._eval_progress_dialog.setValue(progress_value)

        if status_text:
            self._eval_progress_dialog.setLabelText(
                f"正在运行模型评估...\n{status_text} ({progress_value}%)")

        # [建议移除] processEvents 在 QueuedConnection 下不必要，且可能导致重入问题
        # 如果进度条更新不及时，可保留但加上条件判断
        # QApplication.processEvents()

    def set_evaluation_progress_finished(self):
        """设置评估完成状态 """
        if self._eval_progress_dialog is None:
            return

        # [新增] 断开取消信号，避免正常关闭时触发取消回调
        try:
            self._eval_progress_dialog.canceled.disconnect(self._on_progress_cancelled)
        except (TypeError, RuntimeError):
            pass  # 信号未连接或已断开

        self._eval_progress_dialog.setValue(100)
        self._eval_progress_dialog.setLabelText("评估完成！")

        # 延迟关闭进度对话框
        QTimer.singleShot(800, self._safe_close_progress_dialog)

    def close_evaluation_progress(self):
        """关闭评估进度对话框"""
        self._safe_close_progress_dialog()

    def _on_progress_cancelled(self):
        """处理进度对话框取消 - 仅用户手动点击取消时触发"""
        logging.info("[DialogManager] 用户取消了评估过程")
        self._safe_close_progress_dialog()

    def _safe_close_progress_dialog(self):
        """安全关闭进度对话框"""
        if self._eval_progress_dialog:
            try:
                self._eval_progress_dialog.close()
            except Exception as e:
                logging.error(f"[DialogManager] 关闭进度对话框失败: {e}")
            finally:
                self._eval_progress_dialog = None

    def show_scan_interval_dialog(self, current_value):
        """显示扫描间隔设置对话框"""
        if not self._should_show_ui():  # [修改]
            logging.info("[DialogManager] 静默模式：跳过扫描间隔设置对话框")
            return current_value, False  # 返回原值，表示未修改

        new_val, ok = QInputDialog.getInt(
            self.parent,
            "扫描间隔设置",
            "请根据数据传输耗时，设置扫描间隔（秒）：",
            value=current_value,
            min=1,
            max=300,
            step=1,
        )
        return new_val, ok

    def show_window_level_dialog(self, current_ww, current_wl):
        """显示窗宽窗位设置对话框"""
        if not self._should_show_ui():  # [修改]
            logging.info("[DialogManager] 静默模式：跳过窗宽窗位设置对话框")
            return None, None

        dialog = QDialog(self.parent)
        dialog.setWindowTitle("窗宽窗位设置")
        dialog.resize(300, 200)

        layout = QVBoxLayout(dialog)

        # 表单
        form = QFormLayout()
        ww_edit = QLineEdit(str(current_ww))
        wc_edit = QLineEdit(str(current_wl))
        form.addRow("窗宽(WW):", ww_edit)
        form.addRow("窗位(WL):", wc_edit)
        layout.addLayout(form)

        # 预设按钮
        presets = [("软组织", 350, 50),
                   ("骨骼", 1500, 300),
                   ("肺部", 1500, -600),
                   ("脑部", 100, 40)]
        preset_layout = QHBoxLayout()
        for name, w, c in presets:
            btn = QPushButton(name)
            btn.clicked.connect(lambda _, w=w, c=c: (ww_edit.setText(str(w)),
                                                     wc_edit.setText(str(c))))
            preset_layout.addWidget(btn)
        layout.addLayout(preset_layout)

        # 确定/取消
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dialog.accept)
        btns.rejected.connect(dialog.reject)
        layout.addWidget(btns)

        if dialog.exec_() == QDialog.Accepted:
            try:
                return int(ww_edit.text()), int(wc_edit.text())
            except ValueError:
                QMessageBox.warning(self.parent, "错误", "请输入整数！")

        return None, None

    def show_loading_dialog(self, message="正在加载..."):
        """显示加载对话框"""
        if not self._should_show_ui():  # [修改]
            logging.info(f"[DialogManager] 静默模式：跳过加载对话框 [{message}]")
            return

        self._safe_close_loading_dialog()

        self._loading = QProgressDialog(message, None, 0, 0, self.parent)
        self._loading.setWindowModality(Qt.ApplicationModal)
        self._loading.setCancelButton(None)  # 不让用户取消
        self._loading.setAutoClose(False)
        self._loading.show()

    def close_loading_dialog(self):
        """关闭加载对话框"""
        if self._loading:
            try:
                self._loading.close()
            except Exception as e:
                logging.error(f"[DialogManager] 关闭加载对话框失败: {e}")
            finally:
                self._loading = None

    def _safe_close_loading_dialog(self):
        """安全关闭加载对话框"""
        if self._loading:
            try:
                self._loading.close()
            except:
                pass
            self._loading = None

    def show_message_box(self, title, message, icon=QMessageBox.Information):
        """显示消息框"""
        if not self._should_show_ui():  # [修改]
            logging.info(f"[DialogManager] 静默模式：跳过消息框 [{title}] {message}")
            return QMessageBox.Ok  # 返回默认值，避免调用方异常

        msg_box = QMessageBox(self.parent)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setIcon(icon)
        msg_box.setStandardButtons(QMessageBox.Ok)
        return msg_box.exec_()

    def show_question_box(self, title, message):
        """显示询问框"""
        if not self._should_show_ui():  # [修改]
            logging.info(f"[DialogManager] 静默模式：跳过询问框 [{title}] {message}")
            return QMessageBox.Yes  # 静默模式下默认"是"

        msg_box = QMessageBox(self.parent)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setIcon(QMessageBox.Question)
        msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        return msg_box.exec_()

    def show_error_box(self, title, message):
        """显示错误框"""
        if not self._should_show_ui():  # [修改]
            logging.error(f"[DialogManager] 静默模式：记录错误 [{title}] {message}")
            return QMessageBox.Ok

        msg_box = QMessageBox(self.parent)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setStandardButtons(QMessageBox.Ok)
        return msg_box.exec_()

    def show_warning_box(self, title, message):
        """显示警告框"""
        if not self._should_show_ui():  # [修改]
            logging.warning(f"[DialogManager] 静默模式：记录警告 [{title}] {message}")
            return QMessageBox.Ok

        msg_box = QMessageBox(self.parent)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setIcon(QMessageBox.Warning)
        msg_box.setStandardButtons(QMessageBox.Ok)
        return msg_box.exec_()