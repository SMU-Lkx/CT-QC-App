# AppV4_Cloud/aorta_progress_window.py
# -*- coding: utf-8 -*-
"""
主动脉后台分析阶段进度浮窗。

用于非静默模式下显示后台自动任务/手动提交后台任务的：
- 病例信息
- 当前阶段（排队/读取DICOM/预处理/推理/分类/入库）
- 分割进度条（窗口 cur/tot，不确定阶段显示忙碌态）
- 状态文本（队列剩余等）

分析完成/失败后由 AortaResultHandler 弹出结果滑窗时关闭本浮窗。
"""
import logging

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QLabel, QProgressBar,
                             QApplication, QFrame)


class AortaProgressWindow(QWidget):
    """主动脉后台分析进度浮窗（非模态、不抢焦点）"""

    def __init__(self, info=None, app_manager=None):
        super().__init__()
        self.logger = logging.getLogger('AortaProgressWindow')
        self.app_manager = app_manager
        self.info = dict(info or {})

        if app_manager is not None:
            app_manager.aorta_progress_window = self

        self.setWindowTitle("主动脉后台分析进度")
        self.setWindowFlags(
            Qt.Tool | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet("""
            AortaProgressWindow {
                background-color: rgba(240, 248, 255, 235);
                border: 3pt solid #1E90FF;
                border-radius: 12pt;
            }
            QLabel {
                background: transparent;
                border: none;
                color: #16324f;
                font-size: 10pt;
                font-weight: bold;
            }
            QProgressBar {
                border: 1px solid #1E90FF;
                border-radius: 6px;
                background: #ffffff;
                text-align: center;
                color: #16324f;
                height: 20px;
            }
            QProgressBar::chunk {
                background-color: #1E90FF;
                border-radius: 5px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        title = QLabel("主动脉后台分析", self)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "color: #0d47a1; font-size: 12pt; font-weight: bold;"
            "background: transparent; border: none;"
        )
        layout.addWidget(title)

        case_text = self._format_case_text()
        if case_text:
            self.case_label = QLabel(case_text, self)
            self.case_label.setWordWrap(True)
            layout.addWidget(self.case_label)

        self.stage_label = QLabel("准备中...", self)
        self.stage_label.setWordWrap(True)
        layout.addWidget(self.stage_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.setFixedWidth(440)
        self._position_bottom_right()

    def _format_case_text(self):
        parts = []
        folder = self.info.get('folder_name')
        patient_id = self.info.get('patient_id')
        study_uid = self.info.get('study_uid')
        if folder:
            parts.append(f"病例：{folder}")
        if patient_id and patient_id not in ('N/A', 'UNKNOWN'):
            parts.append(f"患者ID：{patient_id}")
        if study_uid:
            parts.append(f"StudyUID：{str(study_uid)[:40]}")
        return "  |  ".join(parts)

    def _position_bottom_right(self):
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        h = max(self.sizeHint().height(), 160)
        x = geo.width() - self.width() - 20
        y = geo.height() - h - 40
        if x < 0:
            x = 0
        if y < 0:
            y = 0
        self.setGeometry(int(x), int(y), int(self.width()), int(h))

    def set_case_info(self, info):
        """补充/更新病例信息（study_uid 等在进度信号中才拿到时使用）"""
        if not isinstance(info, dict):
            return
        changed = False
        for k, v in info.items():
            if v and not self.info.get(k):
                self.info[k] = v
                changed = True
        if changed and hasattr(self, 'case_label'):
            self.case_label.setText(self._format_case_text())
            self._reposition()

    def update_status(self, message: str):
        """更新状态文本（排队/分析中/队列剩余等）"""
        if not message:
            return
        self.status_label.setText(str(message))
        self._reposition()

    def update_progress(self, cur, tot, msg=None):
        """更新阶段文本与进度条"""
        if msg:
            self.stage_label.setText(str(msg))
        try:
            cur = int(cur)
            tot = int(tot)
        except (TypeError, ValueError):
            cur, tot = 0, 1

        if tot <= 1:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(str(msg) if msg else "")
            self.progress_bar.setTextVisible(False)
        else:
            self.progress_bar.setTextVisible(True)
            self.progress_bar.setRange(0, tot)
            self.progress_bar.setValue(max(0, min(cur, tot)))
            self.progress_bar.setFormat(f"{cur}/{tot} (%p%)")

    def _reposition(self):
        self.adjustSize()
        self._position_bottom_right()

    def close_safely(self):
        try:
            if self.app_manager is not None and getattr(
                    self.app_manager, 'aorta_progress_window', None) is self:
                self.app_manager.aorta_progress_window = None
        except Exception:
            pass
        try:
            self.close()
        except Exception:
            pass

    def closeEvent(self, event):
        if self.app_manager is not None and getattr(
                self.app_manager, 'aorta_progress_window', None) is self:
            self.app_manager.aorta_progress_window = None
        super().closeEvent(event)
