# AppV4_Cloud/aorta_slide_window.py
# -*- coding: utf-8 -*-
"""
主动脉分系统结果滑窗。

用于正常模式下每一例 CHEST 主动脉分析完成（成功/失败）后的提示：
- 标题固定为“主动脉分系统分析结果”，其余内容以三列表格展示（参考质控滑窗）；
- 表格浅蓝/灰色交替行，窗口固定 750x500（按 em 换算，默认 1em≈16px）；
- 底部“我已明白”“查看细节”按钮均分宽度、互不重叠；
- 交互行为（底部滑入、30 秒超时、新窗口覆盖旧窗口）与主系统 SlideWindow 保持一致。
"""
import logging

from PyQt5.QtCore import Qt, QPropertyAnimation, QRect, QTimer
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QSizePolicy, QApplication, QLabel, QTableWidget,
                             QTableWidgetItem, QHeaderView)

from StyleManager import (aorta_slide_window_style, aorta_slide_table_style,
                          aorta_slide_button_style)


class AortaSlideWindow(QWidget):
    """主动脉分析结果滑窗"""

    def __init__(self, info, view_detail_callback=None, app_manager=None):
        super().__init__()
        self.logger = logging.getLogger('AortaSlideWindow')
        self.app_manager = app_manager
        self.info = dict(info or {})
        self.view_detail_callback = view_detail_callback

        if app_manager is not None:
            app_manager.aorta_slide_window = self

        # 设计基准 1em=16px，保证窗口固定为 750x500；样式表内统一使用 em 相对字体
        em = 16

        self.setWindowTitle("主动脉夹层诊断提示")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.setStyleSheet(aorta_slide_window_style())

        root_layout = QVBoxLayout(self)
        margin = int(0.6 * em)
        root_layout.setContentsMargins(margin, margin, margin, margin)
        root_layout.setSpacing(int(0.45 * em))

        title = QLabel("主动脉分系统分析结果", self)
        title.setObjectName("aorta_slide_title")
        title.setAlignment(Qt.AlignCenter)
        root_layout.addWidget(title)

        self.table = self._create_table(em)
        root_layout.addWidget(self.table, 1)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(int(0.8 * em))
        self.btn_confirm = QPushButton("我已明白", self)
        self.btn_confirm.setStyleSheet(aorta_slide_button_style())
        self.btn_confirm.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.btn_confirm.setMinimumHeight(int(2.2 * em))
        self.btn_confirm.clicked.connect(self._on_click_dismiss)

        self.btn_detail = QPushButton("查看细节", self)
        self.btn_detail.setStyleSheet(aorta_slide_button_style())
        self.btn_detail.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.btn_detail.setMinimumHeight(int(2.2 * em))
        self.btn_detail.clicked.connect(self._on_click_detail)

        button_layout.addWidget(self.btn_confirm, 1)
        button_layout.addWidget(self.btn_detail, 1)
        root_layout.addLayout(button_layout)

        self._fill_table(em)

        # 宽度保持 750 基准，高度随表格行数自适应（不再固定窗口尺寸）
        total_width = int(46.875 * em)
        self.layout().activate()
        total_height = max(int(12 * em), self.layout().sizeHint().height())
        self.resize(int(total_width), int(total_height))

        screen = QApplication.primaryScreen()
        available_geometry = screen.availableGeometry()
        self.screen_width = available_geometry.width()
        self.screen_height = available_geometry.height()

        self.start_y = self.screen_height
        self.end_y = int(self.screen_height * 0.93 - total_height)
        if self.end_y < 0:
            self.end_y = 0
        self.end_x = self.start_x = self.screen_width - total_width
        self.setGeometry(int(self.start_x), int(self.start_y),
                         int(total_width), int(total_height))
        self.hide()

        self.animation = QPropertyAnimation(self, b"geometry")
        self.animation.setDuration(500)
        self.animation.setStartValue(
            QRect(int(self.start_x), int(self.start_y), int(total_width), int(total_height))
        )
        self.animation.setEndValue(
            QRect(int(self.end_x), int(self.end_y), int(total_width), int(total_height))
        )

        self.show()
        self.activateWindow()
        self.raise_()
        self.animation.start()

        # 与主系统 SlideWindow 一致：30 秒超时自动关闭
        self._timeout_ms = 30000
        self._timeout_timer = QTimer(self)
        self._timeout_timer.setSingleShot(True)
        self._timeout_timer.timeout.connect(self._on_timeout_close)
        self._timeout_timer.start(self._timeout_ms)

    def _create_table(self, em):
        table = QTableWidget(self)
        table.setObjectName("aorta_slide_table")
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["检查项目", "结果", "概率/(占比)"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setAlternatingRowColors(False)
        table.setWordWrap(False)
        table.setStyleSheet(aorta_slide_table_style())
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setShowGrid(True)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return table

    def _build_rows(self):
        info = self.info
        patient_id = str(info.get('patient_id', 'N/A') or 'N/A')
        folder_name = str(info.get('folder_name', 'N/A') or 'N/A')
        seg_done = bool(info.get('seg_done', False))
        cls_done = bool(info.get('cls_done', False))
        failed = bool(info.get('failed', False))
        manual_seg_only = bool(info.get('manual_seg_only', False))

        row_gray = '#D9D9D9'
        row_blue = '#E8F1FA'

        rows = [
            ("患者ID", patient_id, "-", None, row_gray),
            ("文件夹名", folder_name, "-", None, row_gray),
            ("分割是否完成", "是" if seg_done else "否", "-", None, row_gray),
            ("分类是否完成", "是" if cls_done else "否", "-", None, row_gray),
        ]

        if manual_seg_only:
            rows.append(("说明", "仅完成分割，尚未进行疾病分类诊断，暂未入库", "-", None, row_gray))
            return rows

        if failed:
            rows.extend([
                ("失败阶段", str(info.get('stage', '分析失败') or '分析失败'), "-", None, row_gray),
                ("失败原因", str(info.get('reason', 'Null') or 'Null'), "-", "#c0392b", row_gray),
                ("日志文件", str(info.get('log_path', '') or '-'), "-", None, row_gray),
            ])
            return rows

        if cls_done:
            try:
                predicted = int(info.get('predicted_class', -1))
            except (TypeError, ValueError):
                predicted = -1
            if predicted < 0:
                probs = [float(info.get(k, 0.0) or 0.0)
                         for k in ('prob_class_0', 'prob_class_1', 'prob_class_2')]
                predicted = probs.index(max(probs))
            for label, key, cls_idx, color in (
                ("阴性（class 0）", "prob_class_0", 0, "#1b1b1b"),
                ("主动脉夹层（class 1）", "prob_class_1", 1, "#c0392b"),
                ("主动脉瘤（class 2）", "prob_class_2", 2, "#c0392b"),
            ):
                prob = float(info.get(key, 0.0) or 0.0) * 100.0
                hit = "是" if predicted == cls_idx else "否"
                row_color = color if (predicted == cls_idx and cls_idx != 0) else None
                rows.append((label, hit, f"{prob:.1f}%", row_color, row_blue))
            class_name = info.get('class_name') or '未知'
            rows.append(("综合评估", str(class_name), "-", "#2980b9", row_gray))

        return rows

    def _fill_table(self, em):
        rows = self._build_rows()
        self.table.setRowCount(len(rows))
        row_height = int(1.9 * em)
        for r, (title, result, prob, result_color, row_bg) in enumerate(rows):
            items = []
            for c, text in enumerate((title, result, prob)):
                item = QTableWidgetItem(str(text))
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(str(text))
                if row_bg:
                    item.setBackground(QColor(row_bg))
                if c == 1 and result_color:
                    item.setForeground(QColor(result_color))
                items.append(item)
            for c, item in enumerate(items):
                self.table.setItem(r, c, item)
            self.table.setRowHeight(r, row_height)
        header_height = max(int(1.9 * em),
                            self.table.horizontalHeader().sizeHint().height())
        table_height = header_height + len(rows) * row_height + 2 * self.table.frameWidth()
        self.table.setFixedHeight(int(table_height))

    def _stop_timeout_timer(self):
        if hasattr(self, '_timeout_timer') and self._timeout_timer.isActive():
            self._timeout_timer.stop()

    def _on_click_dismiss(self):
        self._stop_timeout_timer()
        self.logger.info("[AortaSlideWindow] 用户点击“我已明白”关闭滑窗，StudyUID=%s",
                         str(self.info.get('study_uid', 'N/A'))[:40])
        self.close()

    def _on_click_detail(self):
        self._stop_timeout_timer()
        self.logger.info("[AortaSlideWindow] 用户点击“查看细节”，StudyUID=%s",
                         str(self.info.get('study_uid', 'N/A'))[:40])
        callback = self.view_detail_callback
        info = dict(self.info)
        self.close()
        if callable(callback):
            try:
                callback(info)
            except Exception:
                self.logger.exception("[AortaSlideWindow] 查看细节回调执行失败")

    def _on_timeout_close(self):
        self.logger.info("[AortaSlideWindow] 滑窗超时自动关闭，StudyUID=%s",
                         str(self.info.get('study_uid', 'N/A'))[:40])
        self.close()

    def closeEvent(self, event):
        self._stop_timeout_timer()
        if self.app_manager is not None and getattr(self.app_manager, 'aorta_slide_window', None) is self:
            self.app_manager.aorta_slide_window = None
        super().closeEvent(event)
