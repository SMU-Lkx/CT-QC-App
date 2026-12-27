# AppV4_Cloud/slide_window.py
"""
滑窗实例的具体实现。
"""
import logging
from PyQt5.QtCore import pyqtSignal, QPropertyAnimation, QRect, pyqtSlot, QTimer
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QSizePolicy, QApplication
from InfoWidget import miniInfoWidget
from StyleManager import *
from DcmProcessor import determine_body_part


class SlideWindow(QWidget):
    """滑窗效果实现"""
    slide_out_signal = pyqtSignal()
    open_ui_signal = pyqtSignal()

    def __init__(self,  metadata, results, open_ui, app_manager):
        super(SlideWindow, self).__init__()
        self.logger = logging.getLogger('SlideWindow')  # [新增]
        self.app_manager = app_manager
        app_manager.slide_window = self  # 存储当前滑窗引用
        self.metadata = metadata or {} # 患者信息
        self.results = results  # 模型预测结果
        self.open_ui = open_ui  # 打开UI界面

        # -------- 滑窗外形设置 --------
        # 获取屏幕对象
        screen = QApplication.primaryScreen()

        # 获取屏幕的可用区域
        available_geometry = screen.availableGeometry()
        self.screen_width = available_geometry.width()
        self.screen_height = available_geometry.height()

        # 设置窗口标题、边框
        self.setWindowTitle("教学使用")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)  # | Qt.FramelessWindowHint)  # 始终在最前面；无边框窗口

        self.setStyleSheet(slide_window_style())

        # -------- 滑窗内容设置 --------
        text_layout = QVBoxLayout()  # 创建一个垂直布局来纵向放置文本信息
        main_layout = QVBoxLayout()  # 创建一个垂直布局来控制上述文本信息与各按钮的位置
        # 文本信息
        self.text_widget = miniInfoWidget(self, metadata=self.metadata)
        text_layout.addWidget(self.text_widget, alignment=Qt.AlignCenter)

        issue_buttons = []  # 显示的按钮的数量
        # -------- 颅脑质控项目 --------
        body = determine_body_part(self.metadata)
        if body == 'HEAD':
            if self.results.get('HEAD_MissArea_Top', {}).get('pred_cls') != "Norm":
                button_MisAre_Top = QPushButton("! ! 发现颅顶漏扫 ! !", self)
                button_MisAre_Top.clicked.connect(
                    lambda _=None: self._on_user_click_view("HEAD_MissArea_Top")  # [修改]
                )  # 点击按钮跳转到UI界面并关闭滑窗
                issue_buttons.append(button_MisAre_Top)
            # if self.results.get('HEAD_MissArea_Mid', {}).get('pred_cls') != "Norm":  # 待更新
            #     button_MisAre_Mid = QPushButton("! ! 发现颅中漏扫 ! !", self)
            #     button_MisAre_Mid.clicked.connect(
            #         lambda _=None: self._on_user_click_view("HEAD_MissArea_Mid")
            #     )
            #     issue_buttons.append(button_MisAre_Mid)
            if self.results.get('HEAD_MissArea_Bot', {}).get('pred_cls') != "Norm":
                button_MisAre_Bot = QPushButton("! ! 发现颅底漏扫 ! !", self)
                button_MisAre_Bot.clicked.connect(
                    lambda _=None: self._on_user_click_view("HEAD_MissArea_Bot")
                )
                issue_buttons.append(button_MisAre_Bot)
            if self.results.get('HEAD_MissAlign', {}).get('pred_cls') != "Norm":
                button_MisAlg = QPushButton("! ! 颅脑摆位不正 ! !", self)
                button_MisAlg.clicked.connect(
                    lambda _=None: self._on_user_click_view("HEAD_MissAlign")
                )
                issue_buttons.append(button_MisAlg)
            if self.results.get('HEAD_MotionArti', {}).get('pred_cls') != "Norm":
                button_MotArt = QPushButton("! ! 存在运动伪影 ! !", self)
                button_MotArt.clicked.connect(
                    lambda _=None: self._on_user_click_view("HEAD_MotionArti")
                )
                issue_buttons.append(button_MotArt)
        # -------- 胸部质控项目 --------
        elif body == 'CHEST':
            if self.results.get('CHEST_MissArea_Top', {}).get('pred_cls') != "Norm":
                button_MissArea_Top = QPushButton("! ! 发现肺顶漏扫 ! !", self)
                button_MissArea_Top.clicked.connect(
                    lambda _=None: self._on_user_click_view("CHEST_MissArea_Top")
                )
                issue_buttons.append(button_MissArea_Top)
            if self.results.get('CHEST_MissArea_Bot', {}).get('pred_cls') != "Norm":
                button_MissArea_Bot = QPushButton("! ! 发现肺底漏扫 ! !", self)
                button_MissArea_Bot.clicked.connect(
                    lambda _=None: self._on_user_click_view("CHEST_MissArea_Bot")
                )
                issue_buttons.append(button_MissArea_Bot)
            if self.results.get('CHEST_MissAlign', {}).get('pred_cls') != "Norm":
                button_MissAlign = QPushButton("! ! 胸部摆位不正 ! !", self)
                button_MissAlign.clicked.connect(
                    lambda _=None: self._on_user_click_view("CHEST_MissAlign")
                )
                issue_buttons.append(button_MissAlign)
            # if self.results.get('CHEST_MotionArti_Bdy', {}).get('pred_cls') != "Norm":    # 待上线功能
            #     button_MotionArti_Bdy =  QPushButton("! ! 发现躯体伪影 ! !", self)
            #     button_MotionArti_Bdy.clicked.connect(self.open_ui)
            #     issue_buttons.append(button_MotionArti_Bdy)
            if self.results.get('CHEST_MotionArti_Bth', {}).get('pred_cls') != "Norm":
                button_MotionArti_Bth = QPushButton("! ! 发现呼吸伪影 ! !", self)
                button_MotionArti_Bth.clicked.connect(
                    lambda _=None: self._on_user_click_view("CHEST_MotionArti_Bth")
                )
                issue_buttons.append(button_MotionArti_Bth)

        # ------- 金属伪影 -------
        if self.results.get('MetalArti', {}).get('pred_cls') != "Norm":
            button_AsyDet = QPushButton("! ! 存在金属伪影 ! !", self)
            button_AsyDet.clicked.connect(
                lambda _=None: self._on_user_click_view("MetalArti")
            )
            issue_buttons.append(button_AsyDet)

        total_height = int(self.text_widget.height())
        total_width = int(self.text_widget.width() * 2.5)  # 滑窗宽度
        # 动态调整窗口高度
        if issue_buttons:
            button_height = issue_buttons[0].height()  # 获取每个按钮的高度
            total_height += int(button_height * (len(issue_buttons) + 1) * 1.5)

            # 显示按钮
            for button in issue_buttons:
                button.setStyleSheet(issue_button_style())
                button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
                text_layout.addWidget(button, alignment=Qt.AlignCenter)
                main_layout.addLayout(text_layout)
                self.text_widget.show()
                button.show()

        else:  # 如果没有质控问题的按钮，则显示”未发现质控问题“
            normal_button = QPushButton("未发现质控问题", self)
            normal_button.clicked.connect(
                lambda _=None: self._on_user_click_view(None)
            )  # 可以选择跳转到UI界面
            normal_button.setStyleSheet(issue_button_style())
            normal_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
            text_layout.addWidget(normal_button, alignment=Qt.AlignCenter)

            # 已确认按钮，跳过当前患者的UI展示
            confirm_button = QPushButton("已确认")
            confirm_button.clicked.connect(
                lambda _=None: self._on_user_click_dismiss()  # 继续后台扫描
            )
            confirm_button.setStyleSheet(issue_button_style())
            confirm_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
            text_layout.addWidget(confirm_button, alignment=Qt.AlignCenter)

            main_layout.addLayout(text_layout)
            self.text_widget.show()
            normal_button.show()
            confirm_button.show()

            total_height += int((normal_button.height() + confirm_button.height()) * 1.5)

        self.setLayout(main_layout)  # 设置布局
        self.resize(int(total_width), int(total_height))  # 调整窗口宽高
        self.update()  # 更新布局

        # 让窗口先躲在屏幕下方（完全不可见）
        self.start_y = self.screen_height  # 下边缘贴着屏幕底边
        self.end_y = int(self.screen_height * 0.93 - total_height)  # 最终停留位置

        self.end_x = self.start_x = self.screen_width - total_width # 水平位置不变=屏幕宽度-滑窗宽度
        # 设置初始 geometry
        self.setGeometry(int(self.start_x), int(self.start_y),
                         int(total_width), int(total_height))
        # 初始隐藏窗口
        self.hide()

        # -------- 动画效果设置 --------
        # 创建动画效果
        self.animation = QPropertyAnimation(self, b"geometry")
        # 设置动画起始
        self.animation.setDuration(500)  # 动画持续时间0.5秒
        self.animation.setStartValue(QRect(int(self.start_x), int(self.start_y), int(total_width), int(total_height)))
        self.animation.setEndValue(QRect(int(self.end_x), int(self.end_y), int(total_width), int(total_height)))

        # 连接信号到动画启动
        self.slide_out_signal.connect(self.startAnimation)

        self.show()  # 显示滑窗
        self.activateWindow()  # 激活并置顶滑窗
        self.raise_()

        self.slide_out_signal.emit()  # 发送开始滑动信号

        # -------- [新增] 超时自动关闭 --------
        self._timeout_ms = 30000  # 30秒超时
        self._timeout_timer = QTimer(self)
        self._timeout_timer.setSingleShot(True)
        self._timeout_timer.timeout.connect(self._on_timeout_close)
        self._timeout_timer.start(self._timeout_ms)

        # self.show()
        # self.activateWindow()
        # self.raise_()
        # self.slide_out_signal.emit()

    # [新增] 用户交互处理方法
    def _stop_timeout_timer(self):
        """停止超时定时器"""
        if hasattr(self, '_timeout_timer') and self._timeout_timer.isActive():
            self._timeout_timer.stop()

    def _on_user_click_view(self, issue_key):
        """用户点击滑窗的问题按钮，查看详情"""
        self._stop_timeout_timer()
        study_uid = self.metadata.get("StudyInstanceUID", "N/A")[:40]
        self.logger.info(f'[SlideWindow] 用户点击滑窗查看问题: {issue_key}, StudyUID={study_uid}')
        self.close()
        self.open_ui(issue_key)

    def _on_user_click_dismiss(self):
        """用户点击'已确认'按钮，关闭滑窗"""
        self._stop_timeout_timer()
        study_uid = self.metadata.get("StudyInstanceUID", "N/A")[:40]
        self.logger.info(f'[SlideWindow] 用户点击已确认关闭滑窗，StudyUID={study_uid}')
        self.close()

    def _on_timeout_close(self):
        """滑窗超时自动关闭"""
        study_uid = self.metadata.get("StudyInstanceUID", "N/A")[:40]
        self.logger.info(f'[SlideWindow] 滑窗超时自动关闭，StudyUID={study_uid}，用户未交互')
        self.close()

    @pyqtSlot()
    def startAnimation(self):
        self.animation.start()

    def closeEvent(self, event):
        """重写关闭事件，清理引用"""
        if hasattr(self.app_manager, 'slide_window') and self.app_manager.slide_window == self:
            self.app_manager.slide_window = None
        super().closeEvent(event)

