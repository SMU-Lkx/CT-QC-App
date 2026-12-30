# coding=utf-8
# AppV4_Cloud/UI_aorta.py
"""
主动脉诊断子界面布局
在标签页的 aorta_main_widget 上构建界面
"""
import logging
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QMenu, QStackedWidget, QGridLayout, QVBoxLayout, QLabel, QSizePolicy, QWidget, QFileDialog, QMessageBox
from StyleManager import results_frame_style, patient_label_style, interact_button_style
from Aorta_mpr_view import MPRView, SingleView
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
import vtk


class Ui_AortaMainWidget(object):
    """主动脉诊断主界面的UI类"""

    def __init__(self):
        self.current_view_mode = 'mpr'
        self.current_tool_mode = None
        self.aorta_data = None      # 存储原始数据
        self.processed_data = None  # 存储预处理后的数据
        self.mpr_views = {}         # 多视图字典
        self.single_views = {}      # 单视图字典
        self.parent = None          # 将在 setupUi 中设置
        self.is_segmented = False   # 当前图像是否已分割
        self.classification_model = None  # 分类模型缓存

    def setupUi(self, aorta_main_widget, main_window=None):
        """
        构建整个界面
        :param aorta_main_widget: 承载整个界面的QWidget
        """
        self.parent = main_window
        aorta_main_widget.setObjectName("aorta_main_widget")
        aorta_main_widget.setStyleSheet("""
            #aorta_main_widget {
                background: #4F4F4F;
                border: none;
            }
        """)

        # 主垂直布局（无外边距，无间距）
        self.verticalLayout_main = QtWidgets.QVBoxLayout(aorta_main_widget)
        self.verticalLayout_main.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_main.setSpacing(0)
        self.verticalLayout_main.setObjectName("verticalLayout_main")

        # 创建中部区域（包含左侧VTK视图和右侧信息面板）
        self.frame_mid = self._create_mid_frame(aorta_main_widget)
        self.verticalLayout_main.addWidget(self.frame_mid)

        # 设置拉伸：中部区域填充剩余空间
        self.verticalLayout_main.setStretch(1, 1)

        # 尝试获取按钮引用
        if hasattr(self.parent, 'ui_tab'):
            self.zoom_btn = self.parent.ui_tab.action_aorta_zoom
            self.pan_btn = self.parent.ui_tab.action_aorta_pan
        else:
            self.zoom_btn = None
            self.pan_btn = None

        # 初始化为多视图模式
        self.switch_view_mode("mpr")

        # 初始化诊断标准（暂注释，二分类时恢复）
        # self._init_diagnosis_standard()

        # 初始化3D VTK视图
        self.init_3d_vtk_views()

    # ==================== 主要内容区域构建方法 ====================

    def _create_mid_frame(self, parent):
        """
        创建中部区域（左右布局）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame_mid = QtWidgets.QFrame(parent)
        frame_mid.setObjectName("frame_mid")
        frame_mid.setStyleSheet("""
            #frame_mid {
                background: #4F4F4F;
                border: none;
            }
        """)
        frame_mid.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame_mid.setFrameShadow(QtWidgets.QFrame.Raised)

        # 水平布局（左右两部分）
        self.horizontalLayout_mid = QtWidgets.QHBoxLayout(frame_mid)
        self.horizontalLayout_mid.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_mid.setSpacing(0)
        self.horizontalLayout_mid.setObjectName("horizontalLayout_mid")

        # 左侧 VTK 四宫格视图容器
        self.frame_vtk = self._create_vtk_container(frame_mid)
        self.horizontalLayout_mid.addWidget(self.frame_vtk, 4)   # 左侧占4份

        # 右侧信息区域
        self.frame_info = self._create_info_panel(frame_mid)
        self.horizontalLayout_mid.addWidget(self.frame_info, 1)   # 右侧占1份

        return frame_mid

    def _create_vtk_container(self, parent):
        """
        创建左侧 VTK 视图容器
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame_vtk = QtWidgets.QFrame(parent)
        frame_vtk.setObjectName("frame_vtk")
        frame_vtk.setStyleSheet("""
            #frame_vtk {
                background: #4F4F4F;
                border: 0.1em solid #444;
                border-radius: 0;
                padding: 0.2em;
            }
        """)
        frame_vtk.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame_vtk.setFrameShadow(QtWidgets.QFrame.Raised)
        frame_vtk.setMinimumHeight(400)          # 防止初始高度塌陷
        self._setup_vtk_container_content(frame_vtk)
        return frame_vtk

    def _create_info_panel(self, parent):
        """
        创建右侧信息面板（包含患者信息、诊断结果、按钮等）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame_info = QtWidgets.QFrame(parent)
        frame_info.setObjectName("frame_info")
        frame_info.setStyleSheet("""
            #frame_info {
                background: #4F4F4F;
                border: none;
            }
        """)
        frame_info.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame_info.setFrameShadow(QtWidgets.QFrame.Raised)

        # 垂直布局（从上到下）
        self.verticalLayout_info = QtWidgets.QVBoxLayout(frame_info)
        self.verticalLayout_info.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_info.setSpacing(0)
        self.verticalLayout_info.setObjectName("verticalLayout_info")

        # 1. 患者信息区域
        self.frame_patients = self._create_patient_info(frame_info)
        self.verticalLayout_info.addWidget(self.frame_patients, 3)

        # 2. 诊断分类结果区域
        self.frame_class_result = self._create_classification_result(frame_info)
        self.verticalLayout_info.addWidget(self.frame_class_result, 11)

        # 3. 按钮区域（分割主动脉、疾病诊断）
        self.frame_aorta_button = self._create_button_frame(frame_info)
        self.verticalLayout_info.addWidget(self.frame_aorta_button, 1)

        return frame_info

    def _create_patient_info(self, parent):
        """
        创建患者信息区域（两行两列网格）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame_patients = QtWidgets.QFrame(parent)
        frame_patients.setObjectName("frame_patients")
        frame_patients.setMinimumHeight(80)
        frame_patients.setStyleSheet("""
            #frame_patients {
                background: #4F4F4F;
                border: 0.1em solid #444;
                border-radius: 0;
            }
        """)
        frame_patients.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame_patients.setFrameShadow(QtWidgets.QFrame.Raised)

        # 垂直布局（标题 + 网格）
        v_layout = QtWidgets.QVBoxLayout(frame_patients)
        v_layout.setContentsMargins(0, 0, 0, 10)
        v_layout.setSpacing(10)

        # 标题
        self.patients_title = QtWidgets.QLabel("患者信息", frame_patients)
        self.patients_title.setStyleSheet(results_frame_style())
        self.patients_title.setAlignment(QtCore.Qt.AlignCenter)
        self.patients_title.setFont(QtGui.QFont("Microsoft YaHei", 14, QtGui.QFont.Bold))
        v_layout.addWidget(self.patients_title, 1)

        # 网格布局（两行两列）
        self.patients_grid = QtWidgets.QGridLayout()
        self.patients_grid.setVerticalSpacing(5)
        self.patients_grid.setHorizontalSpacing(10)

        # 创建四个标签并统一设置样式
        self.patient_name_label = QtWidgets.QLabel(frame_patients)
        self.patient_id_label = QtWidgets.QLabel(frame_patients)
        self.patient_date_label = QtWidgets.QLabel(frame_patients)
        self.patient_time_label = QtWidgets.QLabel(frame_patients)

        for label in (self.patient_name_label, self.patient_id_label,
                      self.patient_date_label, self.patient_time_label):
            label.setStyleSheet(patient_label_style())
            label.setWordWrap(True)
            label.setAlignment(QtCore.Qt.AlignCenter)

        # 布局：姓名、ID 在第一列，日期、时间在第二列
        self.patients_grid.addWidget(self.patient_name_label, 0, 0)
        self.patients_grid.addWidget(self.patient_id_label, 1, 0)
        self.patients_grid.addWidget(self.patient_date_label, 0, 1)
        self.patients_grid.addWidget(self.patient_time_label, 1, 1)

        self.patients_grid.setColumnStretch(0, 1)
        self.patients_grid.setColumnStretch(1, 1)

        v_layout.addLayout(self.patients_grid, 5)
        return frame_patients

    def _create_classification_result(self, parent):
        """
        创建诊断分类结果区域（包含标准切换按钮、夹层范围、详细诊断信息）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame_result = QtWidgets.QFrame(parent)
        frame_result.setObjectName("frame_class_result")
        frame_result.setStyleSheet("""
            #frame_class_result {
                background: #A9A9A9;
                border: 0.1em solid #444;
                border-radius: 0;
                margin: 0.1em;
            }
        """)
        frame_result.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame_result.setFrameShadow(QtWidgets.QFrame.Raised)

        # 垂直布局
        self.verticalLayout_class = QtWidgets.QVBoxLayout(frame_result)
        self.verticalLayout_class.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_class.setSpacing(0)
        self.verticalLayout_class.setObjectName("verticalLayout_class")

        # 1. 诊断信息头部
        self.frame_diag_header = self._create_diag_header(frame_result)
        self.verticalLayout_class.addWidget(self.frame_diag_header, 1)

        # 2. 夹层累计范围显示区域
        self.frame_aorta_range = self._create_dissection_range(frame_result)
        self.verticalLayout_class.addWidget(self.frame_aorta_range, 1)

        # 3. 详细诊断信息区域
        self.frame_diagnosis = self._create_detailed_diagnosis(frame_result)
        self.verticalLayout_class.addWidget(self.frame_diagnosis, 6)

        # 4. 空白填充 Widget
        self.spacer_widget = QtWidgets.QWidget(frame_result)
        self.spacer_widget.setObjectName("spacer_widget")
        self.spacer_widget.setStyleSheet("background: transparent;")
        self.verticalLayout_class.addWidget(self.spacer_widget, 2)

        return frame_result

    def _create_standard_switch(self, parent):
        """
        创建诊断标准切换按钮区域（带下拉菜单）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_standard_switch")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.toolButton_diag_mode = QtWidgets.QToolButton(frame)
        self.toolButton_diag_mode.setObjectName("toolButton_diag_mode")
        self.toolButton_diag_mode.setStyleSheet("""
            #toolButton_diag_mode {
                background: #3a3a3a;
                border: 0.1em solid #902e30;
                border-radius: 0.2em;
                color: red;
                font-size: 12pt;
                font-weight: bold;
                margin: 0.1em;
            }
        """)
        self.toolButton_diag_mode.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.toolButton_diag_mode.setText("主动脉夹层+主动脉瘤")
        self.toolButton_diag_mode.setEnabled(False)

        # 以下菜单代码暂注释，二分类时恢复使用
        # menu = QMenu(self.toolButton_diag_mode)
        # action_stanford = menu.addAction("主动脉夹层")
        # action_stanford_aneurysm = menu.addAction("主动脉夹层+主动脉瘤")
        # self.toolButton_diag_mode.setMenu(menu)
        # action_stanford.triggered.connect(lambda: self.toolButton_diag_mode.setText("主动脉夹层"))
        # action_stanford_aneurysm.triggered.connect(lambda: self.toolButton_diag_mode.setText("主动脉夹层+主动脉瘤"))

        layout.addWidget(self.toolButton_diag_mode)
        return frame

    def _create_dissection_range(self, parent):
        """
        创建夹层累计范围显示区域
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_aorta_range")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 标题
        self.label_dissection_range_title = QtWidgets.QLabel(frame)
        self.label_dissection_range_title.setObjectName("label_dissection_range_title")
        self.label_dissection_range_title.setStyleSheet("""
            #label_dissection_range_title {
                background: #3a3a3a;
                border: 0.1em solid #555;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_dissection_range_title.setAlignment(QtCore.Qt.AlignCenter)
        self.label_dissection_range_title.setText("夹层累计范围：")
        layout.addWidget(self.label_dissection_range_title, 4)

        # 值
        self.label_dissection_range = QtWidgets.QLabel(frame)
        self.label_dissection_range.setObjectName("label_dissection_range")
        self.label_dissection_range.setStyleSheet("""
            #label_dissection_range {
                background: #2a2a2a;
                border: 0.1em solid #444;
                border-radius: 0;
                color: #ccc;
                font-size: 12pt;
                padding: 0.2em;
            }
        """)
        self.label_dissection_range.setText(" ")
        layout.addWidget(self.label_dissection_range, 6)

        return frame

    def _create_detailed_diagnosis(self, parent):
        """
        创建详细诊断信息区域（包含诊断标题、疾病类型/概率、综合评估）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_diagnosis")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        self.verticalLayout_25 = QtWidgets.QVBoxLayout(frame)
        self.verticalLayout_25.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_25.setSpacing(0)
        self.verticalLayout_25.setObjectName("verticalLayout_25")

        # 诊断标准切换按钮区域
        self.frame_standard_switch = self._create_standard_switch(frame)
        self.verticalLayout_25.addWidget(self.frame_standard_switch, 1)

        # 疾病类型和预测值行
        self.frame_diag_types = self._create_diag_types_row(frame)
        self.verticalLayout_25.addWidget(self.frame_diag_types, 1)

        # 具体疾病概率显示（两列）
        self.frame_diag_values = self._create_diag_values_table(frame)
        self.verticalLayout_25.addWidget(self.frame_diag_values, 3)

        # 综合评估行
        self.frame_diag_summary = self._create_diag_summary(frame)
        self.verticalLayout_25.addWidget(self.frame_diag_summary, 1)

        return frame

    def _create_diag_header(self, parent):
        """
        创建诊断信息头部（显示“诊断信息”）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_diag_header")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.label_diag_info = QtWidgets.QLabel(frame)
        self.label_diag_info.setObjectName("label_diag_info")
        self.label_diag_info.setStyleSheet("""
            #label_diag_info {
                background: #A2B5CD;
                border: 0.1em solid #555;
                border-radius: 0;
                color: #ddd;
                font-size: 16pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_diag_info.setAlignment(QtCore.Qt.AlignCenter)
        self.label_diag_info.setText("诊断信息")
        layout.addWidget(self.label_diag_info)

        return frame

    def _create_diag_types_row(self, parent):
        """
        创建疾病类型和预测值行（两个标签）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_diag_types")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.label_disease_type = QtWidgets.QLabel(frame)
        self.label_disease_type.setObjectName("label_disease_type")
        self.label_disease_type.setStyleSheet("""
            #label_disease_type {
                background: #3a3a3a;
                border: none;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_disease_type.setAlignment(QtCore.Qt.AlignCenter)
        self.label_disease_type.setText("疾病类型")
        layout.addWidget(self.label_disease_type)

        self.label_pred_value = QtWidgets.QLabel(frame)
        self.label_pred_value.setObjectName("label_pred_value")
        self.label_pred_value.setStyleSheet("""
            #label_pred_value {
                background: #3a3a3a;
                border: none;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_pred_value.setAlignment(QtCore.Qt.AlignCenter)
        self.label_pred_value.setText("预测值")
        layout.addWidget(self.label_pred_value)

        return frame

    def _create_diag_values_table(self, parent):
        """
        创建具体疾病概率显示表格（左列疾病名称，右列概率值）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_diag_values")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 左列：疾病名称
        self.frame_disease_names = self._create_disease_names_column(frame)
        layout.addWidget(self.frame_disease_names)

        # 右列：概率值
        self.frame_prob_values = self._create_prob_values_column(frame)
        layout.addWidget(self.frame_prob_values)

        return frame

    def _create_disease_names_column(self, parent):
        """
        创建疾病名称列（主动脉夹层A型、B型、主动脉瘤）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_disease_names")
        frame.setStyleSheet("border: 0.1em solid #444;")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)

        # 主动脉夹层
        self.label_name_A = QtWidgets.QLabel(frame)
        self.label_name_A.setObjectName("label_name_A")
        self.label_name_A.setStyleSheet("""
            #label_name_A {
                background: #3a3a3a;
                border: none;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_name_A.setAlignment(QtCore.Qt.AlignCenter)
        self.label_name_A.setText("主动脉夹层")
        layout.addWidget(self.label_name_A)

        # 阴性
        self.label_name_B = QtWidgets.QLabel(frame)
        self.label_name_B.setObjectName("label_name_B")
        self.label_name_B.setStyleSheet("""
            #label_name_B {
                background: #3a3a3a;
                border: none;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_name_B.setAlignment(QtCore.Qt.AlignCenter)
        self.label_name_B.setText("阴性")
        layout.addWidget(self.label_name_B)

        # 主动脉瘤
        self.label_name_aneurysm = QtWidgets.QLabel(frame)
        self.label_name_aneurysm.setObjectName("label_name_aneurysm")
        self.label_name_aneurysm.setStyleSheet("""
            #label_name_aneurysm {
                background: #3a3a3a;
                border: none;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_name_aneurysm.setAlignment(QtCore.Qt.AlignCenter)
        self.label_name_aneurysm.setText("主动脉瘤")
        layout.addWidget(self.label_name_aneurysm)

        return frame

    def _create_prob_values_column(self, parent):
        """
        创建概率值列（对应三种疾病的概率）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_prob_values")
        frame.setStyleSheet("border: 0.1em solid #444;")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)

        # 夹层概率
        self.label_prob_A = QtWidgets.QLabel(frame)
        self.label_prob_A.setObjectName("label_prob_A")
        self.label_prob_A.setStyleSheet("""
            #label_prob_A {
                background: #2a2a2a;
                border: 0.1em solid #444;
                border-radius: 0;
                color: #e74c3c;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_prob_A.setAlignment(QtCore.Qt.AlignCenter)
        self.label_prob_A.setText(" ")
        layout.addWidget(self.label_prob_A)

        # 阴性概率
        self.label_prob_B = QtWidgets.QLabel(frame)
        self.label_prob_B.setObjectName("label_prob_B")
        self.label_prob_B.setStyleSheet("""
            #label_prob_B {
                background: #2a2a2a;
                border: 0.1em solid #444;
                border-radius: 0;
                color: #e74c3c;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_prob_B.setAlignment(QtCore.Qt.AlignCenter)
        self.label_prob_B.setText(" ")
        layout.addWidget(self.label_prob_B)

        # 主动脉瘤概率
        self.label_prob_aneurysm = QtWidgets.QLabel(frame)
        self.label_prob_aneurysm.setObjectName("label_prob_aneurysm")
        self.label_prob_aneurysm.setStyleSheet("""
            #label_prob_aneurysm {
                background: #2a2a2a;
                border: 0.1em solid #444;
                border-radius: 0;
                color: #e74c3c;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_prob_aneurysm.setAlignment(QtCore.Qt.AlignCenter)
        self.label_prob_aneurysm.setText(" ")
        layout.addWidget(self.label_prob_aneurysm)

        return frame

    def _create_diag_summary(self, parent):
        """
        创建综合评估行
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_diag_summary")
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # 标题
        self.label_summary_title = QtWidgets.QLabel(frame)
        self.label_summary_title.setObjectName("label_summary_title")
        self.label_summary_title.setStyleSheet("""
            #label_summary_title {
                background: #3a3a3a;
                border: 0.1em solid #555;
                border-radius: 0;
                color: #ddd;
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_summary_title.setAlignment(QtCore.Qt.AlignCenter)
        self.label_summary_title.setText("综合评估：")
        layout.addWidget(self.label_summary_title)

        # 值
        self.label_summary_value = QtWidgets.QLabel(frame)
        self.label_summary_value.setObjectName("label_summary_value")
        self.label_summary_value.setStyleSheet("""
            #label_summary_value {
                background: #2a2a2a;
                border: 0.1em solid #444;
                border-radius: 0;
                color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                        stop:0 #3498db, stop:1 #2980b9);
                font-size: 12pt;
                font-weight: bold;
                padding: 0.2em;
            }
        """)
        self.label_summary_value.setAlignment(QtCore.Qt.AlignCenter)
        self.label_summary_value.setText(" ")
        layout.addWidget(self.label_summary_value)

        return frame

    def _create_button_frame(self, parent):
        """
        创建底部按钮区域（分割主动脉、疾病诊断）
        :param parent: 父控件
        :return: QFrame 对象
        """
        frame = QtWidgets.QFrame(parent)
        frame.setObjectName("frame_aorta_button")
        frame.setStyleSheet("""
            #frame_aorta_button {
                background-color: transparent;
                border: 0.1em solid #444;
                border-radius: 0;
                margin: 0.1em;
            }
        """)
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Raised)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        self.btn_seg_aorta = QtWidgets.QPushButton("分割主动脉", frame)
        self.btn_seg_aorta.setStyleSheet(interact_button_style())
        self.btn_seg_aorta.clicked.connect(lambda: self._invoke_aorta_action("on_aorta_segmentation"))
        self.btn_seg_aorta.setVisible(False)
        layout.addWidget(self.btn_seg_aorta)

        self.btn_sys_aorta = QtWidgets.QPushButton("合成图像", frame)
        self.btn_sys_aorta.setStyleSheet(interact_button_style())
        self.btn_sys_aorta.clicked.connect(lambda: self._invoke_aorta_action("on_aorta_synthesize"))
        layout.addWidget(self.btn_sys_aorta)

        self.btn_diag_disease = QtWidgets.QPushButton("疾病诊断", frame)
        self.btn_diag_disease.setStyleSheet(interact_button_style())
        self.btn_diag_disease.clicked.connect(lambda: self._invoke_aorta_action("on_aorta_diagnose"))
        layout.addWidget(self.btn_diag_disease)

        return frame

    def _invoke_aorta_action(self, action_name):
        """延迟调用主动脉功能模块，布局阶段允许功能模块尚未接入"""
        try:
            import AortaFunction
            action = getattr(AortaFunction, action_name)
        except (ImportError, AttributeError) as e:
            logging.warning("主动脉功能模块尚未接入: %s", e)
            if self.parent is not None:
                QMessageBox.information(self.parent, "提示", "该功能将在后续任务接入")
            return

        action(self.parent)

    def _setup_vtk_container_content(self, parent):
        """初始化视图控件，创建MPRView和SingleView"""
        self.vtk_stack = QStackedWidget(parent)
        parent_layout = QVBoxLayout(parent)
        parent_layout.setContentsMargins(0, 0, 0, 0)
        parent_layout.setSpacing(0)
        parent_layout.addWidget(self.vtk_stack)

        # ---- 1. 多视图页面（四宫格）----
        mpr_widget = QWidget()
        mpr_widget.setStyleSheet("background-color: #4F4F4F;")
        grid = QGridLayout(mpr_widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)

        # 创建四个MPR视图（横断、冠状、矢状、三维占位）
        self.mpr_views['axi'] = MPRView('axi', parent=mpr_widget)
        self.mpr_views['cor'] = MPRView('cor', parent=mpr_widget)
        self.mpr_views['sag'] = MPRView('sag', parent=mpr_widget)
        self.mpr_views['3d'] = QVTKRenderWindowInteractor(parent=mpr_widget)
        self.mpr_views['3d'].setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.mpr_3d_renderer = vtk.vtkRenderer()
        self.mpr_3d_renderer.SetBackground(0.0, 0.0, 0.0)
        self.mpr_views['3d'].GetRenderWindow().AddRenderer(self.mpr_3d_renderer)

        for view in (self.mpr_views['axi'], self.mpr_views['cor'], self.mpr_views['sag']):
            view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        grid.addWidget(self.mpr_views['axi'], 0, 0)
        grid.addWidget(self.mpr_views['sag'], 0, 1)
        grid.addWidget(self.mpr_views['3d'], 1, 0)
        grid.addWidget(self.mpr_views['cor'], 1, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        self.vtk_stack.addWidget(mpr_widget)

        # ---- 2. 单视图页面 ----
        self.single_views = {}
        for name, title in [("axi", "横断位"), ("cor", "冠状位"), ("sag", "矢状位")]:
            w = SingleView(plane=name, parent=self.vtk_stack)
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.vtk_stack.addWidget(w)
            self.single_views[name] = w

        # ---- 3. 三维重建全屏视图页面 ----
        self.full_3d_view = QVTKRenderWindowInteractor(parent=self.vtk_stack)
        self.full_3d_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.full_3d_renderer = vtk.vtkRenderer()
        self.full_3d_renderer.SetBackground(0.0, 0.0, 0.0)
        self.full_3d_view.GetRenderWindow().AddRenderer(self.full_3d_renderer)
        self.vtk_stack.addWidget(self.full_3d_view)

        # 存储页面索引
        self.view_indices = {
            "mpr": 0,
            "axi": 1,
            "cor": 2,
            "sag": 3,
            "3d": 4
        }

    def init_3d_vtk_views(self):
        """初始化3D VTK交互器（在widget显示后调用以确保交互可用）"""
        if '3d' in self.mpr_views:
            self.mpr_views['3d'].Initialize()
        if hasattr(self, 'full_3d_view'):
            self.full_3d_view.Initialize()

    def cleanup_vtk(self):
        """清理VTK资源：Finalize渲染窗口和交互器，释放OpenGL上下文"""
        # 清理 mpr_views 中的 3D VTK 控件
        if '3d' in self.mpr_views:
            vtk_widget = self.mpr_views['3d']
            if vtk_widget:
                try:
                    rw = vtk_widget.GetRenderWindow()
                    if rw:
                        rw.RemoveAllObservers()
                        rw.Finalize()
                    vtk_widget.Finalize()
                except Exception:
                    pass
            self.mpr_views['3d'] = None
        self.mpr_3d_renderer = None

        # 清理全屏3D VTK 控件
        if hasattr(self, 'full_3d_view') and self.full_3d_view:
            try:
                rw = self.full_3d_view.GetRenderWindow()
                if rw:
                    rw.RemoveAllObservers()
                    rw.Finalize()
                self.full_3d_view.Finalize()
            except Exception:
                pass
        self.full_3d_view = None
        self.full_3d_renderer = None

    # ========== 辅助函数 ==========
    def switch_view_mode(self, mode):
        if mode not in self.view_indices:
            return
        self.current_view_mode = mode
        self.vtk_stack.setCurrentIndex(self.view_indices[mode])

        if mode == 'mpr':
            # 多视图模式：禁用工具按钮，并取消选中
            self.current_tool_mode = None
            for view in self.single_views.values():
                view.setMouseMode(None)
            if self.zoom_btn:
                self.zoom_btn.setEnabled(False)
                self.zoom_btn.setChecked(False)
            if self.pan_btn:
                self.pan_btn.setEnabled(False)
                self.pan_btn.setChecked(False)
        else:
            # 单视图模式：启用工具按钮
            if self.zoom_btn:
                self.zoom_btn.setEnabled(True)
            if self.pan_btn:
                self.pan_btn.setEnabled(True)
            # 注意：不自动恢复工具模式，由用户点击决定

    def _init_diagnosis_standard(self):
        """
        初始化诊断标准切换菜单：连接菜单项的触发信号，并设置初始显示状态。
        """
        # 获取按钮的菜单
        menu = self.toolButton_diag_mode.menu()
        if menu:
            # 遍历所有菜单项，连接 triggered 信号
            for action in menu.actions():
                action.triggered.connect(self._update_diag_standard_visibility)
        # 根据按钮当前文本设置初始可见性
        self._update_diag_standard_visibility()

    def _update_diag_standard_visibility(self):
        """
        根据当前选中的诊断标准，显示或隐藏主动脉瘤相关的标签。
        """
        # 获取按钮当前文本
        mode_text = self.toolButton_diag_mode.text()
        # 判断是否需要显示主动脉瘤项
        show_aneurysm = (mode_text == "主动脉夹层+主动脉瘤")
        # 设置主动脉瘤疾病名称和概率值的可见性
        self.label_name_aneurysm.setVisible(show_aneurysm)
        self.label_prob_aneurysm.setVisible(show_aneurysm)

    def _clear_diag_results(self):
        """清空疾病诊断结果（概率和综合诊断）"""
        self.label_prob_A.setText(" ")
        self.label_prob_B.setText(" ")
        self.label_prob_aneurysm.setText(" ")
        self.label_summary_value.setText(" ")
        self.label_dissection_range.setText(" ")
