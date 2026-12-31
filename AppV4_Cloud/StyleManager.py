# coding=utf-8
# StyleManager.py
"""
存储按钮、表格等样式。
"""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QIcon


######## UI ########
# -------- 菜单栏 --------
# 主菜单控件
def main_widget_style():
    return """
    background-color: #9C9C9C;
    """
# Ribbon风格菜单
def Ribbon_menu_style():
    return """
    /* 整体窗格样式 */
    QTabWidget::pane {
        border: none;        /* 移除边框 */
        background: #2c3e50; /* 深蓝色背景 */
    }

    /* 菜单栏(标签页)样式 */
    QTabBar::tab {
        background-color: #9C9C9C; /* 浅灰色背景 */
        color: #333333;            /* 深灰色文字 */
        border: none;              /* 移除边框 */
        padding: 1em 0.5em;        /* 上下、水平内边距 */
        font-family: "黑体", "SimHei", sans-serif;   /* Windows 黑体 */
        font-size: 2em;           /* 字体大小 */
        min-height: 2.2em;          /* 最小高度 */
        min-width: 5em;
        max-width: 10em;
    }

    /* 悬停状态 */
    QTabBar::tab:hover {
        background-color: #CFCFCF; /* 稍亮的灰色 */
    }

    /* 选中状态 */
    QTabBar::tab:selected {
        background-color: #4F4F4F; /* 深灰色背景 */
        color: white;              /* 白色文字 */
        font-weight: bold;         /* 加粗字体 */
    }

    /* 按下状态 */
    QTabBar::tab:pressed {
        background-color: #000000; /* 黑色背景 */
        font-weight: bold;         /* 加粗字体 */
    }

    /* 工具栏样式 */
    QToolBar {
        background: #4F4F4F; /* 深灰色背景 */
        spacing: 0.3em;
        padding: 0.5em 0;
        border: none;
    }

    /* 工具按钮样式 */
    QToolButton {
        font-family: "黑体", "SimHei", sans-serif;
        background: #4F4F4F;  /* 深灰色背景 */
        color: #ecf0f1;       /* 浅灰色文字 */
        border: none;         /* 移除边框 */
        border-radius: 0.2em;
        padding: 0.4em 0.6em;
        min-width: 6em;
        min-height: 2.8em;     /* 增加最小高度 */
        font-size: 1em;      /* 字体大小 */
    }

    /* 按钮悬停状态 */
    QToolButton:hover {
        background: #A9A9A9; /* 稍亮的深灰 */
    }

    /* 按钮按下状态 */
    QToolButton:pressed {
        background: #000000; /* 黑色背景 */
        color: white;        /* 白色文字 */
        font-weight: bold;   /* 加粗字体 */
    }

    /* 选中状态（如平移、缩放等可选中按钮） */
    QToolButton:checked {
        border: 1px solid #E8E8E8; /* 亮灰色边框 */
        background: #A9A9A9;       /* 稍亮的深蓝 */
        color: white;              /* 白色文字 */
        font-weight: bold;         /* 加粗字体 */
    }

    /* 移除标签页和工具栏之间的间隙 */
    QTabWidget > QWidget > QWidget {
        background: #4F4F4F; /* 深灰色背景 */
        margin: 0em;
        padding: 0em;
    }
"""

# -------- 水平容器 --------
def horizontal_container_style():
    return """
    background-color: #4F4F4F;  /* 深灰色 */
    """


# 下拉菜单左侧占位图标
def placeholder_icon():
    # 创建一个 1×1 透明像素图
    transparent = QPixmap(1, 1)
    transparent.fill(Qt.transparent)
    return QIcon(transparent)

# --------  图像复位按钮 --------
def reset_button_style():
    return """
           QPushButton {
           background-color: white;
           color: black; /* 文字颜色 */
           font-size: 10pt;
           padding: 0.04em; /* 字和框的内边距 */
           border: 0.08em solid gray; /* 边框厚度 线型 颜色 */
           background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 white, stop:1 lightgray); /* 渐变填充 */
           margin: 0.08em;  /* 框周围的外边距 */
           height: 1.5em;
           transition: background-color 0.2s, padding 0.2s; /* 添加动画效果 */
           }
           QPushButton:hover {
           background-color: #f0f0f0; /* 鼠标悬停时的颜色 */
           }
           QPushButton:pressed {
           background-color: #dcdcdc; /* 按下时的背景颜色 */
           border: 0.1em solid #aaa; /* 按下时的边框颜色 */
           box-shadow: inset 0 0.08em 0.1em rgba(0, 0, 0, 0.4); /* 添加内阴影效果 */
           }
           """

# -------- 垂直浏览切片滑块 --------
def slice_slider_style_V():
    return """
           QSlider::groove:vertical {       /* 轨道 */
           border: 0.06em solid #5D5D5D;    /* 边框粗细、线型、颜色 */
           width: 0.5em;                    /* 宽度 */
           background: #404040;             /* 背景色 */
           border-radius: 0.25em;           /* 边框圆角 */
           margin: 0.1em 0;                 /* 轨道与控件边缘间距（外间距） */
           }

           QSlider::sub-page:vertical {     /* 已滑过部分（起点到当前滑块位置之间） */
           background: qlineargradient(x1:0, y1:1, x2:0, y2:0, stop:0 #3498DB, stop:0.5 #1ABC9C, stop:1 #2ECC71);
           border-radius: 0.25em;
           }

           QSlider::handle:vertical {       /* 手柄（滑块） */
           background: qradialgradient(cx:0.5, cy:0.5, radius:0.7, fx:0.4, fy:0.4, stop:0 white, stop:1 #E0E0E0);
           border: 0.08em solid #555555;
           height: 3.0em;
           width: 0.3em;
           margin: 0 -0.4em;    /* 负值表示允许手柄超出滑槽，会限制宽度 */
           border-radius: 0.6em;
           /* box-shadow: 0.06em 0.06em 0.12em rgba(0, 0, 0, 0.4); */
           }

           QSlider::handle:vertical:hover { /* hover=悬停时的效果 */
           background: qradialgradient(cx:0.5, cy:0.5, radius:0.7, fx:0.4, fy:0.4, stop:0 white, stop:1 #F0F0F0);
           border: 0.08em solid #3498DB;
           box-shadow: 0.08em 0.08em 0.15em rgba(0, 0, 0, 0.5);
           }

           QSlider::handle:vertical:pressed {   /* 按下时的效果 */
           background: qradialgradient(cx:0.5, cy:0.5, radius:0.7, fx:0.4, fy:0.4, stop:0 #E0E0E0, stop:1 white);
           border: 0.08em solid #2980B9;
           }

           QSlider::add-page:vertical {
           background: #505050;
           border-radius: 0.25em;
           }
           """

# -------- 状态栏 ---------
def status_bar_style():
    return """
           QStatusBar {
           background-color: #4F4F4F;   /* 深灰色 */
           color: #ecf0f1;
           border-top: 0.1em solid #34495e; /* 深灰青色 */
           padding: 0.1emx;
           }
           """

# -------- 金属伪影标记显示开关 --------
def mask_checkbox_style():
    return """
           QCheckBox {
           border: 0.08em solid gray; /* 边框厚度 线型 颜色 */
           font: 10pt;
           background-color: snow;
           border-radius: 0.5em;
           padding: 0.05em;
           margin: 0.08em;
           height: 1.5em;
           }
           """

# -------- 加载所有切片按钮 --------
def load_all_slices_button_style():
    return """
           QPushButton {
           background-color: white;
           color: black; /* 文字颜色 */
           font-size: 10pt;
           padding: 0.06em; /* 字和框的内边距 */
           border: 0.08em solid gray; /* 边框厚度 线型 颜色 */
           background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 white, stop:1 lightgray); /* 渐变填充 */
           margin: 0.4em;  /* 框周围的外边距 */
           height: 1.5em;
           transition: background-color 0.2s, padding 0.2s; /* 添加动画效果 */
           border-radius: 0.05em;
           }
           QPushButton:hover {
           background-color: #f0f0f0; /* 鼠标悬停时的颜色 */
           }
           QPushButton:pressed {
           background-color: #dcdcdc; /* 按下时的背景颜色 */
           border: 0.1em solid #aaa; /* 按下时的边框颜色 */
           box-shadow: inset 0 0.08em 0.1em rgba(0, 0, 0, 0.4); /* 添加内阴影效果 */
           }
           """

# -------- 窗宽位设置按钮 --------
def window_level_button_style():
    return """
           QPushButton {
           background-color: white;
           color: black;
           font-size: 10pt;
           padding: 0.04em;
           border: 0.08em solid gray;
           background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 white, stop:1 lightgray);
           margin: 0.5em;
           height: 1.5em;
           transition: background-color 0.2s, padding 0.2s;
           border-radius: 0.5em;
           }
           QPushButton:hover {
           background-color: #f0f0f0;
           }
           QPushButton:pressed {
           background-color: #dcdcdc;
           border: 0.1em solid #aaa;
           box-shadow: inset 0 0.08em 0.1em rgba(0, 0, 0, 0.4);
           }
           """

# -------- 层面信息(单元右下角) --------
def text_label_style():
    return """
           color: rgb(0, 0, 0);
           font-size: 12pt;
           margin: 0.3em;
           min-width: 2em;
           """

# ---- 进度条 ----
def eval_progress_dialog_style():
    return """
        QProgressDialog {
        font-size: 1em;
    }
    QProgressBar {
        border: 0.125em solid grey;
        border-radius: 0.3125em;
        text-align: center;
        height: 1.25em;
    }
    QProgressBar::chunk {
        background-color: #4CAF50;
        width: 0.625em;
    }
    """

######## slide_window.py ########
# -------- 质控问题按钮 --------
def issue_button_style():
    return """
           QPushButton {
           background-color: white;
           color: red; /* 文字颜色 */
           font-size: 12pt;  /* pt 单位适配不同显示器分辨率 */
           font-weight: bold; /* 设置字体加粗 */
           padding: 0.1em 0.2em; /* 字和框的内边距 */  /* 垂直 水平 */
           border: 0.08em solid gray; /* 边框厚度 线型 颜色 */
           border-radius: 0.5em; /* 圆角 */  /* 使用em确保圆角相对大小 */
           background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 white, stop:1 lightgray); /* 渐变填充 */
           margin: 0.15em;  /* 框周围的外边距 */
           min-height: 1.8em;
           min-width: 12em;
           transition: background-color 0.2s, padding 0.2s; /* 添加动画效果 */
           }
           QPushButton:hover {
           background-color: #f0f0f0; /* 鼠标悬停时的颜色 */
           }
           QPushButton:pressed {
           background-color: #dcdcdc; /* 按下时的背景颜色 */
           border: 0.1em solid #aaa; /* 按下时的边框颜色 */
           box-shadow: inset 0 0.1em 0.15em rgba(0, 0, 0, 0.4); /* 添加内阴影效果 */
           }
           """

# -------- 滑动窗口 --------
def slide_window_style():
    return """
           SlideWindow {
           background-color: rgba(240, 248, 255, 230);  /* 半透明背景 */
           border: 6pt solid #1E90FF;
           border-radius: 15pt;
           padding: 1em;
           }
           """

######## InfoWidget.py ########
# -------- 质控结果表格 --------
def result_table_style():
    return """
           QHeaderView::section {
           font-size: 16pt;
           font-weight: bold;           /* 加粗字体 */
           background-color: #A2B5CD;   /* 背景颜色为蓝色 */
           color: white;                /* 文字颜色为白色 */
           border: none;                /* 无边框 */
           }
           """

# -------- 质控结果表格外框 --------
def results_frame_style():
    return """
            QFrame {
                background-color: #A9A9A9;      /* 灰色背景 */
                border: 0.05em solid #4682b4;   /* 深蓝边框 */
                border-radius: 0.3em;
                margin: 0.05em;                 /* 外边界 */
                padding: 0.05em;                /* 内边界 */
            }
            """

# ------ 患者信息 ------
def info_style():
    return """
           QLabel {
               border: 0.08em solid gray; /* 边框厚度 线型 颜色 */
               border-radius: 0.1em;      /* 圆角 */
               background: #CFCFCF;          /* 填充色 */
               color: DimGray;              /* 文字颜色 */
               font-size: 12pt;
               font-weight: bold;
               padding: 0.2em;
               margin: 0.1em;
           }
           """

# ------ 患者信息边框 ------
def patient_label_style():
    return """
                QLabel {
                    border: 0.08em solid gray;
                    border-radius: 0.1em;
                    background: #CFCFCF;
                    color: DimGray;
                    font-size: 12pt;
                    font-weight: bold;
                    padding: 0.2em;
                    margin: 0.1em;
                }
            """

def button_style():
    return """
            QPushButton {
                background-color: #A2B5CD;   /* 浅蓝色背景 */
                color: #2b2b2b;              /* 深灰色字体 */
                border: none;
                border-radius: 10px;         /* 圆角 */
                padding: 8px 16px;
                font-size: 20px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #89a9c7;   /* 悬停时稍微深一点的蓝色 */
            }
            QPushButton:pressed {
                background-color: #5a7ea2;   /* 按下时更深的蓝色 */
                padding: 9px 15px 7px 17px;  /* 微调内边距，制造按下效果 */
            }
            QPushButton:checked {
                background-color: #5a7ea2;   /* 选中状态与按下相同 */
                border: 2px solid #3a5e82;   /* 选中时添加边框 */
            }
            """

# -------- 重新载入图像、检视完毕等交互按钮 --------
def interact_button_style():
    return """
           QPushButton {
               background-color: white;
               color: black; /* 文字颜色 */
               font-size: 12pt;  /* pt 单位适配不同显示器分辨率 */
               font-weight: bold; /* 设置字体加粗 */
               padding: 0.6em 1.2em; /* 字和框的内边距 */  /* 垂直 水平 */
               border: 0.08em solid gray; /* 边框厚度 线型 颜色 */
               border-radius: 0.3em; /* 圆角 */  /* 使用em确保圆角相对大小 */
               background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 white, stop:1 lightgray); /* 渐变填充 */
               margin: 0.2em;  /* 框周围的外边距 */
               min-height: 1em;
               transition: background-color 0.2s, padding 0.2s; /* 添加动画效果 */
           }
           QPushButton:hover {
               background-color: #f0f0f0; /* 鼠标悬停时的颜色 */
           }
           QPushButton:pressed {
               background-color: #dcdcdc; /* 按下时的背景颜色 */
               border: 1.5pt solid #aaa; /* 按下时的边框颜色 */
               box-shadow: inset 0 0.08em 0.15em rgba(0, 0, 0, 0.4); /* 添加内阴影效果 */
           }
           """

######## MPR_view.py ########
# -------- 患者信息 --------
def info_label_style():
    return """
           QLabel {
                   background-color: transparent;  /* 设置背景为透明 */
                   color: #EEB4B4;                 /* 字体颜色保持粉红色 */
                   font-weight: bold;              /* 加粗字体 */
                   font-size: 16px;                
                   padding: 0.25em;                /* 保留内边距 */
                   border: none;                   /* 移除边框 */
               }
           """

# -------- 多视图容器 --------
def mpr_container_style():
    return """
           background-color: black;
           margin: 0.1em;
           padding: 0.1em;
           """

# -------- 单视图容器 --------
def single_container_style():
    return """
           background-color: black;
           margin: 0.1em;
           padding: 0.1em;
           """

######## Aorta 分系统 ########
# -------- 主动脉结果滑窗外框 --------
def aorta_slide_window_style():
    return """
           AortaSlideWindow {
               background-color: rgba(240, 248, 255, 230);
               border: 0.4em solid #1E90FF;
               border-radius: 0.9em;
               padding: 0.8em;
           }
           QLabel#aorta_slide_title {
               background: transparent;
               border: none;
               color: #16324f;
               font-size: 1.25em;
               font-weight: bold;
           }
           """

# -------- 主动脉结果滑窗表格（浅蓝/灰交替） --------
def aorta_slide_table_style():
    return """
           QTableWidget#aorta_slide_table {
               background-color: #D9D9D9;
               color: #1b1b1b;
               gridline-color: #B8C7D9;
               border: 0.08em solid #4682b4;
               border-radius: 0.2em;
               font-size: 0.95em;
               font-weight: bold;
               selection-background-color: #A2B5CD;
               selection-color: white;
           }
           QTableWidget#aorta_slide_table::item {
               padding: 0.08em 0.2em;
           }
           QTableWidget#aorta_slide_table QHeaderView::section {
               background-color: #A2B5CD;
               color: white;
               font-size: 0.95em;
               font-weight: bold;
               border: none;
               padding: 0.25em 0.2em;
           }
           """

# -------- 主动脉结果滑窗按钮 --------
def aorta_slide_button_style():
    return """
           QPushButton {
               background-color: white;
               color: red;
               font-size: 1em;
               font-weight: bold;
               padding: 0.3em 0.5em;
               border: 0.06em solid gray;
               border-radius: 0.4em;
               background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                           stop:0 white, stop:1 lightgray);
               min-height: 1.8em;
               min-width: 0em;
           }
           QPushButton:hover {
               background-color: #f0f0f0;
           }
           QPushButton:pressed {
               background-color: #dcdcdc;
               border: 0.08em solid #aaa;
           }
           """
