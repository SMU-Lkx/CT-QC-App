# AppV4_Cloud/UI_components.py
"""
UI组件创建函数
"""
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QGridLayout, QHBoxLayout
from PyQt5.QtCore import Qt
from MPR_view import MPRView, SingleView


def create_mpr_container(view: MPRView) -> QWidget:
    """为多平面视图创建容器"""
    container = QWidget()
    container.setStyleSheet("""
        QWidget {
            background-color: #000000;
            border: 1px solid #333333;
            border-radius: 3px;
        }
    """)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(5, 5, 5, 5)
    layout.setAlignment(Qt.AlignCenter)
    layout.addWidget(view)
    return container


def create_single_container(view: SingleView) -> QWidget:
    """给单视图用的容器：左侧图像 + 右侧滑块"""
    container = QWidget()
    container.setStyleSheet("""
        QWidget {
            background-color: #000000;
            border: 1px solid #333333;
            border-radius: 3px;
        }
    """)
    hlay = QHBoxLayout(container)
    hlay.setContentsMargins(5, 5, 5, 5)
    hlay.setSpacing(2)

    # 左侧放图像
    hlay.addWidget(view, 1)

    # 右侧放滑块
    hlay.addWidget(view.slider, 0)

    return container


def create_mpr_page(mpr_views: dict) -> QWidget:
    """组装多视图页面"""
    page_mpr = QWidget()
    grid_mpr = QGridLayout(page_mpr)
    grid_mpr.setSpacing(2)
    grid_mpr.setContentsMargins(0, 0, 0, 0)

    # 创建三视图容器并放入网格中
    grid_mpr.addWidget(create_mpr_container(mpr_views["sag"]), 0, 0)
    grid_mpr.addWidget(create_mpr_container(mpr_views["cor"]), 0, 1)
    grid_mpr.addWidget(create_mpr_container(mpr_views["mip"]), 1, 0)
    grid_mpr.addWidget(create_mpr_container(mpr_views["axi"]), 1, 1)

    # 行/列均分
    grid_mpr.setRowStretch(0, 1)
    grid_mpr.setRowStretch(1, 1)
    grid_mpr.setColumnStretch(0, 1)
    grid_mpr.setColumnStretch(1, 1)

    return page_mpr


def create_single_pages(single_views: dict) -> dict:
    """组装单视图页面"""
    single_pages = {}
    for name in ("axi", "sag", "cor"):
        p = QWidget()
        lay = QVBoxLayout(p)
        lay.setContentsMargins(0, 0, 0, 0)
        view = single_views[name]
        container = create_single_container(view)
        lay.addWidget(container)
        single_pages[name] = p

    return single_pages