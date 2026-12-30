# coding=utf-8
# AppV4_Cloud/AortaFunction.py
"""
主动脉夹层诊断分系统功能函数（V4）

本阶段（第一部分：分割功能实现与接口对接）包含：
- 手动选择扫描目录下的病例（仅接受 CHEST）并加载
- MPR 多视图/单视图显示、十字线联动、缩放/平移/重置、窗宽窗位、掩码开关
- 主动脉分割后台线程、进度展示、2D 掩码叠加与 3D VTK 重建
"""
import logging
import os

import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtWidgets import (QApplication, QDialog, QVBoxLayout, QFormLayout, QLineEdit,
                             QHBoxLayout, QPushButton, QDialogButtonBox, QProgressDialog,
                             QMessageBox, QTableWidget, QTableWidgetItem, QAbstractItemView,
                             QLabel, QHeaderView)

from NiiProcessor import preprocess_nii_data, get_slice_fast
from AortaDataLoader import (list_aorta_cases, load_aorta_case,
                             AortaDataError, NonChestDataError, NoValidSeriesError)
from AortaSegmentation import (AortaSegmentationThread, get_seg_mode_description,
                               get_aorta_failure_logger)
from AortaClassification import (AortaClassificationThread, AORTA_CLASS_NAMES)

logger = logging.getLogger(__name__)


class AortaCaseSelectDialog(QDialog):
    """扫描目录病例选择对话框"""

    def __init__(self, cases, parent=None):
        super().__init__(parent)
        self.cases = cases or []
        self.selected_case = None
        self.setWindowTitle("选择 CHEST 病例")
        self.resize(1400, 600)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"扫描目录下共发现 {len(self.cases)} 个病例目录，请选择需要加载的病例："))

        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(["文件夹名", "患者姓名", "患者编号", "检查日期", "检查描述", "切片数"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        for col in (0, 1, 2, 3, 5):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)
        layout.addWidget(self.table)

        for case in self.cases:
            row = self.table.rowCount()
            self.table.insertRow(row)
            values = [
                case.get('folder_name', ''),
                case.get('patient_name', ''),
                case.get('patient_id', ''),
                case.get('study_date', ''),
                case.get('study_description', ''),
                str(case.get('slice_count', '')),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.UserRole, case)
                self.table.setItem(row, col, item)

        if self.cases:
            self.table.selectRow(0)
        self.table.doubleClicked.connect(self._on_accept)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _on_accept(self, *args):
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "请先选择一个病例")
            return
        item = self.table.item(row, 0)
        self.selected_case = item.data(Qt.UserRole) if item is not None else None
        if self.selected_case is not None:
            self.accept()


def _get_scan_dir(parent):
    """获取软件当前扫描目录"""
    app_manager = getattr(parent, 'app_manager', None)
    if app_manager is not None:
        scan_dir = getattr(app_manager, 'scan_dir', None)
        if scan_dir:
            return str(scan_dir)
    watcher = getattr(parent, 'series_watcher', None)
    if watcher is not None:
        scan_dir = getattr(watcher, 'scan_dir', None)
        if scan_dir:
            return str(scan_dir)
    return None


def on_aorta_file_clicked(parent):
    """文件按钮：列出扫描目录下的病例，选择后加载 CHEST 数据"""
    scan_dir = _get_scan_dir(parent)
    if not scan_dir or not os.path.isdir(scan_dir):
        QMessageBox.warning(parent, "警告", f"扫描目录不存在: {scan_dir}")
        return

    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        cases = list_aorta_cases(scan_dir)
    except Exception as e:
        logging.exception("[AortaFunction] 列出病例失败")
        QMessageBox.critical(parent, "错误", f"读取扫描目录失败:\n{e}")
        return
    finally:
        QApplication.restoreOverrideCursor()

    if not cases:
        QMessageBox.information(parent, "提示", f"扫描目录下未找到病例数据:\n{scan_dir}")
        return

    dialog = AortaCaseSelectDialog(cases, parent)
    if dialog.exec_() != QDialog.Accepted or not dialog.selected_case:
        return

    selected = dialog.selected_case
    try:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        case = load_aorta_case(
            study_dir=selected.get('study_dir'),
            study_uid=selected.get('study_uid') or None,
        )
    except NonChestDataError as e:
        QMessageBox.warning(parent, "非CHEST数据", f"{e}\n\n该分支只接受 CHEST 类型数据。")
        return
    except (NoValidSeriesError, AortaDataError) as e:
        QMessageBox.critical(parent, "加载失败", f"加载病例数据失败:\n{e}")
        return
    except Exception as e:
        logging.exception("[AortaFunction] 加载病例数据失败")
        QMessageBox.critical(parent, "加载失败", f"加载病例数据失败:\n{e}")
        return
    finally:
        QApplication.restoreOverrideCursor()

    try:
        apply_aorta_case(parent, case)
    except Exception as e:
        logging.exception("[AortaFunction] 初始化主动脉视图失败")
        QMessageBox.critical(parent, "错误", f"初始化视图失败:\n{e}")
        return

    QMessageBox.information(
        parent,
        "成功",
        f"成功加载 CHEST 数据\n病例文件夹: {case.folder_name}\n图像尺寸: {case.shape}"
    )


def apply_aorta_case(parent, case):
    """
    将标准化后的病例数据应用到主动脉页面并初始化视图。
    供手动加载以及后续数据库历史加载复用。
    """
    aorta_ui = parent.aorta_ui
    ww, wl = 400, 100
    processed_data = preprocess_nii_data(case.data, ww, wl)

    aorta_ui.data = case.data
    aorta_ui.processed_data = processed_data
    aorta_ui.WW = ww
    aorta_ui.WL = wl
    aorta_ui.mask_data = None
    aorta_ui.mask_visible = True
    aorta_ui.current_tool_mode = None
    aorta_ui.current_vox = None
    aorta_ui.original_spacing = case.spacing
    aorta_ui.file_path = case.study_dir
    aorta_ui.is_segmented = False
    aorta_ui.study_uid = case.study_uid
    aorta_ui.series_uid = case.series_uid
    aorta_ui.study_dir = case.study_dir
    aorta_ui.folder_name = case.folder_name
    aorta_ui.metadata = case.metadata

    if hasattr(aorta_ui, '_clear_diag_results'):
        aorta_ui._clear_diag_results()
    aorta_ui.classification_result = None

    for view in getattr(aorta_ui, 'single_views', {}).values():
        view.reset()

    clear_aorta_3d_views(parent)
    update_aorta_patient_info(parent, case.metadata)
    init_aorta_views(parent)


def init_aorta_views(parent, vox=None):
    """初始化主动脉页面所有视图，并连接信号"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.processed_data is None:
        return

    z, y, x = aorta_ui.processed_data.shape
    if vox is None:
        vox = [z // 2, y // 2, x // 2]

    z_idx, y_idx, x_idx = vox

    slice_axi = get_slice_fast(aorta_ui.processed_data, "axi", z_idx)
    slice_cor = get_slice_fast(aorta_ui.processed_data, "cor", y_idx)
    slice_sag = get_slice_fast(aorta_ui.processed_data, "sag", x_idx)

    aorta_ui.mpr_views['axi'].set_slice(slice_axi, "axi", aorta_ui.processed_data, z_idx)
    aorta_ui.mpr_views['cor'].set_slice(slice_cor, "cor", aorta_ui.processed_data, y_idx)
    aorta_ui.mpr_views['sag'].set_slice(slice_sag, "sag", aorta_ui.processed_data, x_idx)

    aorta_ui.single_views['axi'].set_slice(slice_axi, "axi", aorta_ui.processed_data, z_idx)
    aorta_ui.single_views['cor'].set_slice(slice_cor, "cor", aorta_ui.processed_data, y_idx)
    aorta_ui.single_views['sag'].set_slice(slice_sag, "sag", aorta_ui.processed_data, x_idx)

    for view in aorta_ui.mpr_views.values():
        if hasattr(view, 'set_window_info'):
            view.set_window_info(aorta_ui.WW, aorta_ui.WL)
    for view in aorta_ui.single_views.values():
        if hasattr(view, 'set_window_info'):
            view.set_window_info(aorta_ui.WW, aorta_ui.WL)

    for view in aorta_ui.mpr_views.values():
        if hasattr(view, 'set_crosshair'):
            view.set_crosshair(vox)
    for view in aorta_ui.single_views.values():
        view.set_crosshair(vox)

    if not getattr(aorta_ui, '_signals_connected', False):
        connect_aorta_signals(parent)
        aorta_ui._signals_connected = True

    aorta_ui.switch_view_mode("mpr")
    aorta_ui.current_vox = vox


def connect_aorta_signals(parent):
    """连接主动脉页面的视图信号"""
    for name, view in parent.aorta_ui.mpr_views.items():
        if name in ('axi', 'cor', 'sag'):
            view.crosshair_dragged.connect(lambda pos: update_aorta_mpr_views(parent, pos))
            view.slice_index_changed.connect(
                lambda plane, idx: on_aorta_mpr_slice_changed(parent, plane, idx)
            )

    for name, view in parent.aorta_ui.single_views.items():
        view.slice_index_changed.connect(
            lambda plane, idx: on_aorta_single_slice_changed(parent, plane, idx)
        )


def _build_mask_items(mask_data, plane, idx):
    """构建单个平面切片的掩码叠加项（显示用，坐标与 get_slice_fast 保持镜像一致）"""
    if mask_data is None:
        return None
    if plane == 'axi' and idx < mask_data.shape[0]:
        mask_slice = np.flipud(np.fliplr(mask_data[idx, :, :]))
    elif plane == 'sag' and idx < mask_data.shape[2]:
        mask_slice = np.flipud(np.fliplr(mask_data[:, :, idx]))
    elif plane == 'cor' and idx < mask_data.shape[1]:
        mask_slice = np.flipud(np.fliplr(mask_data[:, idx, :]))
    else:
        return None
    return [{'mask': mask_slice.astype(np.uint8), 'slice_idx': idx, 'color': [255, 0, 0, 1]}]


def update_aorta_mpr_views(parent, pos_vox):
    """更新所有 MPR 视图的十字线和切片"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.processed_data is None:
        return

    z_idx, y_idx, x_idx = pos_vox
    mask_data = getattr(aorta_ui, 'mask_data', None)
    mask_visible = getattr(aorta_ui, 'mask_visible', True)
    visible_mask = mask_data if mask_visible else None

    slice_axi = get_slice_fast(aorta_ui.processed_data, "axi", z_idx)
    slice_sag = get_slice_fast(aorta_ui.processed_data, "sag", x_idx)
    slice_cor = get_slice_fast(aorta_ui.processed_data, "cor", y_idx)

    mask_items_axi = _build_mask_items(visible_mask, 'axi', z_idx)
    mask_items_sag = _build_mask_items(visible_mask, 'sag', x_idx)
    mask_items_cor = _build_mask_items(visible_mask, 'cor', y_idx)

    aorta_ui.mpr_views['axi'].set_slice(
        slice_axi, "axi", aorta_ui.processed_data, z_idx,
        masks_2D=mask_items_axi, mask_3D=mask_data
    )
    aorta_ui.mpr_views['sag'].set_slice(
        slice_sag, "sag", aorta_ui.processed_data, x_idx,
        masks_2D=mask_items_sag, mask_3D=mask_data
    )
    aorta_ui.mpr_views['cor'].set_slice(
        slice_cor, "cor", aorta_ui.processed_data, y_idx,
        masks_2D=mask_items_cor, mask_3D=mask_data
    )

    for name, view in aorta_ui.mpr_views.items():
        if name in ('axi', 'cor', 'sag'):
            view.set_crosshair(pos_vox)
    for view in aorta_ui.single_views.values():
        view.set_crosshair(pos_vox)

    aorta_ui.current_vox = pos_vox


def on_aorta_mpr_slice_changed(parent, plane, new_idx):
    """处理 MPR 视图的切片变化"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.processed_data is None:
        return

    slice_data = get_slice_fast(aorta_ui.processed_data, plane, new_idx)
    if slice_data is None:
        return

    view = aorta_ui.mpr_views[plane]
    mask_data = getattr(aorta_ui, 'mask_data', None)
    mask_visible = getattr(aorta_ui, 'mask_visible', True)
    mask_items = _build_mask_items(mask_data if mask_visible else None, plane, new_idx)

    view.set_slice(slice_data, plane, aorta_ui.processed_data, new_idx,
                   masks_2D=mask_items, mask_3D=mask_data)
    view.set_mask_visible(mask_visible)

    if plane == 'axi':
        current_vox = [new_idx, view.crosshair_pos[1], view.crosshair_pos[2]]
    elif plane == 'cor':
        current_vox = [view.crosshair_pos[0], new_idx, view.crosshair_pos[2]]
    else:
        current_vox = [view.crosshair_pos[0], view.crosshair_pos[1], new_idx]

    update_aorta_mpr_views(parent, current_vox)


def on_aorta_single_slice_changed(parent, plane, new_idx):
    """处理单视图切片变化"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.processed_data is None:
        return

    current_vox = getattr(aorta_ui, 'current_vox', None)
    if current_vox is None:
        z, y, x = aorta_ui.processed_data.shape
        current_vox = [z // 2, y // 2, x // 2]
    else:
        current_vox = list(current_vox)

    if plane == 'axi':
        current_vox[0] = new_idx
    elif plane == 'cor':
        current_vox[1] = new_idx
    elif plane == 'sag':
        current_vox[2] = new_idx

    update_aorta_mpr_views(parent, current_vox)

    if aorta_ui.current_view_mode != 'mpr':
        slice_data = get_slice_fast(aorta_ui.processed_data, plane, new_idx)
        mask_data = getattr(aorta_ui, 'mask_data', None)
        mask_visible = getattr(aorta_ui, 'mask_visible', True)
        mask_items = _build_mask_items(mask_data if mask_visible else None, plane, new_idx)

        view = aorta_ui.single_views[plane]
        view.set_slice(slice_data, plane, aorta_ui.processed_data, new_idx,
                       masks_2D=mask_items, mask_3D=mask_data)
        view.set_mask_visible(mask_visible)
        view.set_crosshair(current_vox)


def on_aorta_zoom(parent, checked):
    """缩放模式"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.current_view_mode == 'mpr':
        if checked and hasattr(parent, 'ui_tab'):
            parent.ui_tab.action_aorta_zoom.setChecked(False)
        return

    if checked:
        aorta_ui.current_tool_mode = 'zoom'
        if hasattr(parent, 'ui_tab'):
            parent.ui_tab.action_aorta_pan.setChecked(False)
        for view in aorta_ui.single_views.values():
            view.setMouseMode('zoom')
    else:
        aorta_ui.current_tool_mode = None
        for view in aorta_ui.single_views.values():
            view.setMouseMode(None)


def on_aorta_pan(parent, checked):
    """平移模式"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.current_view_mode == 'mpr':
        if checked and hasattr(parent, 'ui_tab'):
            parent.ui_tab.action_aorta_pan.setChecked(False)
        return

    if checked:
        aorta_ui.current_tool_mode = 'pan'
        if hasattr(parent, 'ui_tab'):
            parent.ui_tab.action_aorta_zoom.setChecked(False)
        for view in aorta_ui.single_views.values():
            view.setMouseMode('pan')
    else:
        aorta_ui.current_tool_mode = None
        for view in aorta_ui.single_views.values():
            view.setMouseMode(None)


def on_aorta_reset(parent):
    """重置视图"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.current_view_mode == 'mpr':
        if aorta_ui.processed_data is not None:
            z, y, x = aorta_ui.processed_data.shape
            update_aorta_mpr_views(parent, [z // 2, y // 2, x // 2])
    else:
        current_plane = aorta_ui.current_view_mode
        view = aorta_ui.single_views[current_plane]
        view.reset()
        if aorta_ui.processed_data is not None:
            z, y, x = aorta_ui.processed_data.shape
            if current_plane == 'axi':
                new_idx = z // 2
            elif current_plane == 'cor':
                new_idx = y // 2
            elif current_plane == 'sag':
                new_idx = x // 2
            else:
                new_idx = 0
            on_aorta_single_slice_changed(parent, current_plane, new_idx)


def on_aorta_ww(parent):
    """窗宽窗位设置"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.processed_data is None:
        QMessageBox.warning(parent, "警告", "请先加载图像")
        return

    current_ww = getattr(aorta_ui, 'WW', 400)
    current_wl = getattr(aorta_ui, 'WL', 100)

    dialog = QDialog(parent)
    dialog.setWindowTitle("窗宽窗位设置")
    dialog.resize(300, 200)

    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    ww_edit = QLineEdit(str(current_ww))
    wl_edit = QLineEdit(str(current_wl))
    form.addRow("窗宽(WW):", ww_edit)
    form.addRow("窗位(WL):", wl_edit)
    layout.addLayout(form)

    presets = [
        ("软组织", 350, 50),
        ("骨骼", 1500, 300),
        ("肺部", 1500, -600),
        ("脑部", 100, 40),
        ("默认", 400, 100),
    ]
    preset_layout = QHBoxLayout()
    for name, w, c in presets:
        btn = QPushButton(name)
        btn.clicked.connect(lambda _, w=w, c=c: (ww_edit.setText(str(w)), wl_edit.setText(str(c))))
        preset_layout.addWidget(btn)
    layout.addLayout(preset_layout)

    btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    btns.accepted.connect(dialog.accept)
    btns.rejected.connect(dialog.reject)
    layout.addWidget(btns)

    if dialog.exec_() == QDialog.Accepted:
        try:
            new_ww = int(ww_edit.text())
            new_wl = int(wl_edit.text())
            aorta_ui.WW = new_ww
            aorta_ui.WL = new_wl
            aorta_ui.processed_data = preprocess_nii_data(aorta_ui.data, new_ww, new_wl)

            for view in aorta_ui.mpr_views.values():
                if hasattr(view, 'set_window_info'):
                    view.set_window_info(new_ww, new_wl)
            for view in aorta_ui.single_views.values():
                if hasattr(view, 'set_window_info'):
                    view.set_window_info(new_ww, new_wl)

            current_vox = getattr(aorta_ui, 'current_vox', None)
            if current_vox is None:
                z, y, x = aorta_ui.processed_data.shape
                current_vox = [z // 2, y // 2, x // 2]
            update_aorta_mpr_views(parent, current_vox)
            update_aorta_single_views(parent, current_vox)
        except ValueError:
            QMessageBox.warning(parent, "错误", "请输入有效的数值！")


def on_aorta_mask(parent):
    """切换掩码可见性"""
    aorta_ui = parent.aorta_ui
    if not hasattr(aorta_ui, 'mask_data') or aorta_ui.mask_data is None:
        QMessageBox.information(parent, "提示", "没有加载掩码")
        return

    aorta_ui.mask_visible = not getattr(aorta_ui, 'mask_visible', True)
    for view in aorta_ui.mpr_views.values():
        if hasattr(view, 'set_mask_visible'):
            view.set_mask_visible(aorta_ui.mask_visible)
    for view in aorta_ui.single_views.values():
        view.set_mask_visible(aorta_ui.mask_visible)


def update_aorta_single_views(parent, pos_vox):
    """更新所有单视图的切片数据（用于窗宽窗位切换后刷新）"""
    aorta_ui = parent.aorta_ui
    if aorta_ui.processed_data is None:
        return

    mask_data = getattr(aorta_ui, 'mask_data', None)
    mask_visible = getattr(aorta_ui, 'mask_visible', True)
    for plane, view in aorta_ui.single_views.items():
        if plane == 'axi':
            idx = pos_vox[0]
        elif plane == 'cor':
            idx = pos_vox[1]
        elif plane == 'sag':
            idx = pos_vox[2]
        else:
            continue
        slice_data = get_slice_fast(aorta_ui.processed_data, plane, idx)
        mask_items = _build_mask_items(mask_data if mask_visible else None, plane, idx)
        view.set_slice(slice_data, plane, aorta_ui.processed_data, idx,
                       masks_2D=mask_items, mask_3D=mask_data)
        view.set_window_info(aorta_ui.WW, aorta_ui.WL)


def update_aorta_patient_info(parent, metadata):
    """更新主动脉页面的患者信息标签"""
    aorta_ui = parent.aorta_ui

    patient_name = metadata.get('PatientName', '未知')
    patient_id = metadata.get('PatientID', '未知')
    study_date = metadata.get('StudyDate', 'N/A')
    study_time = metadata.get('StudyTime', 'N/A')

    if len(study_date) == 8 and study_date.isdigit():
        study_date = f"{study_date[:4]}-{study_date[4:6]}-{study_date[6:8]}"
    if len(study_time) >= 6 and study_time[:6].isdigit():
        study_time = f"{study_time[:2]}:{study_time[2:4]}:{study_time[4:6]}"

    aorta_ui.patient_name_label.setText(f"患者姓名：\n{patient_name}")
    aorta_ui.patient_id_label.setText(f"患者编号：\n{patient_id}")
    aorta_ui.patient_date_label.setText(f"检查日期：\n{study_date}")
    aorta_ui.patient_time_label.setText(f"检查时间：\n{study_time}")


# ==================== 分割功能 ====================

def on_aorta_segmentation(parent):
    """“分割主动脉”按钮回调：检测环境 → 确认 → 后台推理 → 结果展示"""
    aorta_ui = parent.aorta_ui
    if getattr(aorta_ui, 'data', None) is None:
        QMessageBox.warning(parent, "警告", "请先加载图像数据！")
        return

    spacing = getattr(aorta_ui, 'original_spacing', np.array([1.0, 1.0, 1.0]))
    try:
        mode_desc = get_seg_mode_description(aorta_ui.data, spacing)
    except Exception as e:
        logging.exception("[AortaFunction] 获取分割运行模式失败")
        QMessageBox.critical(parent, "错误", f"加载主动脉分割模型失败:\n{e}")
        return

    info_text = f"将使用 {mode_desc} 模式进行分割，可能需要一段时间，确定继续？"
    reply = QMessageBox.question(parent, "确认分割", info_text,
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
    if reply != QMessageBox.Yes:
        return

    progress_dlg = QProgressDialog("正在预处理...", "取消", 0, 100, parent)
    progress_dlg.setWindowTitle("主动脉分割")
    progress_dlg.setWindowModality(Qt.WindowModal)
    progress_dlg.setMinimumDuration(0)
    progress_dlg.setValue(0)
    progress_dlg.setCancelButton(None)

    thread = AortaSegmentationThread(aorta_ui.data, spacing, parent)
    aorta_ui._seg_thread = thread

    def on_progress(cur, tot, msg):
        if progress_dlg.maximum() != tot:
            progress_dlg.setMaximum(max(1, tot))
        progress_dlg.setValue(cur)
        progress_dlg.setLabelText(msg)

    def on_finished(mask):
        progress_dlg.close()
        aorta_ui._seg_thread = None
        if mask is None:
            return

        mask = np.ascontiguousarray(mask.astype(np.uint8))
        logging.info("[AortaFunction] 主动脉分割完成: shape=%s, unique=%s",
                     mask.shape, np.unique(mask).tolist())
        aorta_ui.mask_data = mask
        aorta_ui.mask_visible = True
        aorta_ui.is_segmented = True
        # 新的分割结果意味着旧分类结果失效，清空诊断显示
        if hasattr(aorta_ui, '_clear_diag_results'):
            aorta_ui._clear_diag_results()
        aorta_ui.classification_result = None

        current_vox = getattr(aorta_ui, 'current_vox', None)
        if current_vox is None and aorta_ui.processed_data is not None:
            z, y, x = aorta_ui.processed_data.shape
            current_vox = [z // 2, y // 2, x // 2]
        if current_vox is not None:
            update_aorta_mpr_views(parent, current_vox)

        QTimer.singleShot(0, lambda: update_aorta_3d_views(parent))
        QMessageBox.information(parent, "完成", "主动脉分割完成！")

    def on_error(err_msg):
        progress_dlg.close()
        aorta_ui._seg_thread = None
        failure_logger = get_aorta_failure_logger()
        failure_logger.record_failure(
            study_uid=getattr(aorta_ui, 'study_uid', None),
            folder_name=getattr(aorta_ui, 'folder_name', None),
            stage="分割失败",
            reason=err_msg,
        )
        QMessageBox.critical(
            parent,
            "分割失败",
            f"分割过程出错:\n{err_msg}\n\n日志文件: {failure_logger.log_path}"
        )

    thread.progress.connect(on_progress)
    thread.succeeded.connect(on_finished)
    thread.failed.connect(on_error)
    thread.start()


# ==================== 疾病分类诊断 ====================

def _get_result_value(result, key, default=None):
    """同时兼容 AortaClassificationResult 对象与字典"""
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)


def apply_aorta_diagnosis_result(aorta_ui, result):
    """
    将三分类结果展示到主动脉页面（供手动诊断与后续数据库历史回显复用）。

    分类模型类别顺序（与 V3 保持一致）：
    - class 0 = 阴性
    - class 1 = 主动脉夹层
    - class 2 = 主动脉瘤

    界面标签对应关系：
    - label_prob_A        -> 主动脉夹层（class 1）
    - label_prob_B        -> 阴性（class 0）
    - label_prob_aneurysm -> 主动脉瘤（class 2）
    - label_summary_value -> 概率最高类别名称
    """
    prob0 = float(_get_result_value(result, 'prob_class_0', 0.0))
    prob1 = float(_get_result_value(result, 'prob_class_1', 0.0))
    prob2 = float(_get_result_value(result, 'prob_class_2', 0.0))
    predicted = int(_get_result_value(result, 'predicted_class', -1))
    class_name = _get_result_value(result, 'class_name', None)

    if predicted < 0:
        probs = [prob0, prob1, prob2]
        predicted = int(np.argmax(probs))
    if not class_name:
        class_name = AORTA_CLASS_NAMES.get(predicted, '未知')

    aorta_ui.label_prob_A.setText(f"{prob1 * 100:.1f}%")
    aorta_ui.label_prob_B.setText(f"{prob0 * 100:.1f}%")
    aorta_ui.label_prob_aneurysm.setText(f"{prob2 * 100:.1f}%")
    aorta_ui.label_summary_value.setText(str(class_name))
    aorta_ui.classification_result = result


def on_aorta_diagnose(parent):
    """“疾病诊断”按钮回调：需先完成分割，再后台运行三分类模型并展示结果"""
    aorta_ui = parent.aorta_ui
    if getattr(aorta_ui, 'data', None) is None:
        QMessageBox.warning(parent, "警告", "请先加载图像数据！")
        return

    if not getattr(aorta_ui, 'is_segmented', False) or getattr(aorta_ui, 'mask_data', None) is None:
        QMessageBox.information(
            parent,
            "提示",
            "尚未完成主动脉分割，请先点击“分割主动脉”按钮完成分割后再进行疾病诊断。"
        )
        return

    progress_dlg = QProgressDialog("正在加载模型并预测...", "取消", 0, 0, parent)
    progress_dlg.setWindowTitle("疾病诊断")
    progress_dlg.setWindowModality(Qt.WindowModal)
    progress_dlg.setMinimumDuration(0)
    progress_dlg.setCancelButton(None)

    thread = AortaClassificationThread(aorta_ui.data, aorta_ui.mask_data, parent)
    aorta_ui._cls_thread = thread

    def on_progress(msg):
        if msg:
            progress_dlg.setLabelText(msg)

    def on_finished(result):
        progress_dlg.close()
        aorta_ui._cls_thread = None
        apply_aorta_diagnosis_result(aorta_ui, result)
        logger.info(
            "[AortaFunction] 疾病诊断完成: predicted=%s (p0=%.3f, p1=%.3f, p2=%.3f)",
            _get_result_value(result, 'class_name', ''),
            float(_get_result_value(result, 'prob_class_0', 0.0)),
            float(_get_result_value(result, 'prob_class_1', 0.0)),
            float(_get_result_value(result, 'prob_class_2', 0.0)),
        )

    def on_error(err_msg):
        progress_dlg.close()
        aorta_ui._cls_thread = None
        failure_logger = get_aorta_failure_logger()
        failure_logger.record_failure(
            study_uid=getattr(aorta_ui, 'study_uid', None),
            folder_name=getattr(aorta_ui, 'folder_name', None),
            stage="分类失败",
            reason=err_msg,
        )
        QMessageBox.critical(
            parent,
            "诊断失败",
            f"诊断过程出错:\n{err_msg}\n\n日志文件: {failure_logger.log_path}"
        )

    thread.progress.connect(on_progress)
    thread.succeeded.connect(on_finished)
    thread.failed.connect(on_error)
    thread.start()


# ==================== VTK 3D 重建函数 ====================

def build_aorta_surfaces(mask, spacing):
    """
    从主动脉分割mask构建VTK表面网格（真腔和假腔分离）
    mask : (Z,Y,X) uint8, 0=背景, 1=真腔, 2=假腔
    spacing : (sp_z, sp_y, sp_x)
    返回 (true_polydata, false_polydata, center)
    """
    import vtk
    from vtkmodules.util import numpy_support

    if mask is None:
        raise ValueError("mask is None")
    if mask.ndim != 3:
        raise ValueError(f"mask必须为3D，当前shape={mask.shape}")

    mask = np.asarray(mask)
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    if np.any(mask > 2):
        raise ValueError(f"mask不是label map，unique={np.unique(mask)[:20]}")

    nz, ny, nx = mask.shape
    sp_z, sp_y, sp_x = map(float, spacing)

    vtk_img = vtk.vtkImageData()
    vtk_img.SetDimensions(nx, ny, nz)
    vtk_img.SetSpacing(sp_x, sp_y, sp_z)
    vtk_img.SetOrigin(0.0, 0.0, 0.0)
    vtk_img.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)

    vtk_data = np.ascontiguousarray(np.transpose(mask, (2, 1, 0)))
    flat = vtk_data.ravel(order='F')
    vtk_arr = numpy_support.numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_img.GetPointData().SetScalars(vtk_arr)

    def _make_surface(value):
        mc = vtk.vtkDiscreteMarchingCubes()
        mc.SetInputData(vtk_img)
        mc.SetValue(0, value)
        mc.Update()

        smooth = vtk.vtkWindowedSincPolyDataFilter()
        smooth.SetInputConnection(mc.GetOutputPort())
        smooth.SetNumberOfIterations(20)
        smooth.BoundarySmoothingOff()
        smooth.FeatureEdgeSmoothingOff()
        smooth.SetPassBand(0.1)
        smooth.NonManifoldSmoothingOn()
        smooth.NormalizeCoordinatesOn()
        smooth.Update()

        clean = vtk.vtkCleanPolyData()
        clean.SetInputConnection(smooth.GetOutputPort())
        clean.Update()
        if clean.GetOutput().GetNumberOfPoints() > 0:
            return clean.GetOutput()
        return mc.GetOutput()

    poly_true = _make_surface(1)
    poly_false = _make_surface(2)
    center = [nx * sp_x / 2.0, ny * sp_y / 2.0, nz * sp_z / 2.0]
    return poly_true, poly_false, center


def _setup_aorta_renderer(renderer, polydata_true, polydata_false, center):
    """为VTK renderer设置主动脉表面场景"""
    import vtk

    renderer.RemoveAllViewProps()
    renderer.Clear()

    if polydata_true.GetNumberOfPoints() > 0:
        normals1 = vtk.vtkPolyDataNormals()
        normals1.SetInputData(polydata_true)
        normals1.ComputePointNormalsOn()
        normals1.SplittingOff()
        normals1.Update()

        mapper1 = vtk.vtkPolyDataMapper()
        mapper1.SetInputData(normals1.GetOutput())
        mapper1.SetScalarVisibility(False)
        actor1 = vtk.vtkActor()
        actor1.SetMapper(mapper1)
        actor1.GetProperty().SetColor(0.8, 0.2, 0.2)
        renderer.AddActor(actor1)

    if polydata_false.GetNumberOfPoints() > 0:
        normals2 = vtk.vtkPolyDataNormals()
        normals2.SetInputData(polydata_false)
        normals2.ComputePointNormalsOn()
        normals2.SplittingOff()
        normals2.Update()

        mapper2 = vtk.vtkPolyDataMapper()
        mapper2.SetInputData(normals2.GetOutput())
        mapper2.SetScalarVisibility(False)
        actor2 = vtk.vtkActor()
        actor2.SetMapper(mapper2)
        actor2.GetProperty().SetColor(0.2, 0.8, 0.2)
        actor2.GetProperty().SetOpacity(0.5)
        renderer.AddActor(actor2)

    bounds = polydata_true.GetBounds()
    if bounds[1] <= bounds[0] and polydata_false.GetNumberOfPoints() > 0:
        bounds = polydata_false.GetBounds()
    max_dim = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    if max_dim < 1.0:
        max_dim = 100.0

    axis_len = max_dim * 0.15
    axes = vtk.vtkAxesActor()
    axes.SetTotalLength(axis_len, axis_len, axis_len)
    axes.SetPosition(center)
    axes.SetXAxisLabelText("X")
    axes.SetYAxisLabelText("Y")
    axes.SetZAxisLabelText("Z")
    axes.GetXAxisTipProperty().SetColor(1, 0, 0)
    axes.GetYAxisTipProperty().SetColor(0, 1, 0)
    axes.GetZAxisTipProperty().SetColor(0, 0, 1)
    renderer.AddActor(axes)

    camera = renderer.GetActiveCamera()
    camera.SetPosition(center[0] + max_dim * 2.0, center[1] + max_dim, center[2] + max_dim)
    camera.SetFocalPoint(center)
    camera.SetViewUp(0, 0, 1)
    renderer.ResetCamera()
    renderer.ResetCameraClippingRange()


def clear_aorta_3d_views(parent):
    """清空主动脉3D视图（切换病例时调用，避免残留上一病例模型）"""
    aorta_ui = getattr(parent, 'aorta_ui', None)
    if aorta_ui is None:
        return

    renderer = getattr(aorta_ui, 'mpr_3d_renderer', None)
    if renderer is not None:
        try:
            renderer.RemoveAllViewProps()
            renderer.Clear()
            view_3d = aorta_ui.mpr_views.get('3d')
            if view_3d is not None:
                view_3d.GetRenderWindow().Render()
        except Exception:
            logging.debug("[AortaFunction] 清空MPR 3D视图失败", exc_info=True)

    renderer = getattr(aorta_ui, 'full_3d_renderer', None)
    if renderer is not None:
        try:
            renderer.RemoveAllViewProps()
            renderer.Clear()
            full_view = getattr(aorta_ui, 'full_3d_view', None)
            if full_view is not None:
                full_view.GetRenderWindow().Render()
        except Exception:
            logging.debug("[AortaFunction] 清空全屏3D视图失败", exc_info=True)


def update_aorta_3d_views(parent):
    """分割完成后更新主动脉3D VTK视图（MPR左下角 + 全屏）"""
    aorta_ui = parent.aorta_ui
    mask = getattr(aorta_ui, 'mask_data', None)
    spacing = getattr(aorta_ui, 'original_spacing', None)
    if mask is None or spacing is None:
        return

    true_pd, false_pd, center = build_aorta_surfaces(mask, spacing)

    if getattr(aorta_ui, 'mpr_3d_renderer', None) is not None:
        _setup_aorta_renderer(aorta_ui.mpr_3d_renderer, true_pd, false_pd, center)
        view_3d = aorta_ui.mpr_views.get('3d')
        if view_3d is not None:
            view_3d.GetRenderWindow().Render()

    if getattr(aorta_ui, 'full_3d_renderer', None) is not None:
        _setup_aorta_renderer(aorta_ui.full_3d_renderer, true_pd, false_pd, center)
        full_view = getattr(aorta_ui, 'full_3d_view', None)
        if full_view is not None:
            full_view.GetRenderWindow().Render()
