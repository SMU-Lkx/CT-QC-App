# coding=utf-8
# AppV3_Xinyi/InfoWidget.py
"""
展示患者信息。
"""
import datetime
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import QLabel, QGridLayout, QFrame, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, \
    QCheckBox, QApplication
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QHBoxLayout, QSizePolicy
from StyleManager import *   # 导入样式
from DcmProcessor import *
from pathlib import Path


def format_date(date_str):
    """格式化日期"""
    if date_str == 'N/A':
        return 'N/A'
    try:
        date_obj = datetime.datetime.strptime(date_str, "%Y%m%d")
        return date_obj.strftime("%Y年%m月%d日")
    except ValueError:
        return 'Invalid Date'


def format_time(time_str):
    """格式化时间"""
    if time_str == 'N/A':
        return 'N/A'
    try:
        # 去掉小数部分
        time_str = time_str.split('.')[0]
        time_obj = datetime.datetime.strptime(time_str, "%H%M%S")
        return time_obj.strftime("%H:%M:%S")
    except ValueError:
        return 'Invalid Time'


def format_title(key):
    """格式化检查项目名称"""
    key_mapping = {
        'HEAD_MissArea_Top':    '颅顶区域',
        'HEAD_MissArea_Mid':    '颅中区域',
        'HEAD_MissArea_Bot':    '颅底区域',
        'HEAD_MissAlign':       '颅脑摆位',
        'HEAD_MotionArti':      '运动伪影',

        'CHEST_MissArea_Top':   '肺尖区域',
        'CHEST_MissArea_Bot':   '肺底区域',
        'CHEST_MissAlign':      '胸部摆位',
        'CHEST_MotionArti_Bdy': '躯体伪影',
        'CHEST_MotionArti_Bth': '呼吸伪影',

        'MetalArti':            '金属伪影',
    }
    return key_mapping.get(key, key)


def format_result(key):
    """格式化检查结果"""
    key_mapping = {
        'HEAD_MissingTop':      '漏扫颅顶',
        'HEAD_MissingMid':      '漏扫颅中',
        'HEAD_MissingBot':      '漏扫颅底',
        'HEAD_MissingAlign':    '摆位不正',
        'HEAD_MotionArtifact':  '运动伪影',

        'CHEST_MissingTop':     '漏扫肺尖',
        'CHEST_MissingBot':     '漏扫肺底',
        'CHEST_MissingAlign':   '摆位不正',
        'CHEST_BodyMotion':     '躯体伪影',
        'BreathMotion':         '呼吸伪影',

        'MetalArtifact':        '金属伪影',

        'Norm':                 '正常',
        'N/A':                  'N/A',
    }
    return key_mapping.get(key, key)


class InfoWidget(QWidget):
    # 添加信号
    issue_clicked = pyqtSignal(str)     # 发射问题键
    reload_finished = pyqtSignal(dict)  # 图像重载完成

    def __init__(self, parent=None, app_manager=None):
        super().__init__(parent)
        self.app_manager = app_manager
        self.main_window = parent

        # 创建布局
        self.main_layout = QVBoxLayout(self)  # 使用self作为父对象
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        # 一次创建所有UI组件
        self._create_ui_components()

        # 连接到DataManager的信号
        self.data_manager = app_manager.data_manager
        logging.debug(f"[InfoWidget-__init__] 连接到DataManager的信号")
        self.data_manager.info_updated.connect(self.on_info_updated)

        # 用初始数据更新UI
        info_data = self.data_manager.get_info_widget_data()
        logging.debug(f"[InfoWidget-__init__] 获取初始info_data: {info_data}")
        logging.debug(f"[InfoWidget-__init__] 初始is_placeholder: {info_data.get('is_placeholder', True)}")
        self._update_ui_with_data(info_data)

    def _create_ui_components(self):
        """一次性创建所有UI组件"""
        # -------- 标题 --------
        self.info_label = QLabel("患者信息")
        info_font = QFont("Microsoft YaHei", 14, QFont.Bold)
        self.info_label.setFont(info_font)
        # self.info_label.setStyleSheet("color: #ecf0f1; border: none; background-color: transparent;")
        self.info_label.setStyleSheet(results_frame_style())
        self.info_label.setAlignment(Qt.AlignCenter)
        self.main_layout.addWidget(self.info_label)

        # -------- 患者信息网格 --------
        self.Info_grid_layout = QGridLayout()
        self.main_layout.addLayout(self.Info_grid_layout)

        # 创建4个患者信息标签（占位）
        self.patient_labels = []
        for i in range(4):
            label = QLabel()
            label.setStyleSheet(patient_label_style())
            label.setMinimumHeight(25)
            label.setWordWrap(True)
            self.patient_labels.append(label)

        # 添加到网格布局
        positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
        for i, pos in enumerate(positions):
            self.Info_grid_layout.addWidget(self.patient_labels[i], *pos)

        # -------- 检查结果表格 --------
        self.results_frame = QFrame()
        self.results_frame.setStyleSheet(results_frame_style())

        table_layout = QVBoxLayout()
        table_layout.setContentsMargins(0, 0, 0, 0)  # 减少边距
        table_layout.setSpacing(0)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(3)
        self.results_table.setHorizontalHeaderLabels(["检查项目", "结果", "概率/(占比)"])
        self.results_table.horizontalHeader().setStyleSheet(result_table_style())
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setRowCount(0)  # 初始行数

        # 设置表格固定尺寸策略，保持布局稳定
        self.results_table.setSizePolicy(
            QSizePolicy.Expanding,  # 横向可伸缩
            QSizePolicy.Expanding  # 纵向固定高度
        )
        self.results_table.setMinimumHeight(120)  # 最小高度
        # 设置表格的一些属性以更好地填充空间
        self.results_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)  # 需要时显示滚动条
        self.results_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # 设置交替行颜色
        self.results_table.setAlternatingRowColors(True)

        # 设置表格的选择行为
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.setSelectionMode(QTableWidget.SingleSelection)

        # 连接单元格点击信号
        self.results_table.cellClicked.connect(self.on_table_cell_clicked)

        table_layout.addWidget(self.results_table)
        self.results_frame.setLayout(table_layout)
        # 将results_frame添加到主布局，设置拉伸因子为1使其填充所有可用空间
        self.main_layout.addWidget(self.results_frame, 1)

        # 表格框架始终可见
        self.results_frame.setVisible(True)

        # -------- 按钮区域 --------
        self._create_buttons()

        # 存储问题映射
        self.issue_mapping = {}

    def _update_ui_with_data(self, info_data):
        """根据数据更新UI内容（不重新创建组件）"""
        if info_data.get('is_placeholder', True):
            self._show_placeholder_state(info_data)
        else:
            self._show_real_data_state(info_data)

    def _show_placeholder_state(self, info_data):
        """显示占位状态"""
        logging.debug(f"[InfoWidget-_show_placeholder_state] 开始显示占位状态")
        logging.debug(f"[InfoWidget-_show_placeholder_state] info_data keys: {list(info_data.keys())}")

        # 设置患者信息
        patient_info = info_data['patient_info']
        self._update_patient_info(patient_info)

        # 从DataManager获取占位表格数据
        placeholder_table_data = info_data.get('placeholder_table_data', {})

        # 填充占位表格
        self.fill_results_table(placeholder_table_data, is_placeholder=True)

    def _show_real_data_state(self, info_data):
        """显示真实数据状态"""
        # logging.debug(f"[InfoWidget-_show_real_data_state] 开始显示真实数据状态")
        # 设置患者信息
        patient_info = info_data['patient_info']
        self._update_patient_info(patient_info)

        # 填充真实数据
        pred_results = info_data.get('pred_results', {})

        self.fill_results_table(pred_results, is_placeholder=False)

    def _update_patient_info(self, patient_info):
        """更新患者信息标签内容"""
        texts = [
            f"患者姓名：\n{patient_info.get('PatientName', '???')}",
            f"患者编号：\n{patient_info.get('PatientID', '??')}",
            f"检查日期：\n{format_date(patient_info.get('StudyDate', 'N/A'))}",
            f"检查时间：\n{format_time(patient_info.get('StudyTime', 'N/A'))}"
        ]

        for i, text in enumerate(texts):
            html_text = f"""
            <div style="
                display:flex;
                flex-direction:column;
                justify-content:center;
                align-items:flex-start;
                height:100%;
                width:100%;
            ">
            """
            for line in text.splitlines():
                html_text += f'<p style="line-height:120%;margin:0px;">{line}</p>'
            html_text += "</div>"

            self.patient_labels[i].setTextFormat(Qt.RichText)
            self.patient_labels[i].setText(html_text)

    def fill_results_table(self, results, is_placeholder=False):
        """填充检查结果表格（更新现有表格）"""
        logging.info(f"[InfoWidget-fill_results_table] 更新检查项目表格, 占位状态: {is_placeholder}")
        # 清空表格
        self.results_table.clearContents()
        self.issue_mapping = {}

        # 检查results是否为空
        if not results:
            logging.warning(f"[InfoWidget-fill_results_table] results为空！")
            # 创建一个默认的占位数据
            if is_placeholder:
                results = self._create_default_placeholder_data()
            else:
                self.results_table.setRowCount(0)
                return

        # 打印所有键
        logging.debug(f"[InfoWidget-fill_results_table] results的键: {list(results.keys())}")

        # 将结果分为正常和异常两部分
        abnormal_results = []
        normal_results = []

        for title, result_dict in results.items():
            display_title = format_title(title)
            self.issue_mapping[display_title] = title

            if is_placeholder:
                display_result = "正常"
                display_info = "-"
                is_abnormal = False
            else:
                status = result_dict.get('status', 'ERROR')
                display_result = {'胸部摆位不正': '摆位不正', '呼吸运动伪影': '呼吸伪影', '胸部漏扫顶部': '漏扫肺尖',
                                  '胸部漏扫底部': '漏扫肺底', '颅脑摆位不正': '摆位不正', '颅脑运动伪影': '运动伪影',
                                  '金属伪影': '金属伪影'}.get(result_dict.get('label', '未知'),
                                                              result_dict.get('label', '未知'))
                if result_dict.get('code') == 'METAL_ARTIFACT':
                    display_info = f"({result_dict.get('high_density_ratio', 0) * 100:.2f}%)"
                else:
                    confidence = result_dict.get('confidence')
                    display_info = f"{float(confidence) * 100:.1f}%" if confidence is not None else "-"
                is_abnormal = status == "FAIL"

            if is_abnormal:
                abnormal_results.append((display_title, display_result, display_info, is_abnormal))
            else:
                normal_results.append((display_title, display_result, display_info, is_abnormal))

        # 合并异常和正常结果
        all_results = abnormal_results + normal_results

        # 设置行数
        self.results_table.setRowCount(len(all_results))

        # 设置合适的行高
        row_height = 40  # 设置每行高度为40像素
        for row in range(len(all_results)):
            self.results_table.setRowHeight(row, row_height)

        # 填充数据
        for row, (display_title, display_result, display_info, is_abnormal) in enumerate(all_results):
            item_title = QTableWidgetItem(display_title)
            item_title.setFont(QFont("Arial", 14, QFont.Bold))
            item_title.setForeground(QColor("black"))
            item_title.setTextAlignment(Qt.AlignCenter)

            item_result = QTableWidgetItem(display_result)
            item_result.setFont(QFont("Arial", 14, QFont.Bold))
            item_result.setTextAlignment(Qt.AlignCenter)

            item_info = QTableWidgetItem(display_info)
            item_info.setFont(QFont("Arial", 13))
            item_info.setTextAlignment(Qt.AlignCenter)

            if is_placeholder:
                # 占位数据样式
                item_title.setForeground(QColor("gray"))
                item_result.setForeground(QColor("#999999"))
            else:
                # 真实数据样式
                if is_abnormal:
                    item_result.setForeground(QColor("red"))
                    item_result.setFont(QFont("Arial", 14, QFont.Bold))
                else:
                    item_result.setForeground(QColor("black"))

            self.results_table.setItem(row, 0, item_title)
            self.results_table.setItem(row, 1, item_result)
            self.results_table.setItem(row, 2, item_info)

            # 设置行背景色
            if row % 2 == 0:
                bg_color = QColor(240, 240, 240) if is_placeholder else QColor(220, 230, 240)
            else:
                bg_color = QColor(250, 250, 250) if is_placeholder else QColor(200, 210, 220)

            item_title.setBackground(bg_color)
            item_result.setBackground(bg_color)

        # 确保表格显示所有内容
        self.results_table.updateGeometry()

        logging.debug(f"[InfoWidget-fill_results_table] 填充了 {len(all_results)} 行数据")

    def _create_buttons(self):
        """创建按钮"""
        font = QFont("Arial", 16)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)

        # 开始评估按钮
        # self.eval_button = QPushButton("开始评估")
        # self.eval_button.clicked.connect(self.on_start_evaluation)
        self.eval_button = QPushButton("重新载入")
        self.eval_button.clicked.connect(self.reload_images)
        self.eval_button.setFont(font)
        self.eval_button.setStyleSheet(interact_button_style())
        button_layout.addWidget(self.eval_button)

        # 检视完毕按钮
        self.confirm_button = QPushButton("检视完毕")
        self.confirm_button.clicked.connect(self.handle_confirmation)
        self.confirm_button.setFont(font)
        self.confirm_button.setStyleSheet(interact_button_style())
        button_layout.addWidget(self.confirm_button)

        self.main_layout.addLayout(button_layout)

    def on_info_updated(self):
        """处理InfoWidget数据更新 - 只更新内容，不重新创建UI"""
        info_data = self.data_manager.get_info_widget_data()
        logging.debug(f"[InfoWidget-on_info_updated] 收到info_data更新")
        logging.debug(f"[InfoWidget-on_info_updated] is_placeholder: {info_data.get('is_placeholder', True)}")
        logging.debug(f"[InfoWidget-on_info_updated] 占位数据keys: {list(info_data.get('placeholder_table_data', {}).keys())}")
        self._update_ui_with_data(info_data)

    # 修改clear_info方法
    def clear_info(self):
        """清空显示（但不触发数据更新）"""
        # 只清空UI显示，不修改DataManager中的数据
        if hasattr(self, 'info_label'):
            self.info_label.setText("患者信息")

        if hasattr(self, 'Info_grid_layout'):
            for i in reversed(range(self.Info_grid_layout.count())):
                widget = self.Info_grid_layout.itemAt(i).widget()
                if widget:
                    widget.deleteLater()

        if hasattr(self, 'results_table'):
            self.results_table.clearContents()
            self.results_table.setRowCount(0)

    def reload_images(self):
        """以 SeriesInstanceUID + StudyDate 为键，重新扫全盘，把漏传的 slice 一次性补齐再预测"""
        try:
            # 1. 界面提示
            if self.main_window:
                for v in (*self.main_window.view_manager.mpr_views.values(),
                          *self.main_window.view_manager.single_views.values()):
                    v.show_status("正在补齐同序列全部切片...")
                self.main_window.status_bar.showMessage("正在按 SeriesUID 重新检索全盘...")
            QApplication.processEvents()

            # 2. 取关键标签
            meta = self.main_window.data_manager.metadata or {}
            series_uid = meta.get('SeriesInstanceUID')  # yyyymmdd
            root_dir = Path(self.main_window.data_manager.current_study_dir)

            if not series_uid:
                QMessageBox.warning(self.main_window, "错误", "缺少 SeriesInstanceUID，无法定位数据。")
                return

            # 3. 全盘再搜一次
            file_list = find_series_reload(series_uid, root_dir)
            if not file_list:
                QMessageBox.information(self.main_window, "提示",
                                        "未找到任何属于当前序列的 DICOM 文件，可能已被清理。")
                return

            # 4. 重新加载完整列表
            data, new_meta, filtered_files = load_dcm_data(
                root_dir,  # 真实根目录
                study_uid=meta.get('StudyInstanceUID'),
                file_list=file_list  # 用新凑齐的完整列表
            )
            if data is None:
                QMessageBox.warning(self.main_window, "错误", "DICOM 数据加载失败。")
                return

            # 5. 更新到 DataManager（统一入口，确保状态一致）
            success = self.main_window.data_manager.set_dcm_data(
                image_data=data,
                metadata=new_meta,
                study_dir=str(root_dir),
                study_uid=meta.get('StudyInstanceUID'),
                file_list=filtered_files
            )
            if not success:
                QMessageBox.warning(self.main_window, "错误", "数据更新到 DataManager 失败。")
                return

            # 6. 启动对应模型线程（以下完全复用你旧逻辑）
            body = str(new_meta.get('BodyPartExamined', '')).upper()
            thread = ({'HEAD', 'BRAIN'} & {body}) and self.main_window.app_manager.HEAD_thread or \
                     ({'CHEST', 'THORAX'} & {body}) and self.main_window.app_manager.CHEST_thread
            if not thread:
                QMessageBox.warning(self.main_window, "警告", f"未知部位: {body}，无法启动模型。")
                return

            try:
                thread.pred_finished.disconnect(self.on_reload_pred_finished)
            except TypeError:
                pass
            thread.pred_finished.connect(self.on_reload_pred_finished)

            if thread.isRunning():
                thread.quit()
                thread.wait()
            thread.pred(data=data)

            self.main_window.status_bar.showMessage("已提交完整序列，正在重新预测...")

        except Exception as e:
            logging.exception("增量补齐失败")
            QMessageBox.critical(self.main_window, "错误", f"重新加载时发生异常:\n{str(e)}")
            for v in (*self.main_window.view_manager.mpr_views.values(),
                      *self.main_window.view_manager.single_views.values()):
                v.hide_status()

    def on_reload_pred_finished(self, pred_results):
        """模型重载完成后的回调"""
        try:
            # 1. 更新预测结果到 DataManager
            self.main_window.data_manager.pred_results = pred_results

            # 2. 隐藏所有视图的状态标签
            for v in (*self.main_window.view_manager.mpr_views.values(),
                      *self.main_window.view_manager.single_views.values()):
                v.hide_status()

            # 3. 更新状态栏
            self.main_window.status_bar.showMessage("重新评估完成")

            logging.info("[InfoWidget-on_reload_pred_finished] 重新评估完成，结果已更新")

        except Exception as e:
            logging.error(f"[InfoWidget-on_reload_pred_finished] 处理失败: {e}")
            self.main_window.status_bar.showMessage("重新评估结果处理失败")
            for v in (*self.main_window.view_manager.mpr_views.values(),
                      *self.main_window.view_manager.single_views.values()):
                v.hide_status()

    def handle_confirmation(self):
        """处理检视完毕按钮点击事件"""
        # 如果用户曾经勾选过“不再询问”，则直接最小化
        if getattr(self.main_window, '_minimize_no_prompt_flag', False):
            self._do_minimize()
            return

        # 构造带复选框的 MessageBox
        msg_box = QMessageBox(self.main_window)
        msg_box.setWindowTitle("提示")

        # 使用标准方法设置文本（居中显示）
        msg_box.setText("<center>即将最小化窗口，等待下一位患者…</center>")

        # 复选框
        chk = QCheckBox("不再询问", msg_box)
        msg_box.setCheckBox(chk)

        # 设置标准按钮并连接信号
        msg_box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        ok_button = msg_box.button(QMessageBox.Ok)
        ok_button.setText("确认")
        cancel_button = msg_box.button(QMessageBox.Cancel)
        cancel_button.setText("取消")

        # 显示对话框并等待响应
        ret = msg_box.exec_()

        if ret == QMessageBox.Ok:
            # 记录“不再询问”标志
            if chk.isChecked():
                self.main_window._minimize_no_prompt_flag = True
                # 同步菜单项
                self.main_window.ask_after_check_action.setChecked(False)
            self._do_minimize()
        # 如果点了取消，什么也不做

        # 关闭滑窗
        if self.app_manager and hasattr(self.app_manager, 'slide_window') and self.app_manager.slide_window:
            self.app_manager.slide_window.close()
            self.app_manager.slide_window = None

    def _do_minimize(self):
        """真正执行最小化动作"""
        # 关闭滑窗
        if self.app_manager and hasattr(self.app_manager, 'slide_window') and self.app_manager.slide_window:
            self.app_manager.slide_window.close()
            self.app_manager.slide_window = None

        # 清空 InfoWidget（右侧结果栏）
        if hasattr(self.main_window, 'result_layout'):
            info_w = self.main_window.result_widget
            if info_w and hasattr(info_w, 'clear_info'):
                info_w.clear_info()

        for view in (*self.main_window.view_manager.mpr_views.values(),
                     *self.main_window.view_manager.single_views.values()):
            view.reset()
            view.clear_scene()

        # 重置状态栏
        self.main_window.status_bar.showMessage("就绪")

        # 把主数据引用也清掉，防止 reload 时残留
        self.main_window.data = None
        self.main_window.current_data = None
        self.main_window.pred_results = {}

        # 最小化主界面
        self.main_window.showMinimized()
        logging.info("[InfoWidget-_do_minimize] 检视完成，已清空界面、关闭滑窗并最小化到托盘...")

    def display_info(self, info_labels):
        """将患者信息显示在网格布局中"""
        # 定义网格布局中的位置
        positions = [
            (0, 0), (1, 0),  # 第一列
            (0, 1), (1, 1)  # 第二列
        ]

        self.Info_grid_layout.setVerticalSpacing(5)  # 设置行间距像素
        # 设置患者信息样式
        for i, text in enumerate(sorted(info_labels)):
            label = QLabel()
            label.setMinimumHeight(25)

            html_text = f"""
            <div style="
                display:flex;
                flex-direction:column;
                justify-content:center;  /* 垂直居中 */
                align-items:flex-start;  /* 水平靠左 */
                height:100%;
                width:100%;
            ">
            """
            for line in text.splitlines():
                html_text += f'<p style="line-height:120%;margin:0px;">{line}</p>'
            html_text += "</div>"

            label.setTextFormat(Qt.RichText)
            label.setText(html_text)

            label.setStyleSheet(info_style())
            label.setWordWrap(True)  # 自动换行
            label.setMinimumHeight(25)  # 设置最小高度
            self.Info_grid_layout.addWidget(label, *positions[i])

    def on_table_cell_clicked(self, row, column):
        """处理表格单元格点击事件"""
        if column in (0, 1, 2):  # 响应第一二三列(检查项目/结果/概率)的点击
            item = self.results_table.item(row, 0)
            if item:
                display_title = item.text()
                issue_key = self.issue_mapping.get(display_title)
                if issue_key:
                    self.issue_clicked.emit(issue_key)

class miniInfoWidget(QWidget):
    """滑动窗口上的文本显示控件"""
    def __init__(self, parent=None, metadata=None):
        super().__init__(parent)  # parent 置为SlideOutWindow的子控件
        metadata = metadata or {}

        # 初始化组件和布局
        self.layout = QVBoxLayout(self) # 主布局

        # 设置文本信息的字体大小和颜色
        font = QFont("Arial", 12)  # 设置字体为Arial，大小
        color = QColor("blue")  # 设置字体颜色为蓝色

        # 添加文本信息区域
        info_labels = [
            ("患者姓名:", f"{metadata.get('PatientName', '未知')}"),
            ("患者编号:", f"{metadata.get('PatientID', '未知')}"),
            ("检查日期:", format_date(metadata.get('StudyDate', 'N/A'))),
            ("检查时间:", format_time(metadata.get('StudyTime', 'N/A'))),
        ]

        for label_text, info_text in info_labels:
            h_layout = QHBoxLayout()  # 创建水平布局
            self.layout.addLayout(h_layout)  # 将水平布局添加到主布局

            label = QLabel(label_text)
            info = QLabel(info_text)

            # 设置标签和信息的字体大小和颜色
            label.setFont(font)
            label.setStyleSheet(f"color: {color.name()}")
            info.setFont(font)
            info.setStyleSheet(f"color: {color.name()}")

            # 设置标签和信息的尺寸策略
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
            info.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

            h_layout.addWidget(label)
            h_layout.addWidget(info)
