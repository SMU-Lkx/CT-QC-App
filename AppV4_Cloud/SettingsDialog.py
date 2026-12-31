# AppV4_Cloud/SettingsDialog.py
import os, logging, sys, subprocess, yaml
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QTableWidget, QLabel, QPushButton, QCheckBox,
                             QTabWidget, QWidget, QLineEdit, QHeaderView, QAbstractItemView, QComboBox, QSpinBox,
                             QFileDialog, QTableWidgetItem, QApplication)
from PyQt5.QtGui import QIntValidator
from AppV4_Cloud.AutoStartManager import AutoStartManager
from PyQt5.QtWidgets import QMessageBox


class SettingsDialog(QDialog):
    """设置对话框"""

    def __init__(self, app_manager):
        super().__init__(app_manager)
        self.app_manager = app_manager
        self.setWindowTitle("设置")
        self._setup_ui()

    def _setup_ui(self):
        """设置UI - Tab分页式布局"""
        # [修改] 修复：AppManager没有app属性，改用QApplication.desktop()获取屏幕
        screen = QApplication.desktop().screenGeometry()
        self.setMinimumSize(int(screen.width() * 0.5), int(screen.height() * 0.6))

        layout = QVBoxLayout(self)

        # Tab 分页
        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self._build_monitor_page(), "监控设置")
        self.tab_widget.addTab(self._build_scp_page(), "DICOM接收")
        self.tab_widget.addTab(self._build_keyword_page(), "关键字规则")
        self.tab_widget.addTab(self._build_log_page(), "日志")
        self.tab_widget.addTab(self._build_system_page(), "系统")  # [新增]
        self.tab_widget.addTab(self._build_about_page(), "关于")
        layout.addWidget(self.tab_widget)

        # 底部按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        save_btn = QPushButton("保存")
        save_btn.setFixedWidth(100)
        save_btn.clicked.connect(self._save_settings)

        cancel_btn = QPushButton("取消")
        cancel_btn.setFixedWidth(100)
        cancel_btn.clicked.connect(self.reject)

        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def _build_monitor_page(self):
        """构建【监控设置】页"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # 监控目录
        layout.addWidget(QLabel("监控目录:"))
        dir_layout = QHBoxLayout()
        self.scan_dir_edit = QLineEdit(self.app_manager.scan_dir)
        dir_layout.addWidget(self.scan_dir_edit)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._browse_scan_directory)
        dir_layout.addWidget(browse_btn)
        layout.addLayout(dir_layout)

        # 文件稳定时间
        layout.addWidget(QLabel("文件稳定时间(秒):"))
        self.stable_seconds_edit = QLineEdit(str(self.app_manager.config_manager.get_stable_seconds()))
        self.stable_seconds_edit.setValidator(QIntValidator(1, 300))
        layout.addWidget(self.stable_seconds_edit)

        # 扫描间隔
        layout.addWidget(QLabel("扫描间隔(秒):"))
        current_interval = 5
        if hasattr(self.app_manager, 'series_watcher') and self.app_manager.series_watcher:
            current_interval = getattr(self.app_manager.series_watcher, 'stable_seconds', 5)
        self.scan_interval_edit = QLineEdit(str(current_interval))
        self.scan_interval_edit.setValidator(QIntValidator(1, 300))
        layout.addWidget(self.scan_interval_edit)

        # 更新监控记录按钮
        update_btn = QPushButton("更新监控记录（标记现有DICOM为已处理）")
        update_btn.clicked.connect(self._update_monitor_records)
        layout.addWidget(update_btn)

        layout.addStretch()
        return page

    def _build_scp_page(self):
        """构建【DICOM接收】页"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        template = getattr(self.app_manager, 'active_template', {}) or {}
        mode = template.get('data_source', {}).get('mode', 'local_watch')

        if mode == 'scp':
            layout.addWidget(QLabel("<b>当前数据接收方式：本软件 SCP 接收</b>"))
            layout.addWidget(QLabel("CT设备将DICOM直接发送到本软件的SCP服务。"))

            scp_config = template.get('data_source', {}).get('scp_config', {})
            ae_title = scp_config.get('ae_title', '')
            port = scp_config.get('port', '')

            layout.addWidget(QLabel(f"AE Title: {ae_title or '未配置'}"))
            layout.addWidget(QLabel(f"监听端口: {port or '未配置'}"))

            scp_running = self.app_manager.scp_manager.is_running()
            layout.addWidget(QLabel(f"SCP状态: {'运行中' if scp_running else '未运行'}"))
        else:
            layout.addWidget(QLabel("<b>当前数据接收方式：本地目录监控</b>"))
            layout.addWidget(QLabel("CT设备已通过设备端SCP将DICOM保存到本机扫描目录。"))
            layout.addWidget(QLabel("本软件不启动SCP服务器。"))

            scan_dir = getattr(self.app_manager, 'scan_dir', '')
            layout.addWidget(QLabel(f"监控目录: {scan_dir}"))

        layout.addStretch()
        return page

    def _build_keyword_page(self):
        """构建【关键字规则】页"""
        page = QWidget()
        layout = QVBoxLayout(page)

        layout.addWidget(QLabel("DICOM 关键字过滤规则（分号分隔多个关键字）:"))

        # 表格
        self.keyword_table = QTableWidget(0, 3)
        self.keyword_table.setHorizontalHeaderLabels(["DICOM 标签", "纳入关键字（;分隔）", "排除关键字（;分隔）"])
        self.keyword_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.keyword_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.keyword_table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked)
        self._fill_keyword_table()
        layout.addWidget(self.keyword_table)

        # 按钮栏
        btn_layout = QHBoxLayout()
        add_btn = QPushButton("新增行")
        del_btn = QPushButton("删除行")
        reset_btn = QPushButton("恢复默认")

        add_btn.clicked.connect(self._add_keyword_row)
        del_btn.clicked.connect(self._delete_keyword_row)
        reset_btn.clicked.connect(self._reset_keywords_default)

        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(del_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(reset_btn)
        layout.addLayout(btn_layout)

        return page

    def _build_log_page(self):
        """构建【日志】页"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # 日志级别
        layout.addWidget(QLabel("日志级别:"))
        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        current_level = logging.getLevelName(logging.getLogger().level)
        self.log_level_combo.setCurrentText(current_level)
        layout.addWidget(self.log_level_combo)

        # 日志保留天数
        layout.addWidget(QLabel("日志保留天数:"))
        self.log_keep_days = QSpinBox()
        self.log_keep_days.setRange(7, 365)
        self.log_keep_days.setValue(30)
        self.log_keep_days.setSuffix(" 天")
        layout.addWidget(self.log_keep_days)

        # 打开日志目录
        open_log_btn = QPushButton("打开日志目录")
        open_log_btn.clicked.connect(self._open_log_directory)
        layout.addWidget(open_log_btn)

        layout.addStretch()
        return page

    def _build_about_page(self):
        """构建【关于】页"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        layout.addWidget(QLabel("<b>CT图像质控软件</b>"))
        layout.addWidget(QLabel("版本: V4.1"))
        layout.addWidget(QLabel(""))

        # 设备ID
        device_id = "未知"
        try:
            device_id = self.app_manager._get_device_id({})
        except Exception:
            pass
        layout.addWidget(QLabel(f"设备ID: {device_id}"))

        # 分院
        branch = "UNKNOWN"
        try:
            branch = self.app_manager._get_branch_name()
        except Exception:
            pass
        layout.addWidget(QLabel(f"分院: {branch}"))

        # 数据库路径
        db_path = "内置数据库"
        try:
            db_path = getattr(self.app_manager.history_manager, 'db_path', '内置数据库')
        except Exception:
            pass
        layout.addWidget(QLabel(f"数据库: {db_path}"))

        layout.addStretch()
        return page

    def _build_system_page(self):
        """构建【系统】页 - 开机自启动 + 分院模板选择 + 静默模式"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(15)

        # ====== 开机自启动 ======
        layout.addWidget(QLabel("<b>系统启动</b>"))
        self.auto_start_checkbox = QCheckBox("开机自动启动本程序")
        self.auto_start_checkbox.setChecked(AutoStartManager.is_enabled())
        layout.addWidget(self.auto_start_checkbox)
        layout.addWidget(QLabel(""))

        # [新增] ====== 静默模式 ======
        layout.addWidget(QLabel("<b>交互模式</b>"))
        self.silent_mode_checkbox = QCheckBox("静默模式（后台自动处理，不弹窗提示）")
        # 从配置加载当前状态
        silent_enabled = False
        try:
            silent_enabled = self.app_manager.config_manager.get_silent_mode()
        except Exception:
            pass
        self.silent_mode_checkbox.setChecked(silent_enabled)
        layout.addWidget(self.silent_mode_checkbox)
        layout.addWidget(QLabel(
            "<span style='color:gray;'>开启后：自动评估、不主动弹窗、不打扰用户；质控结果仍会更新到界面和数据库，用户可随时查看。</span>"))
        layout.addWidget(QLabel(""))

        # ====== 分院模板选择 ======
        layout.addWidget(QLabel("<b>分院配置</b>"))

        # 当前模板路径显示
        current_path = getattr(self.app_manager.template_manager, 'active_template_path', '未设置')
        self.current_template_label = QLabel(f"当前模板: {current_path}")
        self.current_template_label.setWordWrap(True)
        layout.addWidget(self.current_template_label)

        # 选择模板按钮
        select_btn = QPushButton("选择模板文件...")
        select_btn.clicked.connect(self._select_template_file)
        layout.addWidget(select_btn)

        # 提示标签
        hint = QLabel("<span style='color:gray;'>切换配置后需重启软件生效</span>")
        layout.addWidget(hint)

        layout.addStretch()
        return page

    def _browse_scan_directory(self):
        """浏览待监控目录"""
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择待监控目录",
            self.scan_dir_edit.text() or os.path.expanduser("~")
        )
        if directory:
            self.scan_dir_edit.setText(directory)

    def _get_scp_test_dir(self):
        """
        获取 SCP 测试数据目录。

        解析规则：
        1. 从当前激活模板读取 simulation.scp_test_dir
        2. 绝对路径：直接使用
        3. 相对路径：基于程序根目录解析（打包后=exe所在目录，源码=项目根目录）
        4. 未配置时 fallback 到程序根目录下的 DICOM_simulation/SCP_test
        """
        # 程序根目录（打包后 = exe 所在目录；源码环境 = 项目根目录）
        if getattr(sys, 'frozen', False):
            app_dir = os.path.dirname(sys.executable)
        else:
            # SettingsDialog.py 在 AppV4_Cloud/ 下，项目根目录是上一级
            app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 从当前激活模板读取配置（模板在 AppData\Roaming\CTQualityControlApp\XinYi.yaml）
        template_path = getattr(self.app_manager.template_manager, 'active_template_path', None)

        if template_path and os.path.exists(template_path):
            try:
                with open(template_path, 'r', encoding='utf-8') as f:
                    template_data = yaml.safe_load(f)
                rel_dir = template_data.get('simulation', {}).get('scp_test_dir')
                if rel_dir:
                    if os.path.isabs(rel_dir):
                        abs_dir = rel_dir
                    else:
                        # 关键：相对路径基于程序根目录，不是模板所在目录
                        abs_dir = os.path.normpath(os.path.join(app_dir, rel_dir))

                    if os.path.isdir(abs_dir):
                        return abs_dir
                    else:
                        logging.warning(f"[SettingsDialog] 测试目录不存在: {abs_dir}")
            except Exception as e:
                logging.warning(f"[SettingsDialog] 从模板读取测试目录失败: {e}")

        # Fallback：程序根目录下的默认路径
        default_dir = os.path.join(app_dir, "DICOM_simulation", "SCP_test")
        return default_dir if os.path.isdir(default_dir) else None

    def _save_settings(self):
        """保存所有Tab的设置"""
        # ---------- 1. 监控设置 ----------
        new_scan_dir = self.scan_dir_edit.text().strip()
        stable_seconds = self.stable_seconds_edit.text().strip()
        scan_interval = self.scan_interval_edit.text().strip()

        if not new_scan_dir:
            QMessageBox.warning(self, "警告", "请选择扫描目录")
            return

        if not os.path.exists(new_scan_dir):
            reply = QMessageBox.question(
                self, "目录不存在",
                f"目录 '{new_scan_dir}' 不存在，是否创建?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                try:
                    os.makedirs(new_scan_dir, exist_ok=True)
                except Exception as e:
                    QMessageBox.critical(self, "错误", f"无法创建目录: {str(e)}")
                    return
            else:
                return

        # ---------- 3. 关键字规则 ----------
        new_rules = {}
        for row in range(self.keyword_table.rowCount()):
            tag_item = self.keyword_table.item(row, 0)
            if tag_item is None:
                continue
            tag_text = tag_item.text().strip()
            if not tag_text:
                continue

            include_item = self.keyword_table.item(row, 1)
            include_text = include_item.text() if include_item else ""
            include_keywords = [k.strip() for k in include_text.split(";") if k.strip()]

            exclude_item = self.keyword_table.item(row, 2)
            exclude_text = exclude_item.text() if exclude_item else ""
            exclude_keywords = [k.strip() for k in exclude_text.split(";") if k.strip()]

            new_rules[tag_text] = {
                "include": include_keywords,
                "exclude": exclude_keywords
            }

        # ---------- 4. 日志设置 ----------
        log_level_name = self.log_level_combo.currentText()
        log_level = getattr(logging, log_level_name, logging.INFO)
        logging.getLogger().setLevel(log_level)
        log_keep = self.log_keep_days.value()

        # ========== 统一保存 ==========
        # 监控
        self.app_manager.config_manager.update_scan_dir(new_scan_dir)
        self.app_manager.config_manager.update_stable_seconds(int(stable_seconds))

        # 扫描间隔
        if scan_interval:
            interval_val = int(scan_interval)
            if hasattr(self.app_manager, 'series_watcher') and hasattr(self.app_manager.series_watcher,
                                                                       'update_stable_seconds'):
                self.app_manager.series_watcher.update_stable_seconds(interval_val)
            try:
                self.app_manager.config.set('Settings', 'stable_seconds', str(interval_val))
                self.app_manager.config_manager.save_config()
            except AttributeError:
                pass


        # 关键字
        try:
            from user_settings import get_keyword_engine
            engine = get_keyword_engine(self.app_manager.config_manager)
            engine.set_rules(new_rules)
        except Exception as e:
            logging.warning(f"[SettingsDialog] 保存关键字规则失败: {e}")

        # 日志保留天数（如配置管理器支持）
        try:
            self.app_manager.config_manager.set_log_keep_days(log_keep)
        except AttributeError:
            pass

        # 更新后台任务（统一入口同步 AppManager/模板/配置/SeriesWatcher）
        if hasattr(self.app_manager, 'update_scan_dir'):
            self.app_manager.update_scan_dir(new_scan_dir)
        else:
            self.app_manager.scan_dir = new_scan_dir
            if hasattr(self.app_manager, 'series_watcher') and self.app_manager.series_watcher:
                old_template = getattr(self.app_manager.series_watcher, 'template', {})
                if isinstance(old_template, dict):
                    new_template = {**old_template, "scan_dir": new_scan_dir}
                else:
                    new_template = {"scan_dir": new_scan_dir}
                self.app_manager.series_watcher.update_scan_dir(new_template)

        # 开机自启动
        try:
            if self.auto_start_checkbox.isChecked():
                AutoStartManager.enable()
            else:
                AutoStartManager.disable()
        except Exception as e:
            logging.warning(f"[SettingsDialog] 设置开机自启动失败: {e}")

        # [新增] 静默模式
        try:
            silent_enabled = self.silent_mode_checkbox.isChecked()
            self.app_manager.config_manager.set_silent_mode(silent_enabled)
            # 同步更新 AppManager 的内存状态
            self.app_manager.silent_mode = silent_enabled
            logging.info(f"[SettingsDialog] 静默模式已{'开启' if silent_enabled else '关闭'}")
        except Exception as e:
            logging.warning(f"[SettingsDialog] 保存静默模式设置失败: {e}")

        # 模板切换保存 & 重启
        if hasattr(self, '_pending_template_path'):
            try:
                self.app_manager.template_manager.set_active_template(self._pending_template_path)

                QMessageBox.information(
                    self,
                    "配置已切换",
                    f"分院配置已切换为: {self._pending_template_name}\n\n"
                    f"软件即将重启以应用新配置。"
                )
                self._restart_application()
                return

            except Exception as e:
                QMessageBox.warning(self, "切换失败", f"配置切换失败:\n{str(e)}")
                logging.error(f"[SettingsDialog] 模板切换失败: {e}")

        QMessageBox.information(self, "设置已更新", "所有设置已保存并生效")
        self.accept()

    def _fill_keyword_table(self):
        """填充关键字表格"""
        try:
            from user_settings import get_keyword_engine
            engine = get_keyword_engine(self.app_manager.config_manager)
            rules = engine.get_rules()
        except Exception:
            rules = {}

        self.keyword_table.setRowCount(0)
        for tag, rule in rules.items():
            row = self.keyword_table.rowCount()
            self.keyword_table.insertRow(row)
            self.keyword_table.setItem(row, 0, QTableWidgetItem(tag))
            self.keyword_table.setItem(row, 1, QTableWidgetItem(";".join(rule.get("include", []))))
            self.keyword_table.setItem(row, 2, QTableWidgetItem(";".join(rule.get("exclude", []))))

    def _add_keyword_row(self):
        """新增关键字行"""
        self.keyword_table.insertRow(self.keyword_table.rowCount())

    def _delete_keyword_row(self):
        """删除选中行"""
        for idx in self.keyword_table.selectionModel().selectedRows():
            self.keyword_table.removeRow(idx.row())

    def _reset_keywords_default(self):
        """恢复默认关键字"""
        reply = QMessageBox.question(
            self, "确认",
            "确定要恢复默认关键字设置吗？当前设置将会丢失。",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            try:
                from user_settings import get_keyword_engine
                engine = get_keyword_engine(self.app_manager.config_manager)
                engine.set_rules(engine.get_default_rules())
                self._fill_keyword_table()
            except Exception as e:
                QMessageBox.warning(self, "错误", f"恢复默认失败: {str(e)}")

    def _update_monitor_records(self):
        """更新监控记录（标记所有DICOM文件夹为已处理）"""
        if not hasattr(self.app_manager, 'series_watcher') or not self.app_manager.series_watcher:
            QMessageBox.warning(self, "警告", "后台任务未初始化")
            return

        scan_dir = self.app_manager.series_watcher.scan_dir
        if not os.path.exists(scan_dir):
            QMessageBox.warning(self, "目录不存在", f"扫描目录 '{scan_dir}' 不存在")
            return

        reply = QMessageBox.question(
            self, "确认操作",
            f"此操作将扫描整个目录 '{scan_dir}' 并标记所有包含DICOM文件的文件夹为已处理。\n"
            "这将跳过对这些文件夹的监控，仅监控新增的文件夹。\n\n"
            "确定要继续吗?",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            try:
                processed_count = self.app_manager.series_watcher.mark_all_dicom_folders_as_processed(scan_dir)
                QMessageBox.information(
                    self, "操作完成",
                    f"已扫描目录 '{scan_dir}'\n"
                    f"发现并标记了 {processed_count} 个包含DICOM文件的文件夹\n"
                    "这些文件夹将不再被监控"
                )
            except Exception as e:
                QMessageBox.warning(self, "错误", f"操作失败: {str(e)}")

    def _open_log_directory(self):
        """打开日志目录"""
        log_dir = os.path.join(os.getenv('APPDATA', ''), 'CTQualityControlApp')
        if os.path.exists(log_dir):
            os.startfile(log_dir)
        else:
            QMessageBox.warning(self, "提示", f"日志目录不存在: {log_dir}")

    def _select_template_file(self):
        """弹出文件选择框，选择模板 yaml 文件"""
        default_dir = os.path.join(os.getenv('APPDATA', ''), 'CTQualityControlApp')

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择分院模板文件",
            default_dir,
            "YAML 模板文件 (*.yaml *.yml)"
        )

        if not file_path:
            return

        # 验证文件可读且格式正确
        try:
            import yaml
            with open(file_path, 'r', encoding='utf-8') as f:
                template_data = yaml.safe_load(f)
            if not template_data or "meta" not in template_data:
                raise ValueError("无效的模板文件格式")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"无法读取模板文件:\n{str(e)}")
            return

        template_name = template_data.get("meta", {}).get("name", os.path.basename(file_path))

        # 询问是否切换
        reply = QMessageBox.question(
            self,
            "确认切换配置",
            f"选择配置: {template_name}\n\n"
            f"切换配置后需要重启软件才能生效。\n"
            f"是否立即保存并重启？",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.No:
            return

        self._pending_template_path = file_path
        self._pending_template_name = template_name
        self.current_template_label.setText(f"当前模板: {file_path} (待重启生效)")

    @staticmethod
    def _restart_application():
        """重启应用程序"""
        # 启动新实例
        exe_path = sys.executable
        script_path = sys.argv[0] if len(sys.argv) > 0 else ""

        if getattr(sys, 'frozen', False):
            # 打包环境：直接启动 exe
            subprocess.Popen([exe_path], shell=False)
        else:
            # 源码环境：python script.py
            subprocess.Popen([exe_path, script_path], shell=False)

        # 退出当前实例
        QApplication.quit()

