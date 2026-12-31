# AppV4_Cloud/AppManager.py
"""
软件后端。接收信号后，触发弹窗，提示质控问题。
(信宜设备-60排飞利浦)
"""
import sys, os, traceback, datetime, threading
# 将当前文件所在目录放到 sys.path 最前面
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
import faulthandler
import atexit

# ========== 崩溃日志配置（必须在最前面）==========
_CRASH_LOG_DIR = os.path.join(os.getenv('APPDATA', os.path.expanduser('~')), 'CTQualityControlApp')
os.makedirs(_CRASH_LOG_DIR, exist_ok=True)
_CRASH_LOG_FILE = os.path.join(_CRASH_LOG_DIR, f'crash_{datetime.datetime.now().strftime("%Y%m%d")}.log')

# 确保 stderr 有输出目标（PyInstaller打包后可能为None）
if sys.stderr is None or getattr(sys.stderr, 'name', '') == os.devnull:
    sys.stderr = open(_CRASH_LOG_FILE, 'a', encoding='utf-8')

if sys.stdout is None:
    sys.stdout = open(os.devnull, 'w')

# 只调用一次，配置好文件和全线程
faulthandler.enable(file=sys.stderr, all_threads=True)

# 注册正常退出标记
def _log_exit():
    print(f"\n{'='*20} 程序退出（atexit） {'='*20}\n", file=sys.stderr)
atexit.register(_log_exit)
# ================================================

if sys.stdout is None:
    sys.stdout = open(os.devnull, 'w')
# 在导入任何模块之前修复 stderr 和 stdout
if sys.stderr is None:
    sys.stderr = open(os.devnull, 'w')
if sys.stdout is None:
    sys.stdout = open(os.devnull, 'w')
# -------- 调试日志轮转是否生效 --------
# from freezegun import freeze_time
# fake_sunday = "2024-08-25 00:01:00"    # 你想模拟的下周日时间
# freeze_time(fake_sunday).start()        # 全局时间立即被冻结
import cv2
# 统一补回 OpenCV 4.x/5.x 缺失的旧常量
for old, val in [('CV_8U', 0), ('CV_8S', 1), ('CV_16U', 2),
                 ('CV_16S', 3), ('CV_32S', 4), ('CV_32F', 5),
                 ('CV_64F', 6)]:
    if not hasattr(cv2, old):
        setattr(cv2, old, val)

from pathlib import Path
import re

# -------- 只定义日志类，不配置日志 --------
import logging
logging.getLogger('SimpleITK').setLevel(logging.ERROR)  # 忽略层距不均一的报警
from logging.handlers import TimedRotatingFileHandler


class WeeklyDateRotatingHandler(TimedRotatingFileHandler):
    """
    每周轮转一次，日志文件名格式为：
    running V2.YYYY-MM-DD.log
    """
    def __init__(self, base_filename, **kwargs):
        super().__init__(base_filename, when='W0', interval=1, backupCount=3 * 52, encoding='utf-8', **kwargs)
        self.suffix = "%Y-%m-%d"  # 归档文件后缀格式
        self.extMatch = re.compile(r"^\d{4}-\d{2}-\d{2}$")  # 编译为正则表达式对象

    def rotation_filename(self, default_name):
        dir_name, base_name = os.path.split(default_name)
        if base_name.endswith('.log'):
            return default_name  # 非归档文件
        # 归档文件：去掉 .log 后缀，插入日期
        if base_name.count('.') >= 2:
            parts = base_name.rsplit('.', 2)  # ['running V2', '2025-11-16', 'log']
            if len(parts) == 3:
                new_name = f"{parts[0]}.{parts[1]}.log"
                return os.path.join(dir_name, new_name)
        return default_name


# 修改日志路径到用户目录
log_dir = os.path.join(os.getenv('APPDATA'), 'CTQualityControlApp')
os.makedirs(log_dir, exist_ok=True)
today_str = datetime.datetime.now().strftime('%Y-%m-%d')
log_file = os.path.join(log_dir, f'running V2.{today_str}.log')

# 对外暴露当前活跃日志文件路径
CURRENT_LOG_FILE_PATH = log_file

logging.info('程序启动，正在导入库...')
import multiprocessing, time, warnings, faulthandler, json, queue
import numpy as np

# PyQt5
from PyQt5.QtWidgets import QMainWindow, QSystemTrayIcon, QApplication, QMessageBox, QFileDialog
from PyQt5.QtCore import pyqtSignal, QThread, QTimer, Qt
from PyQt5.QtGui import QIcon
# AppManager管理器模块
from ConfigManager import ConfigManager
from ScpManager import SCPManager
from DataManager import DataManager
from DatabaseManager import DatabaseManager
from TrayManager import TrayManager
from UIManager import UIManager
from WizardManager import WizardManager
from DcmProcessor import determine_body_part, extract_metadata, load_dcm_data, pick_valid_series_for_watcher
from DialogManager import DialogManager
from TemplateManager import get_template_manager
# 项目模块
from SeriesWatcher import SeriesWatcher
from slide_window import SlideWindow
from ImgProcessor import HEAD_ModelProcessThread, CHEST_ModelProcessThread
from AppV4_Cloud.SettingsDialog import SettingsDialog   # AppV4_Cloud 不用绝对导入会导入AppV3的
# 云端同步模块（分院用）
from CloudSyncManager import CloudSyncManager
# 主动脉夹层诊断分系统模块
from AortaDatabase import AortaDatabaseManager
from AortaResultHandler import AortaResultHandler
from AortaSubsystem import AortaSubsystem
from aorta_progress_window import AortaProgressWindow


faulthandler.enable()

warnings.filterwarnings("ignore", category=UserWarning, module='torchvision.io') # 忽略来自 torchvision.io 模块的 UserWarning 类型警告
warnings.filterwarnings("ignore", message="Non uniform sampling or missing slices detected")

os.environ['NUMEXPR_MAX_THREADS'] = '8'  # 最大线程数量


def resource_path(relative_path):
    """获取资源的绝对路径"""
    try:
        # PyInstaller 创建的临时文件夹，正常调试会报错
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath('.')  # 源码运行时
        logging.warning("[AppManager-resource_path] 未检测到 _MEIPASS，使用源码目录作为资源根目录")

    return os.path.join(base_path, relative_path)


class AppManager(QMainWindow):
    """软件主控制器"""
    slide_ready = pyqtSignal()  # 滑窗已就绪信号
    case_saved = pyqtSignal()     #  病例保存完成信号

    def __init__(self):
        super().__init__()
        self.app = QApplication.instance()  # 获取当前应用实例
        # 修复打包环境下的 stderr 问题
        self._fix_std_streams()
        # 添加主窗口图标设置
        self.setWindowIcon(QIcon(resource_path(os.path.join(".", "logo.ico"))))
        # 初始化各个管理器
        self._init_managers()
        # 初始化UI窗口引用
        self.ui_window = None
        # 初始化数据
        self._init_data()
        # 启动后台任务
        self._start_background_tasks()
        # 初始化滑窗
        self.slide_window = None
        # 记录完整操作时间的起始点
        self._process_start_time = None

    @staticmethod
    def _fix_std_streams():
        """修复打包环境下的标准流问题"""
        if sys.stderr is None:
            sys.stderr = open(os.devnull, 'w')
        if sys.stdout is None:
            sys.stdout = open(os.devnull, 'w')

    def _init_managers(self):
        """初始化各个管理器"""
        # 配置管理器（保留用于兼容）
        self.config_manager = ConfigManager()
        self.config = self.config_manager.load_config()

        # 模板管理器
        self.template_manager = get_template_manager()

        # 加载激活模板
        try:
            self.template_manager.load()
            self.active_template = self.template_manager.get_active_template()
        except Exception as e:
            logging.error("[AppManager] 加载模板失败: %s", e)
            # 弹窗让用户选择模板
            self._prompt_select_template()
            self.active_template = self.template_manager.get_active_template()

        self.scan_dir = self.active_template.get("scan_dir", "/")
        logging.info(f"[AppManager] 使用扫描目录: {self.scan_dir}")

        # SCP 管理器
        self.scp_manager = SCPManager(self.config_manager)
        self.scp_manager._template = self.active_template

        # 数据管理器
        self.data_manager = DataManager()

        # 历史记录管理器
        self.history_manager = DatabaseManager()

        # 主动脉结果数据库管理器（与质控数据库同库，独立表 aorta_results）
        self.aorta_db = AortaDatabaseManager(db_path=self.history_manager.db_path)

        # UI 管理器
        self.ui_manager = UIManager(self)

        # 初始化静默模式状态
        try:
            self.silent_mode = self.config_manager.get_silent_mode()
        except Exception:
            self.silent_mode = False
        logging.info(f"[AppManager] 静默模式: {'开启' if self.silent_mode else '关闭'}")

        # 主动脉结果统一后处理器（入库 + 滑窗/失败通知）与后台协调器
        self.aorta_slide_window = None
        self.aorta_progress_window = None
        self.aorta_result_handler = AortaResultHandler(self)
        self.aorta_subsystem = AortaSubsystem(self)
        self.aorta_subsystem.status_changed.connect(self._on_aorta_status_changed)
        self.aorta_subsystem.progress_updated.connect(self._on_aorta_progress_updated)

        # 对话框管理器
        self.dialog_manager = DialogManager(parent=None)
        self.dialog_manager.eval_confirmed.connect(
            self._on_eval_confirmed,
            type=Qt.QueuedConnection  # 确保在主线程执行
        )
        self.dialog_manager.set_silent_mode(getattr(self, 'silent_mode', False))  #

        # 向导管理器
        self.wizard_manager = WizardManager(self)

        # 系统托盘
        self.tray_manager = TrayManager(self, resource_path)
        self.tray_manager.setup_tray_icon()
        self.tray_manager.show_notification(
            "CT图像质控程序已启动",
            f"程序正在后台运行，监控目录: {self.scan_dir}\n模式: {self.active_template.get('data_source', {}).get('mode', 'unknown')}",
            5000
        )

        # 身份和云同步
        self.identity = self.active_template.get("identity", "branch")
        self.cloud_sync_manager = None

        # 分院模式：启动病例级云同步
        if self.identity == "branch":

            cloud_config = self.active_template.get("cloud_sync", {})

            if cloud_config.get("enabled", False):
                cloud_config = {
                    "api_url": cloud_config.get("api_url", ""),
                    "branch_id": self.active_template.get(
                        "branch_id",
                        ""
                    ),
                    "branch_name": self.active_template.get(
                        "branch_name",
                        "UNKNOWN"
                    ),
                    "upload_token": cloud_config.get(
                        "upload_token",
                        ""
                    ),
                    "timeout": cloud_config.get(
                        "timeout",
                        10
                    )
                }

                self.cloud_sync_manager = CloudSyncManager(
                    db_path=str(self.history_manager.db_path),
                    cloud_config=cloud_config,
                    sync_interval=60,
                    batch_size=20
                )

                self.cloud_sync_manager.start()

                logging.info("[AppManager] 病例级云同步已启动")


    def _init_data(self):
        """初始化数据"""
        # "空白占位"数据
        self.placeholder_data = np.zeros((1, 512, 512), dtype=np.int16)
        self.placeholder_meta = {
            'PatientName': '???',
            'PatientID': '??',
            'BodyPartExamined': 'PLACEHOLDER'
        }

        # 加载占位数据到共享DataManager
        self.data_manager.data = self.placeholder_data
        self.data_manager.metadata = self.placeholder_meta

        self.data_manager.clear_info_widget_data()  # 设置占位InfoWidget数据
        self.data_manager.set_default_window_level()
        self.data_manager.apply_window_level()

        # 清空预测结果
        self.data_manager.pred_results = {}

        self.current_file_list = []
        self.last_study_uid = None
        self.current_serie_meta = None
        self.current_study_dir = None
        self.current_study_uid = None

    def _start_background_tasks(self):
        """启动后台任务"""
        # 初始化模型线程
        self.HEAD_thread = HEAD_ModelProcessThread()
        self.CHEST_thread = CHEST_ModelProcessThread()

        # 使用 QueuedConnection 确保槽函数在主线程执行
        self.HEAD_thread.pred_finished.connect(
            self.show_results,
            type=Qt.QueuedConnection
        )
        self.CHEST_thread.pred_finished.connect(
            self.show_results,
            type=Qt.QueuedConnection
        )

        # update_progress 也需要 QueuedConnection（进度对话框更新）
        self.HEAD_thread.update_progress.connect(
            self.dialog_manager.update_eval_progress,
            type=Qt.QueuedConnection
        )
        self.CHEST_thread.update_progress.connect(
            self.dialog_manager.update_eval_progress,
            type=Qt.QueuedConnection
        )

        # 检查扫描目录是否存在
        scan_dir = self.active_template.get("scan_dir", "/")
        if not os.path.exists(scan_dir):
            logging.warning(f"[AppManager] 扫描目录不存在: {scan_dir}")
            if not self._handle_missing_scan_dir():
                # 用户未处理，监控不启动，其他功能正常
                logging.info("[AppManager] 后台监控未启动，等待用户手动配置")
                # 即使目录不存在，也创建 series_watcher，但不启动
                self.series_watcher = SeriesWatcher(self.active_template)
                #  启动结果轮询定时器
                self._start_result_timer()
                # 不调用 start()，监控处于暂停状态
                # 更新SCP管理器的系列监视器引用
                self.scp_manager.series_watcher = self.series_watcher
                return

        # 启动后台扫描任务（传入模板）
        self.series_watcher = SeriesWatcher(self.active_template)
        self.series_watcher.start()

        #  启动结果轮询定时器
        self._start_result_timer()

        # 更新SCP管理器的系列监视器引用
        self.scp_manager.series_watcher = self.series_watcher

        # 初始化SCP服务器（仅当模板模式为 scp 时）
        if self.active_template.get("data_source", {}).get("mode") == "scp":
            self.scp_manager.init_scp_server()

    def on_tray_icon_activated(self, reason):
        """托盘图标激活事件"""
        if reason == QSystemTrayIcon.Trigger or reason == QSystemTrayIcon.DoubleClick:
            self.show_ui()

    def show_ui(self):
        """显示UI主界面"""
        self.ui_manager.show_ui()

    def _on_eval_confirmed(self):
        """用户确认开始评估"""
        self._process_start_time = time.time()  # 记录完整操作开始时间
        self.dialog_manager.show_evaluation_progress()  # 显示进度对话框（独立）
        self.start_eval_with_cache()    # 启动评估流程（复用现有逻辑）

    def show_results(self, results, inference_time_ms):
        """展示质控结果"""
        # 只清洗 metadata（pydicom 对象），results 保持原始类型
        try:
            clean_metadata = self._sanitize_metadata(self.data_manager.metadata)
        except Exception as e:
            logging.error(f"[AppManager-show_results] metadata 清洗失败: {e}")
            clean_metadata = {}

        self.data_manager.metadata = clean_metadata

        # CHEST 数据：质控逻辑结束后异步触发主动脉分割（静默/非静默模式均触发）
        try:
            if determine_body_part(self.data_manager.metadata) == 'CHEST':
                self._trigger_aorta_background_segmentation()
        except Exception as e:
            logging.error(f"[AppManager-show_results] 触发主动脉后台分割异常: {e}")

        # 静默模式：跳过UI展示，只保存数据库和日志
        if getattr(self, 'silent_mode', False):
            logging.info("[AppManager-show_results] 静默模式：跳过UI展示，仅记录结果")
            self.data_manager.pred_results = results

            # 计算耗时
            process_time_ms = 0
            if self._process_start_time is not None:
                process_time_ms = int((time.time() - self._process_start_time) * 1000)
                self._process_start_time = None

            time_info = {"inference": inference_time_ms, "process": process_time_ms}

            # 保存到数据库
            body_part = determine_body_part(self.data_manager.metadata)
            device_id = self._get_device_id(self.data_manager.metadata)
            branch_name = self._get_branch_name()

            if body_part in {'HEAD', 'CHEST', 'UNKNOWN'}:
                try:
                    self.history_manager.save_case(
                        metadata=self.data_manager.metadata,
                        results=results,  # 原始 results，DatabaseManager 内部会清洗
                        dicom_path=self.data_manager.current_study_dir,
                        file_list=self.current_file_list,
                        body_part=body_part,
                        process_time_ms=json.dumps(time_info, ensure_ascii=False),
                        device_id=device_id,
                        branch_name=branch_name
                    )
                    self.case_saved.emit()

                    # 复用统一的云端推送方法
                    self._enqueue_cloud_sync(
                        self.data_manager.metadata
                    )

                except Exception as e:
                    logging.error(f"[AppManager-show_results] 静默模式保存失败: {e}")
            else:
                logging.warning(f"[AppManager-show_results] 静默模式：非目标部位 '{body_part}'，跳过保存")

            # 静默模式下不关闭进度对话框（因为根本没显示），直接重置
            self.dialog_manager.close_evaluation_progress()
            return  # ====== 静默模式直接返回，不执行任何UI操作 ======

        # 非静默模式：results 保持原始类型供 UI 使用
        self.data_manager.pred_results = results

        # 记录结果
        for task, res in results.items():
            logging.info(f"{task}：{res.get('status', 'UNKNOWN')} - {res.get('label', '未知')}")

        #  计算完整操作耗时
        process_time_ms = 0
        if self._process_start_time is not None:
            process_time_ms = int((time.time() - self._process_start_time) * 1000)
            self._process_start_time = None  # 重置

        #  组装时间 JSON
        time_info = {
            "inference": inference_time_ms,
            "process": process_time_ms
        }

        logging.info(f'[AppManager-show_results] 图像处理完成，推理耗时 {inference_time_ms}ms，完整耗时 {process_time_ms}ms')

        # 保存到数据库
        body_part = determine_body_part(self.data_manager.metadata)
        device_id = self._get_device_id(self.data_manager.metadata)
        branch_name = self._get_branch_name()

        #  防御性校验
        VALID_PARTS = {'HEAD', 'CHEST', 'UNKNOWN'}
        if body_part not in VALID_PARTS:
            logging.warning(
                f"[AppManager-show_results] 非目标部位 '{body_part}'，跳过数据库保存"
            )
            # 继续展示结果（滑窗/UI），但不保存数据库、不推送云端
            self.dialog_manager.set_evaluation_progress_finished()
            if self.ui_manager.should_use_slide_window():
                self.slide_window = SlideWindow(
                    self.data_manager.metadata,
                    results,  # 原始 results
                    self.open_ui,
                    self
                )
                self.slide_ready.emit()
            else:
                self.ui_manager.bring_to_front()
                self.ui_manager.ui_window.result_widget.fill_results_table(results)
            return

        try:
            self.history_manager.save_case(
                metadata=self.data_manager.metadata,
                results=results,  # 原始 results
                dicom_path=self.data_manager.current_study_dir,
                file_list=self.current_file_list,
                body_part=body_part,
                process_time_ms=json.dumps(time_info, ensure_ascii=False),
                device_id=device_id,
                branch_name=branch_name
            )
            self.case_saved.emit()  #  发射信号，通知数据库UI刷新

            self._enqueue_cloud_sync(
                self.data_manager.metadata
            )

        except Exception as e:
            logging.error(f"[AppManager-show_results] 保存历史记录到数据库失败: {e}")
            # 数据库保存失败不影响主流程，继续执行

        # 关闭进度对话框
        self.dialog_manager.set_evaluation_progress_finished()

        # 判断 ui_window 状态
        if self.ui_manager.should_use_slide_window():  # 需要 UIManager 支持
            #  检查是否有未处理的旧滑窗
            if hasattr(self, 'slide_window') and self.slide_window is not None:
                old_study = getattr(self.slide_window, 'metadata', {}).get('StudyInstanceUID', 'Unknown')[:40]
                new_study = self.data_manager.metadata.get('StudyInstanceUID', 'N/A')[:40]
                logging.warning(f'[AppManager-show_results] 旧滑窗未处理，被新结果覆盖，'
                                f'旧Study={old_study}, 新Study={new_study}')
                try:
                    self.slide_window.close()
                except Exception:
                    pass

            logging.info("[AppManager-show_results] ui_window 不存在或已关闭，创建滑窗提示")
            self.slide_window = SlideWindow(
                self.data_manager.metadata,
                results,  # 原始 results
                self.open_ui,
                self
            )
            self.slide_ready.emit()
        else:
            logging.info("[AppManager-show_results] 主窗口已存在，强制前置")
            self.ui_manager.bring_to_front()
            QApplication.alert(self.ui_manager.ui_window, 0)

            # 更新结果表格
            self.ui_manager.ui_window.result_widget.fill_results_table(results)

    def _trigger_aorta_background_segmentation(self):
        """将当前 CHEST 病例提交给主动脉分系统后台分割队列"""
        aorta_subsystem = getattr(self, 'aorta_subsystem', None)
        if aorta_subsystem is None:
            return

        metadata = self.data_manager.metadata or {}
        study_uid = (
            metadata.get('StudyInstanceUID')
            or getattr(self, 'current_study_uid', None)
            or getattr(self.data_manager, 'current_study_uid', None)
            or ''
        )
        study_dir = (
            getattr(self.data_manager, 'current_study_dir', None)
            or getattr(self, 'current_study_dir', None)
        )
        file_list = (
            getattr(self.data_manager, 'current_file_list', None)
            or getattr(self, 'current_file_list', None)
            or []
        )

        study_uid = str(study_uid or '').strip()
        if not study_uid:
            logging.warning("[AppManager] StudyInstanceUID 为空，跳过后台主动脉分析")
            return

        # 数据库中已有结果则跳过分析，不重复弹窗
        aorta_db = getattr(self, 'aorta_db', None)
        if aorta_db is not None:
            try:
                if aorta_db.has_result(study_uid):
                    logging.info("[AppManager] Study %s 已有主动脉结果，跳过重复后台分析",
                                 study_uid[:40])
                    return
            except Exception as e:
                logging.warning("[AppManager] 查询主动脉结果去重失败，继续分析: %s", e)

        aorta_subsystem.on_chest_qc_finished(
            study_uid=study_uid,
            study_dir=study_dir,
            file_list=list(file_list) if file_list else None,
            metadata=metadata,
        )

    def _enqueue_cloud_sync(self, metadata):
        """
        病例保存成功后加入云端同步队列
        不上传数据。
        只记录 StudyUID。
        """
        if not self.cloud_sync_manager:
            return
        try:
            study_uid = str(metadata.get("StudyInstanceUID","")).strip()
            if not study_uid:
                logging.warning("[CloudSync] StudyUID为空，跳过同步")
                return
            self.cloud_sync_manager.enqueue(study_uid)
            logging.info("[CloudSync] 已加入同步队列: %s", study_uid[:40])
        except Exception as e:
            logging.error(f"[CloudSync] 入队失败: {e}")

    @staticmethod
    def _get_device_id(metadata: dict) -> str:
        """获取设备编号"""
        manufacturer = str(metadata.get('Manufacturer', '')).strip()
        model = str(metadata.get('ManufacturerModelName', '')).strip()
        serial = str(metadata.get('DeviceSerialNumber', '')).strip()

        parts = [p for p in [manufacturer, model, serial] if p]
        device_id = '|'.join(parts) if parts else 'UNKNOWN'

        logging.info(f"[AppManager] 设备ID: {device_id}")
        return device_id

    @staticmethod
    def _sanitize_metadata(metadata: dict) -> dict:
        """
        强制转换 metadata 中的所有 pydicom 类型为 Python 原生类型
        防止 PersonName 等对象进入 Qt 信号槽或 JSON 序列化路径
        """
        if not metadata or not isinstance(metadata, dict):
            return {}

        clean = {}
        for k, v in metadata.items():
            # pydicom PersonName → str（解码 bytes）
            if hasattr(v, 'original_string'):
                # [修复] original_string 是 bytes，需要解码
                orig = v.original_string
                if isinstance(orig, bytes):
                    for enc in ('utf-8', 'gb18030'):
                        try:
                            clean[k] = orig.decode(enc)
                            break
                        except UnicodeDecodeError:
                            continue
                    else:
                        clean[k] = orig.decode('utf-8', errors='replace')
                else:
                    clean[k] = str(orig)
            elif hasattr(v, 'value') and hasattr(v, 'VR'):
                val = v.value
                if isinstance(val, bytes):
                    clean[k] = val.decode('utf-8', errors='replace')
                else:
                    clean[k] = str(val)
            else:
                clean[k] = str(v) if v is not None else ''
        return clean

    def _get_branch_name(self):
        return self.active_template.get(
            "branch_name",
            "UNKNOWN"
        )

    def open_ui(self, issue_key=None):
        """打开UI界面"""
        return self.ui_manager.open_ui(issue_key)

    def on_new_study_manual(self, study_dict):
        """处理新检查数据"""
        # [诊断] 确认槽函数被调用
        logging.info(f"[AppManager-DIAG] on_new_study_manual 被调用，"
                   f"当前线程: {threading.current_thread().name}, "
                   f"AppManager.thread(): {self.thread()}")

        file_list = study_dict.get('files', [])
        self.current_file_list = file_list
        study_uid = study_dict.get('StudyInstanceUID')

        logging.info(f"[AppManager-on_new_study_manual] ====== 收到新Study信号 ======")
        logging.info(f"[AppManager-on_new_study_manual] StudyUID: {study_uid[:40] if study_uid else 'None'}...")
        logging.info(f"[AppManager-on_new_study_manual] 文件数: {len(file_list)}")

        if not file_list:
            logging.warning("[AppManager-on_new_study_manual] 文件列表为空，直接返回")
            return

        # 记录元数据
        self.current_serie_meta = extract_metadata(file_list[0])
        self.current_study_dir = Path(file_list[0]).parent
        self.current_study_uid = study_uid

        logging.info(f"[AppManager-on_new_study_manual] 首个文件: {file_list[0]}")
        logging.info(f"[AppManager-on_new_study_manual] SeriesDescription: {self.current_serie_meta.get('SeriesDescription', 'N/A')}")
        logging.info(f"[AppManager-on_new_study_manual] determine_body_part: {determine_body_part(self.current_serie_meta)}")

        # 延长倒计时
        self.series_watcher.update_stable_seconds(1)

        # 同Study只提醒一次
        if self.last_study_uid == study_uid:
            logging.info("[AppManager-on_new_study_manual] 同Study重复触发，更新状态栏提示")
            if self.ui_manager.ui_window:
                self.ui_manager.ui_window.status_bar.showMessage(
                    f"数据已更新（{len(file_list)} 文件），请评估")
            return

        self.last_study_uid = study_uid
        logging.info("[AppManager-on_new_study_manual] 新Study，准备评估")

        # 根据配置决定自动或手动模式
        auto_eval = self.active_template.get("auto_evaluate", True)  # 默认自动
        logging.info(f"[AppManager-on_new_study_manual] auto_evaluate={auto_eval}")

        if auto_eval:
            logging.info("[AppManager-on_new_study_manual] 自动模式：直接触发评估")
            self._process_start_time = time.time()

            # 静默模式下不显示进度对话框
            if not getattr(self, 'silent_mode', False):
                self.dialog_manager.show_evaluation_progress()

            self.do_force_evaluate(self.current_study_dir, study_uid, file_list)
        else:
            # 静默模式下也自动评估（不弹确认框）
            if getattr(self, 'silent_mode', False):
                logging.info("[AppManager-on_new_study_manual] 静默模式：自动跳过确认对话框")
                self._process_start_time = time.time()
                # 静默模式下不显示进度对话框
                self.do_force_evaluate(self.current_study_dir, study_uid, file_list)
            else:
                logging.info("[AppManager-on_new_study_manual] 手动模式：弹出确认对话框")
                self.dialog_manager.show_eval_dialog()

    def start_eval_with_cache(self):
        """触发评估的逻辑（手动模式用）"""
        logging.info("[AppManager-start_eval_with_cache] ====== 用户确认评估 ======")
        try:
            if not hasattr(self, 'current_file_list') or not self.current_file_list:
                logging.error("[AppManager-start_eval_with_cache] current_file_list 为空或不存在")
                # 静默模式下只写日志不弹窗
                if not getattr(self, 'silent_mode', False):
                    self.dialog_manager.show_message_box("提示", "未找到有效序列，请在数据传输完毕后再点击'开始评估'按钮")
                self.dialog_manager.close_evaluation_progress()
                return

            logging.info(f"[AppManager-start_eval_with_cache] current_study_dir: {self.current_study_dir}")
            logging.info(f"[AppManager-start_eval_with_cache] current_study_uid: {self.current_study_uid[:40] if self.current_study_uid else 'None'}...")
            logging.info(f"[AppManager-start_eval_with_cache] 缓存文件数: {len(self.current_file_list)}")

            QThread.msleep(500)

            logging.info("[AppManager-start_eval_with_cache] 开始重新扫描Study目录...")
            result = pick_valid_series_for_watcher(
                study_dir=self.current_study_dir,
                study_uid=self.current_study_uid,
                attempt=2,
            )

            if result:
                logging.info(f"[AppManager-start_eval_with_cache] 重新扫描成功: {len(result.get('files', []))} 文件")
                logging.info(f"[AppManager-start_eval_with_cache] SeriesUID: {result.get('SeriesInstanceUID', 'N/A')[:40]}...")
            else:
                logging.warning("[AppManager-start_eval_with_cache] 重新扫描返回 None")

            if not result or not result.get('files'):
                logging.error("[AppManager-start_eval_with_cache] 未找到有效序列")
                # 静默模式下只写日志不弹窗
                if not getattr(self, 'silent_mode', False):
                    self.dialog_manager.show_warning_box("提示", "未找到有效序列，请确认数据已完整！")
                self.dialog_manager.close_evaluation_progress()
                return

            latest_files = result['files']
            self.current_file_list = latest_files
            logging.info(f"[AppManager-start_eval_with_cache] 最终评估文件数: {len(latest_files)}")

            logging.info("[AppManager-start_eval_with_cache] 调用 do_force_evaluate()...")
            self.do_force_evaluate(
                self.current_study_dir,
                self.current_study_uid,
                latest_files,
            )
            logging.info("[AppManager-start_eval_with_cache] do_force_evaluate() 调用完成")

        except Exception as e:
            logging.error(f"[AppManager-start_eval_with_cache] 异常: {e}")
            logging.error(traceback.format_exc())
            # 静默模式下只写日志不弹窗
            if not getattr(self, 'silent_mode', False):
                self.dialog_manager.show_error_box("错误", f"评估过程中出现错误: {str(e)}")
            self.dialog_manager.close_evaluation_progress()

    def do_force_evaluate(self, study_dir: Path, study_uid: str, file_list: list):
        """用户确认数据已到齐，立即评估"""
        logging.info(f"[AppManager-do_force_evaluate] ====== 开始强制评估 ======")
        logging.info(f"[AppManager-do_force_evaluate] study_dir: {study_dir}")
        logging.info(f"[AppManager-do_force_evaluate] study_uid: {study_uid[:40] if study_uid else 'None'}...")
        logging.info(f"[AppManager-do_force_evaluate] file_list 长度: {len(file_list)}")

        try:
            image_data, new_meta, filtered_files = load_dcm_data(
                study_dir,
                study_uid=study_uid,
                file_list=file_list
            )

            if image_data is None:
                logging.error("[AppManager-do_force_evaluate] load_dcm_data 返回 None")
                if not getattr(self, 'silent_mode', False):
                    self.dialog_manager.show_error_box("错误", "DICOM 加载失败！")
                self.dialog_manager.close_evaluation_progress()
                return

            logging.info(f"[AppManager-do_force_evaluate] DICOM加载成功: shape={image_data.shape}, dtype={image_data.dtype}")

            success = self.data_manager.set_dcm_data(
                image_data=image_data,
                metadata=new_meta,
                study_dir=str(study_dir),
                study_uid=study_uid,
                file_list=filtered_files
            )

            if not success:
                logging.error("[AppManager-do_force_evaluate] DataManager.set_dcm_data 失败")
                if not getattr(self, 'silent_mode', False):
                    self.dialog_manager.show_error_box("错误", "数据加载失败！")
                self.dialog_manager.close_evaluation_progress()
                return

            body = determine_body_part(new_meta)
            logging.info(f"[AppManager-do_force_evaluate] determine_body_part 返回: {body}")
            logging.info(f"[AppManager-do_force_evaluate] metadata: BodyPart={new_meta.get('BodyPartExamined','N/A')}, SeriesDesc={new_meta.get('SeriesDescription','N/A')}, Protocol={new_meta.get('ProtocolName','N/A')}")

            if body == 'HEAD':
                thread = self.HEAD_thread
                logging.info("[AppManager-do_force_evaluate] 选择 HEAD 模型线程")
            elif body == 'CHEST':
                thread = self.CHEST_thread
                logging.info("[AppManager-do_force_evaluate] 选择 CHEST 模型线程")
            else:
                logging.warning(f"[AppManager-do_force_evaluate] 未知部位: {body}，终止评估")
                if not getattr(self, 'silent_mode', False):
                    self.dialog_manager.show_warning_box("警告", f"未知部位: {body}，无法启动模型。")
                self.dialog_manager.close_evaluation_progress()
                return

            self.current_thread = thread

            logging.info("[AppManager-do_force_evaluate] 调用 thread.pred()...")
            thread.pred(data=image_data)
            logging.info("[AppManager-do_force_evaluate] thread.pred() 调用完成")

        except Exception as e:
            logging.error(f"[AppManager-do_force_evaluate] 异常: {e}")
            logging.error(traceback.format_exc())
            if not getattr(self, 'silent_mode', False):
                self.dialog_manager.show_error_box("错误", f"评估过程中出现错误: {str(e)}")
            self.dialog_manager.close_evaluation_progress()

    def open_settings(self):
        """打开设置对话框"""
        dialog = SettingsDialog(self)
        dialog.exec_()

    def _update_main_status_bar(self, message: str):
        """在存在主界面时更新状态栏提示"""
        ui = getattr(getattr(self, 'ui_manager', None), 'ui_window', None)
        if ui is not None and getattr(ui, 'status_bar', None) is not None:
            try:
                ui.status_bar.showMessage(message)
            except Exception:
                pass

    def _ensure_aorta_progress_window(self, info=None):
        """非静默模式下创建/获取后台分析进度浮窗"""
        if getattr(self, 'silent_mode', False):
            return None
        win = getattr(self, 'aorta_progress_window', None)
        if win is None:
            try:
                win = AortaProgressWindow(info=info, app_manager=self)
                logging.info("[AppManager] 已显示主动脉后台分析进度浮窗")
            except Exception as e:
                logging.error("[AppManager] 创建主动脉进度浮窗失败: %s", e)
                return None
        elif info:
            win.set_case_info(info)
        return win

    def _close_aorta_progress_window(self):
        """关闭后台分析进度浮窗（结果/失败滑窗弹出或退出时调用）"""
        win = getattr(self, 'aorta_progress_window', None)
        if win is not None:
            try:
                win.close_safely()
            except Exception:
                pass
            self.aorta_progress_window = None

    def _on_aorta_status_changed(self, message: str):
        logging.info("[AppManager-aorta-status] %s", message)
        self._update_main_status_bar(message)
        if getattr(self, 'silent_mode', False):
            return
        if (message.startswith('主动脉后台分析完成')
                or message.startswith('主动脉后台分析失败')
                or message.startswith('主动脉后台分析入库失败')):
            self._close_aorta_progress_window()
            return
        win = self._ensure_aorta_progress_window()
        if win is not None:
            win.update_status(message)

    def _on_aorta_progress_updated(self, study_uid: str, cur: int, tot: int, msg: str):
        logging.info("[AppManager-aorta-progress] study=%s %s/%s %s",
                     str(study_uid)[:40], cur, tot, msg)
        text = f"主动脉后台分析 [{str(study_uid)[:8]}] {msg}"
        if tot and tot > 1:
            text += f" ({cur}/{tot})"
        self._update_main_status_bar(text)
        if getattr(self, 'silent_mode', False):
            return
        win = self._ensure_aorta_progress_window(info={'study_uid': study_uid})
        if win is not None:
            win.update_progress(cur, tot, msg)

    def quit_app(self):
        """退出应用程序"""
        logging.info("正在关闭应用程序...")

        # 手动分割/分类运行中禁止退出程序
        ui_win = getattr(getattr(self, 'ui_manager', None), 'ui_window', None)
        if ui_win is not None and hasattr(ui_win, 'is_aorta_manual_busy') and ui_win.is_aorta_manual_busy():
            QMessageBox.information(
                None,
                "正在处理中",
                "主动脉分割/分类正在进行，请等待完成后再退出程序。"
            )
            return

        # 关闭主动脉进度浮窗
        self._close_aorta_progress_window()

        # 关闭主动脉结果滑窗
        aorta_slide = getattr(self, 'aorta_slide_window', None)
        if aorta_slide is not None:
            try:
                aorta_slide.close()
            except Exception:
                pass

        # 真正退出时关闭UI窗口并清理VTK资源
        if self.ui_manager and self.ui_manager.ui_window:
            if hasattr(self.ui_manager.ui_window, 'shutdown'):
                self.ui_manager.ui_window.shutdown()
            else:
                self.ui_manager.ui_window.close()

        #  停止结果轮询定时器
        if hasattr(self, 'result_timer') and self.result_timer is not None:
            self.result_timer.stop()
            logging.info("[AppManager] 结果轮询定时器已停止")

        #  停止主动脉后台分割协调器
        if getattr(self, 'aorta_subsystem', None):
            self.aorta_subsystem.stop()

        #  停止云端同步线程
        if self.cloud_sync_manager:
            self.cloud_sync_manager.stop()
            logging.info("[AppManager] 云端同步已停止")

        # 停止各个管理器
        self.scp_manager.stop()
        self.tray_manager.hide()

        # 退出应用程序
        QApplication.quit()
        self.close()
        sys.exit()

    def load_history_case(self, study_uid: str):
        """历史回看入口"""
        if self.ui_manager.ui_window is None:
            self.show_ui()

        self.ui_manager.ui_window.load_history_case(study_uid)

    def open_aorta_result(self, study_uid: str, slide_info=None):
        """从主动脉结果滑窗“查看细节”进入分系统并打开病例/结果"""
        try:
            self._close_aorta_progress_window()
            ui = self.ui_manager.open_ui()
            if ui is None:
                self.show_ui()
                ui = self.ui_manager.ui_window
            if ui is not None and hasattr(ui, 'show_aorta_case_result'):
                ui.show_aorta_case_result(study_uid, slide_info=slide_info)
            else:
                logging.error("[AppManager] UI 窗口不支持 show_aorta_case_result")
        except Exception as e:
            logging.error("[AppManager] 打开主动脉病例详情失败: %s\n%s", e, traceback.format_exc())

    def update_scan_dir(self, new_dir, save_config: bool = True):
        """统一更新扫描目录：同步 AppManager / 模板 / 配置 / SeriesWatcher"""
        if not new_dir:
            return
        new_dir = str(new_dir)
        self.scan_dir = new_dir
        if isinstance(getattr(self, 'active_template', None), dict):
            self.active_template['scan_dir'] = new_dir

        try:
            self.config_manager.update_scan_dir(new_dir)
        except Exception as e:
            logging.warning("[AppManager] 更新 ConfigManager 扫描目录失败: %s", e)

        if save_config:
            try:
                self._save_active_template()
            except Exception as e:
                logging.warning("[AppManager] 保存模板扫描目录失败: %s", e)

        watcher = getattr(self, 'series_watcher', None)
        if watcher is not None:
            old_template = getattr(watcher, 'template', None)
            if isinstance(old_template, dict):
                new_template = {**old_template, 'scan_dir': new_dir}
            elif isinstance(getattr(self, 'active_template', None), dict):
                new_template = {**self.active_template, 'scan_dir': new_dir}
            else:
                new_template = {'scan_dir': new_dir}
            try:
                watcher.update_scan_dir(new_template)
            except Exception as e:
                logging.error("[AppManager] 更新 SeriesWatcher 扫描目录失败: %s", e)

        logging.info("[AppManager] 扫描目录已更新并同步: %s", new_dir)

    def _prompt_select_template(self):
        """模板丢失时，弹窗让用户选择模板文件"""
        reply = QMessageBox.question(
            self,
            "模板文件丢失",
            "当前激活的模板文件不存在或已损坏。\n\n"
            "是否立即选择新的模板文件？",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.No:
            sys.exit(1)

        default_dir = os.path.join(os.getenv('APPDATA', ''), 'CTQualityControlApp')
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择分院模板文件",
            default_dir,
            "YAML 模板文件 (*.yaml *.yml)"
        )

        if not file_path:
            sys.exit(1)

        try:
            self.template_manager.set_active_template(file_path)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法加载模板:\n{str(e)}")
            sys.exit(1)

    def _handle_missing_scan_dir(self) -> bool:
        """处理扫描目录不存在的情况，返回是否成功处理"""
        from PyQt5.QtWidgets import QMessageBox, QFileDialog

        msg = QMessageBox(self)
        msg.setWindowTitle("扫描目录不存在")
        msg.setText(f"配置的扫描目录不存在:\n{self.active_template.get('scan_dir', '/')}\n\n"
                    f"请选择操作:")
        msg.setIcon(QMessageBox.Warning)

        btn_select = msg.addButton("选择新目录", QMessageBox.ActionRole)
        btn_settings = msg.addButton("打开设置", QMessageBox.ActionRole)
        btn_cancel = msg.addButton("稍后处理", QMessageBox.RejectRole)

        msg.exec_()

        if msg.clickedButton() == btn_select:
            # 选择新目录
            new_dir = QFileDialog.getExistingDirectory(
                self, "选择扫描目录", os.path.expanduser("~")
            )
            if new_dir:
                # 统一更新模板/配置/监视器
                self.update_scan_dir(new_dir)
                logging.info(f"[AppManager] 扫描目录已同步更新到配置: {new_dir}")
                return True
            return False

        elif msg.clickedButton() == btn_settings:
            # 打开设置对话框
            self.open_settings()
            return False  # 设置保存后会重启，这里不直接处理

        else:
            # 取消
            return False

    def _save_active_template(self):
        """保存当前激活模板到其 yaml 文件"""
        try:
            template_path = self.template_manager.active_template_path
            if template_path and os.path.exists(template_path):
                import yaml
                with open(template_path, 'w', encoding='utf-8') as f:
                    yaml.dump(self.active_template, f, allow_unicode=True, sort_keys=False)
                logging.info(f"[AppManager] 模板已保存: {template_path}")
        except Exception as e:
            logging.error(f"[AppManager] 保存模板失败: {e}")

    def _start_result_timer(self):
        """启动结果轮询定时器"""
        self.result_timer = QTimer()
        self.result_timer.timeout.connect(self._check_pending_results)
        self.result_timer.start(200)  # 每 200ms 检查一次
        logging.info("[AppManager] 结果轮询定时器已启动，间隔 200ms")

    def _check_pending_results(self):
        """轮询 SeriesWatcher 的 pending_results 队列，解决跨线程信号丢失问题"""
        if not hasattr(self, 'series_watcher') or self.series_watcher is None:
            return
        while True:
            try:
                info = self.series_watcher.pending_results.get_nowait()
                logging.info("[AppManager-_check_pending_results] 从队列获取新Study，"
                           "SeriesUID=%s, 文件数=%d",
                           info.get('SeriesInstanceUID', 'N/A')[:40],
                           len(info.get('files', [])))
                self.on_new_study_manual(info)
            except queue.Empty:
                break
            except Exception as e:
                logging.error(f"[AppManager-_check_pending_results] 处理队列异常: {e}")
                continue  # 继续处理下一项，不要中断


# 文件开头保持现有代码，但在 main 块中重新配置日志
if __name__ == "__main__":
    # Pyinstaller fix：stderr 已在模块顶部重定向到 crash 日志，这里仅处理 None 情况
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w')
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w')

    # 重新配置日志（覆盖之前的配置）
    import logging
    from LogHandler import global_handler  # 导入

    root_logging = logging.getLogger()
    root_logging.setLevel(logging.INFO)

    # 清除所有现有 handlers
    for h in root_logging.handlers[:]:
        root_logging.removeHandler(h)

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 添加 StreamHandler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root_logging.addHandler(stream_handler)

    # 添加 FileHandler（关键！）
    file_handler = WeeklyDateRotatingHandler(log_file)
    file_handler.setFormatter(formatter)
    root_logging.addHandler(file_handler)

    # 添加 GUI Handler（只调用一次，内部已添加）
    gui_handler = global_handler()
    # global_handler() 内部已经设置了 formatter 并添加了 handler，不需要重复 addHandler

    logging.info('主函数开始')
    multiprocessing.freeze_support()
    logging.info('多进程入口')

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    # 设置应用程序图标
    app.setWindowIcon(QIcon(resource_path(os.path.join(".", "logo.ico"))))

    logging.info('开始运行程序')
    exe = AppManager()

    sys.exit(app.exec_())
