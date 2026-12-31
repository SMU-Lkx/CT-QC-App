# AppV4_Cloud/AortaSegmentation.py
# -*- coding: utf-8 -*-
"""
主动脉分割服务模块。

职责：
1. 封装 Models/aorta_seg 分割推理入口（延迟导入，避免拖慢软件启动）。
2. 提供手动按钮使用的分割后台线程 AortaSegmentationThread。
3. 提供主流程后台分割使用的纯函数 run_aorta_segmentation。
4. 主动脉分系统失败日志记录（主动脉分系统失败数据）。
"""
import datetime
import logging
import os
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


@dataclass
class AortaSegResult:
    """主动脉分析结果对象（分割 + 分类，供后续数据库保存/界面回显使用）"""
    study_uid: str
    series_uid: str
    study_dir: str
    folder_name: str
    metadata: Dict[str, Any]
    spacing: np.ndarray
    mask: np.ndarray
    elapsed_seconds: float
    classification: Any = None          # AortaClassificationResult（后台流程两者都成功后才填充）
    cls_elapsed_seconds: float = 0.0
    file_list: Optional[List[str]] = None   # 选中的 DICOM 序列文件列表（用于数据库记录与重读）


def validate_aorta_mask(mask) -> tuple:
    """
    校验分割结果 mask 是否有效。

    :return: (ok: bool, reason: str)
    """
    if mask is None:
        return False, "分割结果为空（None）"
    arr = np.asarray(mask)
    if arr.ndim != 3:
        return False, f"分割结果维度异常: shape={arr.shape}"
    if not np.any(arr > 0):
        return False, "分割结果为空（无有效主动脉体素）"
    unique_values = np.unique(arr)
    invalid = [int(v) for v in unique_values if int(v) not in (0, 1, 2)]
    if invalid:
        return False, f"分割结果标签异常（仅允许0/1/2）: {invalid}"
    return True, ""


# ==================== 分割算法入口（延迟导入） ====================

def _load_seg_module():
    """延迟导入分割推理模块，避免启动阶段加载 torch / monai"""
    from Models.aorta_seg import aorta_seg_inference
    return aorta_seg_inference


def get_seg_mode_description(data: np.ndarray, spacing: np.ndarray) -> str:
    """根据数据尺寸/spacing 获取分割运行模式描述，用于界面提示"""
    seg = _load_seg_module()
    if seg.detect_gpu_capable():
        return "GPU (CUDA)"
    win_count = seg.calc_window_count_after_resample(data.shape, spacing)
    max_windows = seg.SEG_CONFIG.get("max_windows", 300)
    if win_count > max_windows:
        return f"CPU+ROI裁剪 (窗口数 {win_count} > {max_windows})"
    return f"CPU ({win_count} 个窗口)"


_segmentation_lock = threading.Lock()


def run_aorta_segmentation(data: np.ndarray,
                           spacing: np.ndarray,
                           progress_callback: Optional[Callable] = None) -> np.ndarray:
    """
    同步执行主动脉分割。

    使用进程内锁串行化分割推理：算法模块内部使用全局 tqdm 回调中继，
    且 CPU 推理占用较高，避免手动分割与后台分割同时执行导致互相干扰。

    :param data: (Z, Y, X) 原始 HU 数组
    :param spacing: (Z, Y, X) spacing
    :param progress_callback: callable(current, total, msg)
    :return: (Z, Y, X) uint8 mask，0=背景，1=真腔，2=假腔
    """
    with _segmentation_lock:
        seg = _load_seg_module()
        return seg.segment_aorta(data, spacing, progress_callback=progress_callback)


class AortaSegmentationThread(QThread):
    """手动分割按钮使用的后台线程，避免阻塞界面"""
    progress = pyqtSignal(int, int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, data: np.ndarray, spacing: np.ndarray, parent=None):
        super().__init__(parent)
        self.data = data
        self.spacing = spacing

    def run(self):
        try:
            mask = run_aorta_segmentation(
                self.data,
                self.spacing,
                progress_callback=lambda cur, tot, msg: self.progress.emit(cur, tot, msg)
            )
            self.succeeded.emit(mask)
        except Exception as e:
            logger.error("[AortaSegmentationThread] 分割异常: %s\n%s", e, traceback.format_exc())
            self.failed.emit(str(e) if str(e) else traceback.format_exc())


# ==================== 失败日志 ====================

_FAILURE_LOG_DIR = os.path.join(os.getenv('APPDATA', os.path.expanduser('~')), 'CTQualityControlApp')
_FAILURE_LOG_FILE = os.path.join(_FAILURE_LOG_DIR, '主动脉分系统失败数据.log')


class AortaFailureLogger:
    """主动脉分系统失败数据日志记录器"""

    def __init__(self):
        self._failure_count = 0

    @property
    def log_path(self) -> str:
        return _FAILURE_LOG_FILE

    def record_failure(self, study_uid: Optional[str], folder_name: Optional[str],
                       stage: str, reason: Optional[str]) -> str:
        """
        写入一条失败记录。

        :param study_uid: DICOM StudyInstanceUID
        :param folder_name: 每例患者 DICOM 数据文件夹名
        :param stage: 失败部分（分割失败 / 分类失败）
        :param reason: 失败原因（异常信息，无则写 Null）
        """
        os.makedirs(_FAILURE_LOG_DIR, exist_ok=True)
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        clean_reason = str(reason).replace('\n', ' ').strip() if reason else 'Null'
        line = (
            f"{timestamp}\t"
            f"{study_uid or 'UNKNOWN'}\t"
            f"{folder_name or 'UNKNOWN'}\t"
            f"{stage}\t"
            f"{clean_reason}\n"
        )
        try:
            with open(_FAILURE_LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(line)
        except Exception as e:
            logger.error("[AortaFailureLogger] 写失败日志失败: %s", e)
        self._failure_count += 1
        logger.warning("[主动脉分系统失败] study_uid=%s, folder=%s, stage=%s, reason=%s",
                       study_uid, folder_name, stage, clean_reason)
        return _FAILURE_LOG_FILE

    def get_failure_count(self) -> int:
        """获取本次运行期间累计失败总数"""
        return self._failure_count

    def format_failure_popup(self, study_uid: Optional[str], folder_name: Optional[str],
                             stage: str, reason: Optional[str]) -> str:
        """生成失败弹窗提示文案（包含日志路径与本次运行失败总数）"""
        clean_reason = str(reason).strip() if reason else 'Null'
        return (
            f"主动脉分系统{stage}\n\n"
            f"StudyInstanceUID: {study_uid or 'UNKNOWN'}\n"
            f"病例文件夹: {folder_name or 'UNKNOWN'}\n"
            f"失败原因: {clean_reason}\n\n"
            f"日志文件: {self.log_path}\n"
            f"本时间段内失败总数: {self.get_failure_count()}"
        )


_failure_logger_instance: Optional[AortaFailureLogger] = None


def get_aorta_failure_logger() -> AortaFailureLogger:
    """获取全局失败日志记录器单例"""
    global _failure_logger_instance
    if _failure_logger_instance is None:
        _failure_logger_instance = AortaFailureLogger()
    return _failure_logger_instance
