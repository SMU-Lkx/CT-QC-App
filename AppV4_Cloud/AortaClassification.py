# AppV4_Cloud/AortaClassification.py
# -*- coding: utf-8 -*-
"""
主动脉分类诊断服务模块（第二部分）。

职责：
1. 封装 Models/aorta_class 三分类推理入口（延迟导入）。
2. 提供手动“疾病诊断”按钮使用的分类后台线程 AortaClassificationThread。
3. 提供主流程后台分类使用的纯函数 run_aorta_classification。
"""
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# 分类模型类别顺序（与 V3 保持一致）：
# 0 = 阴性，1 = 主动脉夹层，2 = 主动脉瘤
AORTA_CLASS_NAMES = {
    0: '阴性',
    1: '主动脉夹层',
    2: '主动脉瘤',
}


@dataclass
class AortaClassificationResult:
    """主动脉三分类结果对象（供界面展示与后续数据库入库使用）"""
    prob_class_0: float          # 阴性概率
    prob_class_1: float          # 主动脉夹层概率
    prob_class_2: float          # 主动脉瘤概率
    predicted_class: int         # 预测类别：0=阴性, 1=主动脉夹层, 2=主动脉瘤
    class_name: str              # 预测类别名称
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'prob_class_0': self.prob_class_0,
            'prob_class_1': self.prob_class_1,
            'prob_class_2': self.prob_class_2,
            'predicted_class': self.predicted_class,
            'class_name': self.class_name,
            'elapsed_seconds': self.elapsed_seconds,
        }


def _load_classification_module():
    """延迟导入分类推理模块，避免启动阶段加载模型/依赖"""
    from Models.aorta_class import aorta_class_inference
    return aorta_class_inference


def run_aorta_classification(image_data: np.ndarray,
                             mask_data: np.ndarray,
                             progress_callback: Optional[Callable] = None) -> AortaClassificationResult:
    """
    同步执行主动脉三分类预测。

    :param image_data: (Z, Y, X) 原始 HU 数组
    :param mask_data: (Z, Y, X) 主动脉分割 mask（0=背景，1=真腔，2=假腔）
    :param progress_callback: 可选进度回调 callable(msg: str)
    :return: AortaClassificationResult
    """
    started = time.time()
    module = _load_classification_module()
    raw = module.predict_aorta_threeclass(
        image_data, mask_data, progress_callback=progress_callback
    )
    elapsed = time.time() - started
    return AortaClassificationResult(
        prob_class_0=float(raw['prob_class_0']),
        prob_class_1=float(raw['prob_class_1']),
        prob_class_2=float(raw['prob_class_2']),
        predicted_class=int(raw['predicted_class']),
        class_name=raw.get('class_name', AORTA_CLASS_NAMES[int(raw['predicted_class'])]),
        elapsed_seconds=elapsed,
    )


class AortaClassificationThread(QThread):
    """手动“疾病诊断”按钮使用的分类后台线程"""
    progress = pyqtSignal(str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, image_data: np.ndarray, mask_data: np.ndarray, parent=None):
        super().__init__(parent)
        self.image_data = image_data
        self.mask_data = mask_data

    def run(self):
        try:
            result = run_aorta_classification(
                self.image_data,
                self.mask_data,
                progress_callback=lambda msg: self.progress.emit(msg)
            )
            self.succeeded.emit(result)
        except Exception as e:
            logger.error("[AortaClassificationThread] 分类异常: %s\n%s",
                         e, traceback.format_exc())
            self.failed.emit(str(e) if str(e) else traceback.format_exc())
