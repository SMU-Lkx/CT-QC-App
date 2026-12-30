# AppV4_Cloud/AortaSubsystem.py
# -*- coding: utf-8 -*-
"""
主动脉夹层诊断分系统后台协调器。

职责：
1. 接收主流程 CHEST 质控完成事件，异步执行“读取 DICOM → 主动脉分割”。
2. 串行处理后台任务（CPU 推理耗时较长，避免并发导致资源耗尽）。
3. 分割完成后按 study_uid 暂存结果，并通过 segmentation_ready 信号/回调交给后续分类与入库模块。
4. 分割失败写入失败日志并弹窗提示（含日志路径与本次运行失败总数）。
"""
import logging
import queue
import threading
import time
import traceback
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtWidgets import QMessageBox

from AortaDataLoader import load_aorta_case
from AortaClassification import run_aorta_classification
from AortaSegmentation import (AortaSegResult, get_aorta_failure_logger,
                               run_aorta_segmentation)

logger = logging.getLogger(__name__)


class _AortaWorkerEmitter(QObject):
    """跨线程信号发射器（工作线程 emit，主线程接收）"""
    progress = pyqtSignal(str, int, int, str)
    succeeded = pyqtSignal(str, object)
    failed = pyqtSignal(str, str, str, str)


class AortaSubsystem(QObject):
    """主动脉分系统后台协调器（由 AppManager 持有）"""

    segmentation_ready = pyqtSignal(str, object)  # (study_uid, AortaSegResult)

    def __init__(self, app_manager=None):
        super().__init__(app_manager)
        self.app_manager = app_manager

        self._emitter = _AortaWorkerEmitter()
        self._emitter.progress.connect(self._on_progress)
        self._emitter.succeeded.connect(self._on_succeeded)
        self._emitter.failed.connect(self._on_failed)

        self._task_queue = queue.Queue()
        self._active_uids = set()      # 正在排队/执行中的 study_uid（主线程访问）
        self._results = {}             # study_uid -> AortaSegResult
        self._stop_event = threading.Event()
        self._ready_callback = None

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="AortaBackgroundWorker",
            daemon=True,
        )
        self._worker.start()
        logger.info("[AortaSubsystem] 主动脉后台分割协调器已启动")

    # ==================== 对外接口 ====================

    def set_segmentation_ready_callback(self, callback):
        """设置分割完成回调（供后续分类/入库模块接入）"""
        self._ready_callback = callback

    def get_result(self, study_uid: str):
        """按 StudyInstanceUID 获取已分割结果"""
        return self._results.get(study_uid)

    def on_chest_qc_finished(self, study_uid: str, study_dir, file_list=None, metadata=None):
        """
        主流程 CHEST 质控完成后的触发入口。
        只做入队，立即返回，不阻塞主流程。
        """
        uid = str(study_uid or (metadata or {}).get('StudyInstanceUID', '') or '').strip()
        if not uid:
            logger.warning("[AortaSubsystem] StudyInstanceUID 为空，跳过后台主动脉分割")
            return
        if uid in self._active_uids:
            logger.info("[AortaSubsystem] 该病例已在后台分割队列中，跳过重复触发: %s", uid[:40])
            return

        folder_name = Path(study_dir).name if study_dir else ''
        task = {
            'study_uid': uid,
            'study_dir': str(study_dir) if study_dir else '',
            'file_list': list(file_list) if file_list else None,
            'folder_name': folder_name,
        }
        self._active_uids.add(uid)
        self._task_queue.put(task)
        logger.info("[AortaSubsystem] CHEST 病例已加入主动脉后台分割队列: study_uid=%s, folder=%s",
                    uid[:40], folder_name)

    def stop(self):
        """停止后台协调器（退出程序时调用）"""
        self._stop_event.set()
        self._task_queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=0.5)
        logger.info("[AortaSubsystem] 主动脉后台分割协调器已停止")

    # ==================== 后台工作线程 ====================

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                task = self._task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                break
            self._process_task(task)

    @staticmethod
    def _error_reason(e):
        return str(e) if str(e) else traceback.format_exc()

    def _process_task(self, task):
        study_uid = task['study_uid']
        folder_name = task.get('folder_name', '')

        # 阶段1：读取并标准化病例数据（失败归为分割失败）
        try:
            case = load_aorta_case(
                study_dir=task['study_dir'],
                file_list=task.get('file_list'),
                study_uid=study_uid if study_uid else None,
            )
            folder_name = case.folder_name or folder_name
        except Exception as e:
            logger.error("[AortaSubsystem] 后台读取病例失败 study_uid=%s: %s\n%s",
                         study_uid, e, traceback.format_exc())
            self._emitter.failed.emit(study_uid, folder_name, "分割失败", self._error_reason(e))
            return

        # 阶段2：主动脉分割
        last_state = {'msg': '', 'bucket': -1}

        def _seg_progress(cur, tot, msg):
            current_msg = msg or ''
            if current_msg != last_state['msg']:
                last_state['msg'] = current_msg
                last_state['bucket'] = -1
                self._emitter.progress.emit(study_uid, cur, tot, current_msg)
            if tot > 1:
                step = max(1, tot // 20)
                bucket = cur // step
                if bucket != last_state['bucket']:
                    last_state['bucket'] = bucket
                    self._emitter.progress.emit(study_uid, cur, tot,
                                                current_msg or "正在推理...")

        try:
            start_time = time.time()
            mask = run_aorta_segmentation(case.data, case.spacing,
                                          progress_callback=_seg_progress)
            seg_elapsed = time.time() - start_time
        except Exception as e:
            logger.error("[AortaSubsystem] 后台分割失败 study_uid=%s: %s\n%s",
                         study_uid, e, traceback.format_exc())
            self._emitter.failed.emit(study_uid, folder_name, "分割失败", self._error_reason(e))
            return

        # 阶段3：分割成功后进行分类诊断（失败归为分类失败，不产生完整结果）
        last_cls_msg = {'msg': None}

        def _cls_progress(msg):
            if msg != last_cls_msg['msg']:
                last_cls_msg['msg'] = msg
                self._emitter.progress.emit(study_uid, 0, 1, msg)

        try:
            cls_result = run_aorta_classification(case.data, mask,
                                                  progress_callback=_cls_progress)
        except Exception as e:
            logger.error("[AortaSubsystem] 后台分类失败 study_uid=%s: %s\n%s",
                         study_uid, e, traceback.format_exc())
            self._emitter.failed.emit(study_uid, folder_name, "分类失败", self._error_reason(e))
            return

        result = AortaSegResult(
            study_uid=case.study_uid or study_uid,
            series_uid=case.series_uid,
            study_dir=case.study_dir,
            folder_name=case.folder_name,
            metadata=case.metadata,
            spacing=case.spacing,
            mask=mask,
            elapsed_seconds=seg_elapsed,
            classification=cls_result,
            cls_elapsed_seconds=cls_result.elapsed_seconds,
        )
        self._emitter.succeeded.emit(study_uid, result)

    # ==================== 主线程槽函数 ====================

    def _on_progress(self, study_uid, cur, tot, msg):
        logger.debug("[AortaSubsystem] study=%s progress=%s/%s %s",
                     study_uid[:40], cur, tot, msg)

    def _on_succeeded(self, study_uid, result):
        self._active_uids.discard(study_uid)
        uid = getattr(result, 'study_uid', '') or study_uid
        if uid:
            self._results[uid] = result
        self._results[study_uid] = result
        cls_result = getattr(result, 'classification', None)
        if cls_result is not None:
            logger.info(
                "[AortaSubsystem] 后台主动脉分割+分类完成: study_uid=%s, mask_shape=%s, "
                "分割耗时=%.1fs, 分类耗时=%.1fs, 预测=%s (p0=%.3f, p1=%.3f, p2=%.3f)",
                study_uid[:40], result.mask.shape, result.elapsed_seconds,
                result.cls_elapsed_seconds, cls_result.class_name,
                cls_result.prob_class_0, cls_result.prob_class_1, cls_result.prob_class_2
            )
        else:
            logger.info("[AortaSubsystem] 后台主动脉分割完成: study_uid=%s, shape=%s, 耗时=%.1fs",
                        study_uid[:40], result.mask.shape, result.elapsed_seconds)

        # 后续数据库入库模块接入点（仅在分割与分类都成功后触发）
        if self._ready_callback is not None:
            try:
                self._ready_callback(result)
            except Exception as e:
                logger.error("[AortaSubsystem] 分析完成回调执行失败: %s\n%s", e, traceback.format_exc())
        self.segmentation_ready.emit(study_uid, result)

    def _on_failed(self, study_uid, folder_name, stage, reason):
        self._active_uids.discard(study_uid)
        failure_logger = get_aorta_failure_logger()
        failure_logger.record_failure(
            study_uid=study_uid,
            folder_name=folder_name,
            stage=stage,
            reason=reason,
        )
        try:
            parent = self.app_manager if isinstance(self.app_manager, QObject) else None
            QMessageBox.warning(
                parent,
                f"主动脉分系统{stage}",
                failure_logger.format_failure_popup(study_uid, folder_name, stage, reason),
            )
        except Exception:
            logger.exception("[AortaSubsystem] 弹出分系统失败提示失败")
