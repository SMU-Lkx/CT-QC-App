# AppV4_Cloud/AortaSubsystem.py
# -*- coding: utf-8 -*-
"""
主动脉夹层诊断分系统后台协调器。

职责：
1. 接收主流程 CHEST 质控完成事件或手动后台分析任务，异步执行
   “读取 DICOM → 主动脉分割 → 主动脉分类”。
2. 串行处理后台任务（CPU 推理耗时较长，避免并发导致资源耗尽）。
3. 分割+分类都成功后，交给 AortaResultHandler 执行入库与结果滑窗通知；
   失败时交给 AortaResultHandler 记录失败日志/显示失败滑窗。
4. 支持手动任务回调：手动页面可在同一套后台流程完成后更新界面。
"""
import logging
import queue
import threading
import time
import traceback
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal

from AortaDataLoader import load_aorta_case
from AortaClassification import run_aorta_classification
from AortaResultHandler import AortaResultHandler
from AortaSegmentation import (AortaSegResult, run_aorta_segmentation,
                               validate_aorta_mask)

logger = logging.getLogger(__name__)


class _AortaWorkerEmitter(QObject):
    """跨线程信号发射器（工作线程 emit，主线程接收）"""
    progress = pyqtSignal(str, int, int, str)
    status = pyqtSignal(str)
    succeeded = pyqtSignal(str, object)
    failed = pyqtSignal(str, str, str, str, object)


class AortaSubsystem(QObject):
    """主动脉分系统后台协调器（由 AppManager 持有）"""

    segmentation_ready = pyqtSignal(str, object)  # (study_uid, AortaSegResult)
    status_changed = pyqtSignal(str)
    progress_updated = pyqtSignal(str, int, int, str)

    def __init__(self, app_manager=None):
        super().__init__(app_manager)
        self.app_manager = app_manager

        self._emitter = _AortaWorkerEmitter()
        self._emitter.progress.connect(self._on_progress)
        self._emitter.status.connect(self._on_worker_status)
        self._emitter.succeeded.connect(self._on_succeeded)
        self._emitter.failed.connect(self._on_failed)

        self._task_queue = queue.Queue()
        self._active_uids = set()      # 正在排队/执行中的 study_uid（主线程访问）
        self._active_tasks = {}        # study_uid -> task（主线程访问）
        self._manual_busy_event = threading.Event()
        self._stop_event = threading.Event()
        self._ready_callback = None

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="AortaBackgroundWorker",
            daemon=True,
        )
        self._worker.start()
        logger.info("[AortaSubsystem] 主动脉后台分析协调器已启动")

    # ==================== 对外接口 ====================

    def set_segmentation_ready_callback(self, callback):
        """设置分析完成回调（兼容旧接口，现在在入库成功后触发）"""
        self._ready_callback = callback

    def set_manual_busy(self, busy: bool):
        """设置手动分割/分类忙碌状态（后台 worker 会等待手动任务完成）"""
        if busy:
            self._manual_busy_event.set()
        else:
            self._manual_busy_event.clear()

    def is_manual_busy(self) -> bool:
        return self._manual_busy_event.is_set()

    def is_study_active(self, study_uid) -> bool:
        return str(study_uid or '') in self._active_uids

    def is_any_busy(self) -> bool:
        """是否存在后台排队/执行中的任务或手动分割/分类任务"""
        return bool(self._active_uids) or self.is_manual_busy()

    def _get_result_handler(self):
        handler = getattr(self.app_manager, 'aorta_result_handler', None)
        if handler is None:
            handler = AortaResultHandler(self.app_manager)
        return handler

    def submit_task(self, study_uid: str, study_dir, file_list=None, metadata=None,
                    folder_name=None, source='main', on_success=None, on_error=None,
                    check_db=True) -> bool:
        """
        提交后台分析任务（读取→分割→分类）。
        :param source: 'main'（主流程自动）或 'manual'（手动触发）
        :param on_success: 可选回调 callable(result)，在主线程执行
        :param on_error: 可选回调 callable(stage, reason)，在主线程执行
        """
        uid = str(study_uid or (metadata or {}).get('StudyInstanceUID', '') or '').strip()
        if not uid:
            logger.warning("[AortaSubsystem] StudyInstanceUID 为空，跳过主动脉分析")
            return False
        if uid in self._active_uids:
            logger.info("[AortaSubsystem] 该病例已在后台分析队列中，跳过重复触发: %s",
                        uid[:40])
            return False

        if check_db:
            db = getattr(self.app_manager, 'aorta_db', None)
            if db is not None:
                try:
                    if db.has_result(uid):
                        logger.info("[AortaSubsystem] 该病例已有主动脉结果，跳过分析: %s",
                                    uid[:40])
                        return False
                except Exception as e:
                    logger.warning("[AortaSubsystem] 查询数据库去重失败，继续分析: %s", e)

        folder = folder_name or (Path(study_dir).name if study_dir else '')
        task = {
            'study_uid': uid,
            'study_dir': str(study_dir) if study_dir else '',
            'file_list': list(file_list) if file_list else None,
            'metadata': metadata if isinstance(metadata, dict) else {},
            'folder_name': folder,
            'source': source,
            'on_success': on_success,
            'on_error': on_error,
        }
        self._active_uids.add(uid)
        self._active_tasks[uid] = task
        self._task_queue.put(task)
        queue_pos = len(self._active_tasks)
        logger.info("[AortaSubsystem] 病例已加入主动脉后台分析队列: study_uid=%s, folder=%s, source=%s",
                    uid[:40], folder, source)
        self.status_changed.emit(f"主动脉后台分析已排队（第 {queue_pos} 位）：{folder}")
        return True

    def on_chest_qc_finished(self, study_uid: str, study_dir, file_list=None, metadata=None):
        """主流程 CHEST 质控完成后的触发入口（只做入队，立即返回）"""
        return self.submit_task(
            study_uid=study_uid,
            study_dir=study_dir,
            file_list=file_list,
            metadata=metadata,
            source='main',
        )

    def submit_manual_task(self, study_uid: str, study_dir, file_list=None, metadata=None,
                           folder_name=None, on_success=None, on_error=None) -> bool:
        """手动流程“是否后台自动分割”选择“是”后的任务入口"""
        return self.submit_task(
            study_uid=study_uid,
            study_dir=study_dir,
            file_list=file_list,
            metadata=metadata,
            folder_name=folder_name,
            source='manual',
            on_success=on_success,
            on_error=on_error,
        )

    def stop(self):
        """停止后台协调器（退出程序时调用）"""
        self._stop_event.set()
        self._task_queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=0.5)
        logger.info("[AortaSubsystem] 主动脉后台分析协调器已停止")

    # ==================== 后台工作线程 ====================

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                task = self._task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                break

            # 手动分割/分类进行时，后台任务等待，避免手动与后台并发推理
            while self._manual_busy_event.is_set() and not self._stop_event.is_set():
                time.sleep(0.2)
            if self._stop_event.is_set():
                break

            # 最外层异常兜底，防止单个任务异常导致后台线程退出
            try:
                self._process_task(task)
            except Exception as e:
                study_uid = task.get('study_uid', '')
                folder_name = task.get('folder_name', '')
                metadata = task.get('metadata')
                logger.error("[AortaSubsystem] 后台任务外层异常 study_uid=%s: %s\n%s",
                             study_uid, e, traceback.format_exc())
                self._emitter.failed.emit(study_uid, folder_name, "分割失败",
                                          self._error_reason(e), metadata)

    @staticmethod
    def _error_reason(e):
        return str(e) if str(e) else traceback.format_exc()

    def _process_task(self, task):
        study_uid = task['study_uid']
        folder_name = task.get('folder_name', '')
        task_metadata = task.get('metadata') or {}
        self._emitter.status.emit(
            f"主动脉后台分析中：{folder_name}（{study_uid[:8]}...），队列剩余 {max(0, len(self._active_uids) - 1)} 个"
        )

        # 阶段1：读取并标准化病例数据（失败归为分割失败）
        self._emitter.status.emit(f"正在读取DICOM数据：{folder_name}")
        try:
            case = load_aorta_case(
                study_dir=task['study_dir'],
                file_list=task.get('file_list'),
                study_uid=study_uid if study_uid else None,
            )
            folder_name = case.folder_name or folder_name
            if case.metadata:
                task_metadata = case.metadata
        except Exception as e:
            logger.error("[AortaSubsystem] 后台读取病例失败 study_uid=%s: %s\n%s",
                         study_uid, e, traceback.format_exc())
            self._emitter.failed.emit(study_uid, folder_name, "分割失败",
                                      self._error_reason(e), task_metadata)
            return

        # 阶段2：主动脉分割
        self._emitter.status.emit(f"正在进行主动脉分割：{folder_name}")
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
            self._emitter.failed.emit(study_uid, folder_name, "分割失败",
                                      self._error_reason(e), task_metadata)
            return

        # 分割结果有效性校验（空 mask / 非法标签归为分割失败）
        mask_ok, mask_reason = validate_aorta_mask(mask)
        if not mask_ok:
            logger.error("[AortaSubsystem] 后台分割结果无效 study_uid=%s: %s",
                         study_uid, mask_reason)
            self._emitter.failed.emit(study_uid, folder_name, "分割失败",
                                      mask_reason, task_metadata)
            return

        # 阶段3：分割成功后进行分类诊断（失败归为分类失败，不产生完整结果）
        self._emitter.status.emit(f"分割完成，正在进行分类诊断：{folder_name}")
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
            self._emitter.failed.emit(study_uid, folder_name, "分类失败",
                                      self._error_reason(e), task_metadata)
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
            file_list=list(case.file_list or []),
        )
        self._emitter.succeeded.emit(study_uid, result)

    # ==================== 主线程槽函数 ====================

    def _on_progress(self, study_uid, cur, tot, msg):
        logger.debug("[AortaSubsystem] study=%s progress=%s/%s %s",
                     study_uid[:40], cur, tot, msg)
        self.progress_updated.emit(study_uid, cur, tot, msg)

    def _on_worker_status(self, msg):
        self.status_changed.emit(msg)

    def _on_succeeded(self, study_uid, result):
        task = self._active_tasks.pop(study_uid, {}) or {}
        self._active_uids.discard(study_uid)
        source = task.get('source', 'main')

        cls_result = getattr(result, 'classification', None)
        logger.info(
            "[AortaSubsystem] 后台主动脉分析完成: study_uid=%s, source=%s, mask_shape=%s, "
            "分割耗时=%.1fs, 分类耗时=%.1fs, 预测=%s",
            study_uid[:40], source, result.mask.shape, result.elapsed_seconds,
            result.cls_elapsed_seconds, getattr(cls_result, 'class_name', '')
        )

        self._emitter.status.emit(f"正在保存分析结果并入库：{result.folder_name}")
        handler = self._get_result_handler()
        save_ok = False
        try:
            save_ok = handler.handle_success(result, source=source)
        except Exception as e:
            logger.error("[AortaSubsystem] 结果处理异常: %s\n%s", e, traceback.format_exc())

        # 手动任务回调（更新手动分系统页面等），在主线程执行
        callback = task.get('on_success')
        if callable(callback):
            try:
                callback(result)
            except Exception as e:
                logger.error("[AortaSubsystem] 手动任务成功回调执行失败: %s\n%s",
                             e, traceback.format_exc())

        remaining = len(self._active_tasks)
        if save_ok:
            self.status_changed.emit(
                f"主动脉后台分析完成：{result.folder_name}（队列剩余 {remaining} 个）"
            )
            if self._ready_callback is not None:
                try:
                    self._ready_callback(result)
                except Exception as e:
                    logger.error("[AortaSubsystem] 分析完成回调执行失败: %s\n%s",
                                 e, traceback.format_exc())
            self.segmentation_ready.emit(study_uid, result)
        else:
            self.status_changed.emit(
                f"主动脉后台分析入库失败：{result.folder_name}（队列剩余 {remaining} 个）"
            )

    def _on_failed(self, study_uid, folder_name, stage, reason, metadata=None):
        task = self._active_tasks.pop(study_uid, {}) or {}
        self._active_uids.discard(study_uid)
        source = task.get('source', 'main')
        remaining = len(self._active_tasks)

        handler = self._get_result_handler()
        try:
            handler.handle_failure(study_uid, folder_name, stage, reason,
                                   source=source, metadata=metadata or task.get('metadata'))
        except Exception as e:
            logger.error("[AortaSubsystem] 失败处理异常: %s\n%s", e, traceback.format_exc())

        self.status_changed.emit(
            f"主动脉后台分析失败（{stage}）：{folder_name}（队列剩余 {remaining} 个）"
        )

        callback = task.get('on_error')
        if callable(callback):
            try:
                callback(stage, reason)
            except Exception as e:
                logger.error("[AortaSubsystem] 手动任务失败回调执行失败: %s\n%s",
                             e, traceback.format_exc())
