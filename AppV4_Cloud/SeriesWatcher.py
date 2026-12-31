# AppV4_Cloud/SeriesWatcher.py
"""
病例目录监控。

data_source.mode 二选一：
1. local_watch：监控已经由CT/PACS写入本地目录的数据。
2. scp：监控本软件SCP接收后写入的目录。

两种模式不会同时工作。

职责：
1. 发现新的Study。
2. 等待Study传输稳定。
3. 确认最长Series不再增长。
4. 调用DcmProcessor选择有效HEAD/CHEST Series。
5. 将最终Series信息放入pending_results，由AppManager主线程处理。
"""

import logging
import os
import pathlib
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Optional, Set, Tuple

import pydicom
from PyQt5.QtCore import QObject
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from DcmProcessor import _collect_dicom_paths, _is_dicom_raw, pick_valid_series_for_watcher

logger = logging.getLogger('SeriesWatcher')

DEFAULT_STABLE_SECONDS = 5
VALID_MODES = {'local_watch', 'scp'}


def safe_run(func, *args, **kwargs):
    try:
        return True, func(*args, **kwargs)
    except Exception as e:
        logger.error("[SeriesWatcher-safe_run] %s 失败：%s\n%s", func.__name__, e, traceback.format_exc())
        return False, None


def safe_read_dicom(path, retries=5, delay=0.2):
    for i in range(retries):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            if 'SeriesInstanceUID' not in ds:
                return None
            return ds
        except Exception as e:
            logger.debug("[SeriesWatcher-safe_read_dicom] 读取失败 %s，第%d次：%s", path, i + 1, e)
            time.sleep(delay)
    return None


def is_hash_dir(name: str) -> bool:
    return name.isdigit() and 5 <= len(name) <= 8


class SeriesWatcher(QObject):
    """监控病例目录并发现有效Series。"""

    DEFAULT_STABLE_SECONDS = DEFAULT_STABLE_SECONDS

    def __init__(self, template: dict, parent=None):
        super().__init__(parent)

        self.template = template
        self.scan_dir = pathlib.Path(template.get("scan_dir", "/")).resolve()

        data_source = template.get("data_source", {})
        self.data_source_mode = str(data_source.get("mode", "local_watch")).strip().lower()

        if self.data_source_mode not in VALID_MODES:
            raise ValueError(f"data_source.mode 必须是 local_watch 或 scp，当前值：{self.data_source_mode}")

        study_detection = template.get("study_detection", {})
        self.file_extensions = {
            str(ext).lower()
            for ext in study_detection.get("file_extensions", [".dcm", ".ima", ".img"])
        }

        self.dicom_location = study_detection.get("dicom_location", "direct")
        self.pattern = str(study_detection.get("pattern", "{study_uid}/{series_uid}"))

        pattern_parts = self.pattern.replace("\\", "/").strip("/").split("/")

        # 不同分院的目录结构可以不同：
        # 1. 目录中直接使用 DICOM StudyInstanceUID：
        #    .../{study_uid}/{series_uid}
        # 2. 目录中使用医院自己的检查号/流水号：
        #    .../{date_dir}/{study_id}
        #
        # study_id 只是目录层面的病例标识；真正的 StudyInstanceUID
        # 仍然在发现文件时从 DICOM 元数据中读取。
        if "{study_uid}" in pattern_parts:
            self.study_boundary_idx = pattern_parts.index("{study_uid}")
        elif "{study_id}" in pattern_parts:
            self.study_boundary_idx = pattern_parts.index("{study_id}")
        else:
            raise ValueError(
                "study_detection.pattern 中必须包含 "
                "{study_uid} 或 {study_id}："
                f"{self.pattern}"
            )

        stability = template.get("stability_check", {})
        self.stable_seconds = int(
            stability.get("interval_seconds", DEFAULT_STABLE_SECONDS)
        )
        self.stable_count_required = int(
            stability.get("stable_count_required", 3)
        )
        self.max_wait_seconds = int(
            stability.get("max_wait_seconds", 60)
        )

        self.observer: Optional[Observer] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.todo_queue: "queue.Queue[Optional[Tuple[Path, str]]]" = queue.Queue()
        self.pending_results: "queue.Queue[dict]" = queue.Queue()

        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.running = False

        self.submitted: Set[str] = set()
        self.processing: Set[str] = set()

        logger.info(
            "[SeriesWatcher] 初始化完成: mode=%s, pattern='%s', study_boundary_idx=%d, dicom_location='%s'",
            self.data_source_mode,
            self.pattern,
            self.study_boundary_idx,
            self.dicom_location
        )

    def start(self):
        """开始监控。"""
        with self.lock:
            if self.running:
                logger.warning("[SeriesWatcher] 已在运行")
                return

            if not self.scan_dir.exists():
                logger.error("[SeriesWatcher] 扫描目录不存在，无法启动：%s", self.scan_dir)
                return

            self.stop_flag.clear()
            self.running = True

            self.worker_thread = threading.Thread(
                target=self.worker,
                name="SeriesWatcherWorker",
                daemon=True
            )
            self.worker_thread.start()

            self.observer = Observer()
            handler = NewStudyHandler(
                todo_q=self.todo_queue,
                scan_dir=self.scan_dir,
                watcher=self,
                observer=self.observer
            )

            self.observer.schedule(
                handler,
                str(self.scan_dir),
                recursive=True
            )
            self.observer.start()

            logger.info(
                "[SeriesWatcher-start] 开始监控 %s，模式=%s",
                self.scan_dir,
                self.data_source_mode
            )

    def stop(self):
        """停止监控。"""
        with self.lock:
            if not self.running:
                return

            self.running = False
            self.stop_flag.set()

        if self.observer:
            self.observer.stop()
            self.observer.join(timeout=5)
            self.observer = None

        self.todo_queue.put(None)

        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5)

        logger.info("[SeriesWatcher] 已停止")

    def update_scan_dir(self, new_template):
        """动态切换模板配置（兼容传入模板字典或新的扫描目录字符串）。"""
        if not isinstance(new_template, dict):
            old_template = getattr(self, 'template', {}) or {}
            new_template = {**(old_template if isinstance(old_template, dict) else {}),
                            'scan_dir': str(new_template)}
        self.stop()
        self.__init__(new_template)
        self.start()

    def update_stable_seconds(self, sec: int):
        """动态修改稳定等待时间。"""
        with self.lock:
            self.stable_seconds = max(1, int(sec))

    def worker(self):
        while not self.stop_flag.is_set():
            try:
                item = self.todo_queue.get(timeout=1)

                if item is None:
                    self.todo_queue.task_done()
                    continue

                study_dir, study_uid = item
                key = str(study_dir.resolve())

                try:
                    self.processing.add(key)
                    self.process(study_dir, study_uid)
                finally:
                    self.processing.discard(key)
                    self.todo_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(
                    "[SeriesWatcher-worker] 处理队列任务异常：%s\n%s",
                    e,
                    traceback.format_exc()
                )

    def process(self, study_dir: Path, study_uid: str):
        """等待Study稳定，然后选择有效Series。"""
        start_time = time.time()
        stable_count = 0
        last_count = -1
        last_longest = -1

        logger.info(
            "[SeriesWatcher-process] 开始等待Study稳定：StudyUID=%s",
            study_uid[:40] if study_uid else study_dir.name
        )

        while not self.stop_flag.is_set():
            if time.time() - start_time > self.max_wait_seconds:
                logger.warning(
                    "[SeriesWatcher-process] Study <%s> 等待稳定超时，放弃本次处理",
                    study_dir.name
                )
                self.submitted.discard(str(study_dir.resolve()))
                return

            time.sleep(0.2)

            count_now = self._count_dicom_files_fast(study_dir)

            if count_now == 0:
                stable_count = 0
                last_count = count_now
                continue

            if count_now != last_count:
                stable_count = 0
                last_count = count_now
                continue

            stable_count += 1

            if stable_count < self.stable_count_required:
                continue

            longest_count = self._get_longest_series_slice_count(study_dir)

            if longest_count <= 0:
                stable_count = 0
                continue

            if longest_count != last_longest:
                last_longest = longest_count
                stable_count = 0
                continue

            logger.info(
                "[SeriesWatcher-process] Study <%s> 已稳定：Study文件=%d，最长Series=%d张",
                study_dir.name,
                count_now,
                longest_count
            )

            info = pick_valid_series_for_watcher(
                study_dir=study_dir,
                study_uid=study_uid,
                attempt=1
            )

            if not info:
                logger.info(
                    "[SeriesWatcher-process] Study <%s> 没有有效HEAD/CHEST Series，跳过",
                    study_dir.name
                )
                self.submitted.discard(str(study_dir.resolve()))
                return

            self.pending_results.put(info)

            logger.info(
                "[SeriesWatcher-process] 有效Series入队：SeriesUID=%s，切片数=%d，StudyUID=%s",
                info.get("SeriesInstanceUID", "N/A")[:40],
                info.get("SliceCount", 0),
                info.get("StudyInstanceUID", "N/A")[:40]
            )

            return

    def _get_longest_series_slice_count(self, study_dir: Path) -> int:
        """获取Study中最长Series的切片数量。"""
        try:
            all_files = _collect_dicom_paths(study_dir)

            if not all_files:
                return 0

            buckets = {}

            for key, paths in self._group_series(all_files).items():
                buckets[key] = paths

            if not buckets:
                return 0

            return max(len(paths) for paths in buckets.values())

        except Exception as e:
            logger.debug(
                "[SeriesWatcher-_get_longest_series_slice_count] 获取失败：%s",
                e
            )
            return 0

    @staticmethod
    def _group_series(dicom_paths):
        buckets = {}

        for path in dicom_paths:
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
                study_uid = str(ds.get("StudyInstanceUID", ""))
                series_uid = str(ds.get("SeriesInstanceUID", ""))

                key = (study_uid, series_uid)
                buckets.setdefault(key, []).append(path)

            except Exception:
                continue

        return buckets

    def _count_dicom_files_fast(self, study_dir: Path) -> int:
        """快速统计Study目录中的DICOM文件。"""
        count = 0

        if not study_dir.exists():
            return 0

        for root, dirs, files in os.walk(study_dir):
            for filename in files:
                if Path(filename).suffix.lower() in self.file_extensions:
                    count += 1

        return count

    def resolve_study_dir(self, file_path: Path) -> Optional[Path]:
        """根据配置的pattern，从文件路径解析Study目录。"""
        try:
            rel_path = file_path.resolve().relative_to(self.scan_dir)
            parts = list(rel_path.parts)

            if len(parts) < self.study_boundary_idx + 2:
                return None

            study_parts = parts[:self.study_boundary_idx + 1]
            return self.scan_dir.joinpath(*study_parts).resolve()

        except Exception as e:
            logger.debug(
                "[SeriesWatcher-resolve_study_dir] 无法解析Study目录：%s",
                e
            )
            return None


class NewStudyHandler(FileSystemEventHandler):
    """文件系统事件处理器。"""

    def __init__(self, todo_q, scan_dir: Path, watcher: SeriesWatcher, observer):
        super().__init__()
        self.todo_q = todo_q
        self.scan_dir = scan_dir
        self.watcher = watcher
        self.observer = observer
        self.sent: Set[str] = set()

    def on_created(self, event):
        if event.is_directory:
            return

        self.check(event)

    def on_modified(self, event):
        return

    def on_moved(self, event):
        if not event.is_directory:
            self.check(event)

    def check(self, event):
        if event.is_directory:
            return

        path = Path(getattr(event, "dest_path", None) or event.src_path)

        if path.suffix.lower() not in self.watcher.file_extensions:
            return

        if self.watcher.data_source_mode == "scp":
            self._handle_scp(path)
            return

        self._handle_local_watch(path)

    def _handle_scp(self, path: Path):
        """SCP模式：SCP服务写入scan_dir下的Study目录。"""
        hash_dir = path.parent

        if hash_dir.parent.resolve() != self.scan_dir.resolve():
            return

        key = hash_dir.name

        if not is_hash_dir(key):
            return

        study_key = str(hash_dir.resolve())

        if study_key in self.sent:
            return

        ds = safe_read_dicom(path)

        if not ds:
            return

        study_uid = str(ds.get("StudyInstanceUID", key))

        self.sent.add(study_key)
        self.todo_q.put((hash_dir, study_uid))

        logger.info(
            "[SeriesWatcher] SCP模式发现新Study：StudyUID=%s",
            study_uid[:40]
        )

    def _handle_local_watch(self, path: Path):
        """local_watch模式：根据pattern解析Study目录。"""
        study_dir = self.watcher.resolve_study_dir(path)

        if study_dir is None:
            logger.debug(
                "[SeriesWatcher] 无法从路径解析Study：%s",
                path
            )
            return

        study_key = str(study_dir.resolve())

        if study_key in self.sent:
            return

        ds = safe_read_dicom(path)
        study_uid = str(ds.get("StudyInstanceUID", study_dir.name)) if ds else study_dir.name

        self.sent.add(study_key)
        self.todo_q.put((study_dir, study_uid))

        logger.info(
            "[SeriesWatcher] local_watch模式发现新Study：StudyUID=%s",
            study_uid[:40]
        )