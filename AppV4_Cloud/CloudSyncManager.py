# AppV4_Cloud/CloudSyncManager.py
"""
云端同步管理器 - 病例级持久队列与定时重试

设计原则：
- 本地 SQLite 始终是分院完整数据源。
- pending_sync 只保存 StudyUID，不复制 PatientName / PatientID 或整份 metadata。
- 病例上传失败后永久保留待同步状态，直到真正成功；不再“3天删除/重试5次删除”。
- 每轮只处理有限批次，避免断网恢复时大量请求阻塞应用。
"""

import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from CloudSync import build_case_payload_from_record, push_case

logger = logging.getLogger('CloudSyncManager')


class CloudSyncManager:
    """管理病例级云端同步队列和后台重试。"""

    def __init__(self,
                 db_path: str,
                 cloud_config: Dict[str, Any],
                 sync_interval: int = 60,
                 batch_size: int = 20,
                 warning_threshold: int = 5000):
        """
        Args:
            db_path: 本地 SQLite 数据库路径（复用 DatabaseManager）
            cloud_config: Cloudflare API 配置
            sync_interval: 后台扫描间隔（秒）
            batch_size: 每轮最多处理多少条待同步病例（“队列上限”采用批次上限，不丢病例）
            warning_threshold: 待同步积压达到此数量时打印高优先级告警，但不删除病例
        """
        self.db_path = db_path
        self.cloud_config = dict(cloud_config or {})
        self.sync_interval = max(5, int(sync_interval or 60))
        self.batch_size = max(1, int(batch_size or 20))
        self.warning_threshold = max(100, int(warning_threshold or 5000))

        self._stop_event = threading.Event()
        self._wakeup_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # SQLite 队列
    # ------------------------------------------------------------------
    @staticmethod
    def _new_queue_sql(table_name: str = 'pending_sync') -> str:
        return f'''
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_uid TEXT NOT NULL UNIQUE,
                retry_count INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_try_at TIMESTAMP,
                next_try_at TIMESTAMP,
                last_error TEXT
            )
        '''

    def init_tables(self):
        """
        初始化新版 pending_sync。

        老版本 pending_sync 保存整份 payload（其中可能包含患者姓名/ID）。
        如果检测到旧表，会提取其中的 StudyUID 迁移到新版队列，然后删除旧 payload 表。
        """
        with sqlite3.connect(self.db_path) as conn:
            existing = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_sync'"
            ).fetchone()

            if not existing:
                conn.execute(self._new_queue_sql())
                conn.commit()
                logger.info('[CloudSyncManager] 新版同步队列已创建')
                return

            columns = {
                row[1]
                for row in conn.execute('PRAGMA table_info(pending_sync)').fetchall()
            }

            # 新版表已经存在
            if 'study_uid' in columns:
                # 兼容早期新版表可能缺少的字段
                for name, sql_type in (
                    ('next_try_at', 'TIMESTAMP'),
                    ('last_error', 'TEXT'),
                ):
                    if name not in columns:
                        conn.execute(f'ALTER TABLE pending_sync ADD COLUMN {name} {sql_type}')
                conn.commit()
                return

            # 旧版表：payload JSON -> StudyUID。绝不将旧 payload 再发往云端。
            logger.warning('[CloudSyncManager] 检测到旧版 pending_sync，开始迁移为仅 StudyUID 队列')
            conn.execute('DROP TABLE IF EXISTS pending_sync_v2')
            conn.execute(self._new_queue_sql('pending_sync_v2'))

            migrated = 0
            if 'payload' in columns:
                for (payload_json,) in conn.execute('SELECT payload FROM pending_sync').fetchall():
                    try:
                        payload = json.loads(payload_json)
                        metadata = payload.get('metadata') if isinstance(payload, dict) else None
                        study_uid = ''
                        if isinstance(metadata, dict):
                            study_uid = str(metadata.get('StudyInstanceUID') or '').strip()
                        if not study_uid and isinstance(payload, dict):
                            study_uid = str(payload.get('study_uid') or '').strip()

                        if study_uid:
                            conn.execute(
                                'INSERT OR IGNORE INTO pending_sync_v2 (study_uid) VALUES (?)',
                                (study_uid,)
                            )
                            migrated += 1
                    except Exception:
                        continue

            conn.execute('DROP TABLE pending_sync')
            conn.execute('ALTER TABLE pending_sync_v2 RENAME TO pending_sync')
            conn.commit()
            logger.warning('[CloudSyncManager] 旧队列迁移完成，共恢复 %s 个 StudyUID；旧 payload 已删除', migrated)

    def enqueue(self, study_uid: str) -> bool:
        """
        将病例加入持久队列。

        同一 StudyUID 重复入队只保留一条，并重置重试时间，使重新评估后的病例尽快上传。
        """
        study_uid = str(study_uid or '').strip()
        if not study_uid:
            logger.warning('[CloudSyncManager] StudyUID 为空，无法加入同步队列')
            return False

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    INSERT INTO pending_sync (study_uid, retry_count, next_try_at, last_error)
                    VALUES (?, 0, NULL, NULL)
                    ON CONFLICT(study_uid) DO UPDATE SET
                        retry_count = 0,
                        next_try_at = NULL,
                        last_error = NULL
                ''', (study_uid,))
                conn.commit()

                pending_count = conn.execute('SELECT COUNT(*) FROM pending_sync').fetchone()[0]

            if pending_count >= self.warning_threshold:
                logger.error(
                    '[CloudSyncManager] 待同步病例已积压 %s 条（告警阈值 %s），请检查网络/API；病例不会被删除',
                    pending_count, self.warning_threshold
                )
            else:
                logger.info('[CloudSyncManager] 病例已加入同步队列: %s...', study_uid[:40])

            # 唤醒后台线程，无需等待完整 sync_interval
            self._wakeup_event.set()
            return True

        except Exception as exc:
            logger.exception('[CloudSyncManager] 入队失败: %s', exc)
            return False

    def _load_case_record(self, study_uid: str) -> Optional[Dict[str, Any]]:
        """从本地 qc_cases 读取云端同步所需字段。"""

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            row = conn.execute('''
                               SELECT study_uid,
                                      series_uid,
                                      patient_name,
                                      patient_id,
                                      body_part,
                                      check_timestamp,
                                      check_date,
                                      device_id,
                                      branch_name,
                                      qc_passed,
                                      results_json,
                                      process_time_ms
                               FROM qc_cases
                               WHERE study_uid = ? LIMIT 1
                               ''', (study_uid,)).fetchone()

            return dict(row) if row else None

    def _next_retry_delay(self, retry_count: int) -> int:
        """指数退避：1m、2m、4m、8m……，最多1小时。"""
        exponent = min(max(retry_count, 0), 6)
        return min(60 * (2 ** exponent), 3600)

    def _mark_failure(self, conn: sqlite3.Connection, row_id: int, retry_count: int, error_text: str):
        delay_seconds = self._next_retry_delay(retry_count)
        next_try = datetime.now() + timedelta(seconds=delay_seconds)
        conn.execute('''
            UPDATE pending_sync
            SET retry_count = ?,
                last_try_at = ?,
                next_try_at = ?,
                last_error = ?
            WHERE id = ?
        ''', (
            retry_count + 1,
            datetime.now().isoformat(timespec='seconds'),
            next_try.isoformat(timespec='seconds'),
            error_text[:1000],
            row_id,
        ))

    def sync_now(self) -> int:
        """
        立即处理一批到期的待同步病例。

        Returns:
            本轮成功同步的病例数。
        """
        success_count = 0

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute('''
                SELECT id, study_uid, retry_count
                FROM pending_sync
                WHERE next_try_at IS NULL
                   OR next_try_at <= ?
                ORDER BY created_at, id
                LIMIT ?
            ''', (datetime.now().isoformat(timespec='seconds'), self.batch_size)).fetchall()

            for row_id, study_uid, retry_count in rows:
                try:
                    record = self._load_case_record(study_uid)
                    if not record:
                        # 本地病例已经被用户删除，队列项没有继续存在的意义。
                        conn.execute('DELETE FROM pending_sync WHERE id = ?', (row_id,))
                        conn.commit()
                        logger.warning('[CloudSyncManager] 本地病例不存在，移除待同步项: %s...', study_uid[:40])
                        continue

                    payload = build_case_payload_from_record(record, self.cloud_config)
                    success = push_case(payload, self.cloud_config)

                    if success:
                        conn.execute('DELETE FROM pending_sync WHERE id = ?', (row_id,))
                        conn.commit()
                        success_count += 1
                    else:
                        self._mark_failure(conn, row_id, retry_count, 'HTTP/API push failed')
                        conn.commit()

                except Exception as exc:
                    self._mark_failure(conn, row_id, retry_count, str(exc))
                    conn.commit()
                    logger.exception('[CloudSyncManager] 同步病例异常 StudyUID=%s...: %s', study_uid[:40], exc)

        return success_count

    # ------------------------------------------------------------------
    # 后台线程生命周期
    # ------------------------------------------------------------------
    def _sync_worker(self):
        logger.info('[CloudSyncManager] 后台同步线程进入运行状态')
        while not self._stop_event.is_set():
            try:
                self.sync_now()
            except Exception as exc:
                logger.exception('[CloudSyncManager] 同步线程异常: %s', exc)

            # enqueue() 可通过 wakeup_event 提前唤醒；stop() 也会设置该事件。
            self._wakeup_event.wait(self.sync_interval)
            self._wakeup_event.clear()

    def start(self):
        """启动后台同步线程。"""
        self.init_tables()
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._wakeup_event.clear()
        self._thread = threading.Thread(
            target=self._sync_worker,
            name='CloudSyncWorker',
            daemon=True,
        )
        self._thread.start()
        logger.info('[CloudSyncManager] 同步线程已启动，间隔=%ss，批次=%s',
                    self.sync_interval, self.batch_size)

    def stop(self):
        """停止后台同步线程。"""
        self._stop_event.set()
        self._wakeup_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        logger.info('[CloudSyncManager] 同步线程已停止')

    def get_pending_count(self) -> int:
        """获取全部待同步病例数；失败次数不再导致病例从统计中消失。"""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute('SELECT COUNT(*) FROM pending_sync').fetchone()
            return row[0] if row else 0
