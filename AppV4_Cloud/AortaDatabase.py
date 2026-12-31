# AppV4_Cloud/AortaDatabase.py
# -*- coding: utf-8 -*-
"""
主动脉分系统数据库管理模块（第三部分）。

职责：
1. 主动脉分割 mask 的稀疏压缩编码/解码。
2. 在现有 qc_database.db 中创建并维护独立表 aorta_results。
3. 以 StudyInstanceUID 唯一关联，保存/查询分割+分类完整结果。
"""
import datetime
import io
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AortaDatabaseError(Exception):
    """主动脉结果数据库异常"""


@dataclass
class AortaStoredResult:
    """从数据库读取的主动脉完整结果"""
    study_uid: str
    series_uid: str
    patient_name: str
    patient_id: str
    folder_name: str
    dicom_dir: str
    file_list: List[str]
    metadata: Dict[str, Any]
    spacing: np.ndarray
    mask: np.ndarray
    classification: Dict[str, Any]
    seg_elapsed_seconds: float = 0.0
    cls_elapsed_seconds: float = 0.0
    device_id: str = 'UNKNOWN'
    branch_name: str = 'UNKNOWN'
    created_at: str = ''
    updated_at: str = ''


def encode_sparse_mask(mask: np.ndarray, spacing=None):
    """
    将 (Z,Y,X) uint8 mask 编码为稀疏压缩 BLOB。

    - 只保存非零体素坐标 (z,y,x) 与对应标签值（保留 1=真腔、2=假腔）；
    - 使用 np.savez_compressed 压缩；
    - 返回 (blob, meta_dict)。
    """
    if mask is None:
        raise ValueError("mask 为空，无法编码")
    mask = np.asarray(mask)
    if mask.ndim != 3:
        raise ValueError(f"mask 必须为 3D，当前 shape={mask.shape}")
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    coords = np.argwhere(mask > 0).astype(np.int32)
    if coords.size:
        labels = mask[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.uint8)
    else:
        labels = np.empty((0,), dtype=np.uint8)

    buf = io.BytesIO()
    np.savez_compressed(buf, coords=coords, labels=labels)
    blob = buf.getvalue()

    spacing_list = None
    if spacing is not None:
        spacing_list = [float(x) for x in np.asarray(spacing).ravel().tolist()]

    meta = {
        'format': 'sparse_npz_v1',
        'shape': list(int(x) for x in mask.shape),
        'spacing': spacing_list,
        'dtype': 'uint8',
        'labels': sorted(int(x) for x in np.unique(labels)) if labels.size else [],
        'nonzero_count': int(coords.shape[0]),
        'compressed_size': len(blob),
    }
    return blob, meta


def decode_sparse_mask(blob: bytes, meta) -> np.ndarray:
    """将稀疏压缩 BLOB 解码重建为完整 uint8 mask"""
    if not blob:
        raise ValueError("mask blob 为空")
    if isinstance(meta, str):
        meta = json.loads(meta)
    if not isinstance(meta, dict):
        raise ValueError("mask 元信息格式错误")
    shape = meta.get('shape')
    if not shape or len(shape) != 3:
        raise ValueError(f"mask 元信息 shape 无效: {shape}")

    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        coords = data['coords'] if 'coords' in data else np.empty((0, 3), dtype=np.int32)
        labels = data['labels'] if 'labels' in data else np.empty((0,), dtype=np.uint8)

    mask = np.zeros(tuple(int(x) for x in shape), dtype=np.uint8)
    if coords.size:
        coords = np.asarray(coords, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.uint8)
        mask[coords[:, 0], coords[:, 1], coords[:, 2]] = labels
    return mask


def _get_field(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class AortaDatabaseManager:
    """主动脉结果数据库管理器（独立表 aorta_results，共享 qc_database.db）"""

    TABLE_NAME = 'aorta_results'

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            self.db_path = Path.home() / 'AppData' / 'Roaming' / 'CTQualityControlApp' / 'qc_database.db'
        else:
            self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_tables()

    def _connect(self):
        return sqlite3.connect(str(self.db_path), timeout=10)

    def _init_tables(self):
        with self._lock:
            with self._connect() as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS aorta_results
                    (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        study_uid TEXT NOT NULL UNIQUE,
                        series_uid TEXT,
                        patient_name TEXT,
                        patient_id TEXT,
                        folder_name TEXT,
                        dicom_dir TEXT,
                        file_list_json TEXT,
                        metadata_json TEXT,
                        mask_blob BLOB NOT NULL,
                        mask_meta_json TEXT NOT NULL,
                        seg_elapsed_seconds REAL,
                        prob_class_0 REAL,
                        prob_class_1 REAL,
                        prob_class_2 REAL,
                        predicted_class INTEGER,
                        class_name TEXT,
                        cls_elapsed_seconds REAL,
                        device_id TEXT DEFAULT 'UNKNOWN',
                        branch_name TEXT DEFAULT 'UNKNOWN',
                        created_at TEXT,
                        updated_at TEXT
                    )
                ''')
                conn.execute(
                    'CREATE INDEX IF NOT EXISTS idx_aorta_study_uid ON aorta_results(study_uid)'
                )
                conn.commit()
        logger.info("[AortaDatabase] 表结构初始化完成: %s", self.db_path)

    def save_result(self, result, device_id: str = 'UNKNOWN', branch_name: str = 'UNKNOWN') -> bool:
        """
        保存完整主动脉分析结果（分割 mask + 分类）。

        仅当 mask 与 classification 都存在时允许保存；失败抛 AortaDatabaseError。
        """
        mask = getattr(result, 'mask', None)
        classification = getattr(result, 'classification', None)
        if mask is None:
            raise AortaDatabaseError("分割 mask 为空，拒绝入库")
        if classification is None:
            raise AortaDatabaseError("分类结果为空，拒绝入库")

        metadata = getattr(result, 'metadata', None) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        study_uid = str(
            getattr(result, 'study_uid', '')
            or metadata.get('StudyInstanceUID', '')
            or ''
        ).strip()
        if not study_uid:
            raise AortaDatabaseError("StudyInstanceUID 为空，无法保存主动脉结果")

        series_uid = str(
            getattr(result, 'series_uid', '')
            or metadata.get('SeriesInstanceUID', '')
            or ''
        )
        patient_name = str(metadata.get('PatientName', '') or '')
        patient_id = str(metadata.get('PatientID', '') or '')
        folder_name = str(getattr(result, 'folder_name', '') or '')
        dicom_dir = str(getattr(result, 'study_dir', '') or '')
        file_list = list(getattr(result, 'file_list', None) or [])

        spacing = getattr(result, 'spacing', None)
        mask_blob, mask_meta = encode_sparse_mask(mask, spacing=spacing)
        mask_meta_json = json.dumps(mask_meta, ensure_ascii=False)

        prob0 = float(_get_field(classification, 'prob_class_0', 0.0))
        prob1 = float(_get_field(classification, 'prob_class_1', 0.0))
        prob2 = float(_get_field(classification, 'prob_class_2', 0.0))
        predicted_class = int(_get_field(classification, 'predicted_class', -1))
        class_name = str(_get_field(classification, 'class_name', '') or '')
        seg_elapsed = float(getattr(result, 'elapsed_seconds', 0.0) or 0.0)
        cls_elapsed = float(
            getattr(result, 'cls_elapsed_seconds', 0.0)
            or _get_field(classification, 'elapsed_seconds', 0.0)
            or 0.0
        )

        try:
            metadata_json = json.dumps(metadata, ensure_ascii=False, default=str)
            file_list_json = json.dumps([str(p) for p in file_list], ensure_ascii=False)
        except Exception:
            metadata_json = json.dumps({}, ensure_ascii=False)
            file_list_json = json.dumps([str(p) for p in file_list], ensure_ascii=False)

        now = datetime.datetime.now().isoformat()

        sql = '''
            INSERT INTO aorta_results
            (study_uid, series_uid, patient_name, patient_id, folder_name, dicom_dir,
             file_list_json, metadata_json, mask_blob, mask_meta_json,
             seg_elapsed_seconds, prob_class_0, prob_class_1, prob_class_2,
             predicted_class, class_name, cls_elapsed_seconds,
             device_id, branch_name, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(study_uid) DO UPDATE SET
                series_uid = excluded.series_uid,
                patient_name = excluded.patient_name,
                patient_id = excluded.patient_id,
                folder_name = excluded.folder_name,
                dicom_dir = excluded.dicom_dir,
                file_list_json = excluded.file_list_json,
                metadata_json = excluded.metadata_json,
                mask_blob = excluded.mask_blob,
                mask_meta_json = excluded.mask_meta_json,
                seg_elapsed_seconds = excluded.seg_elapsed_seconds,
                prob_class_0 = excluded.prob_class_0,
                prob_class_1 = excluded.prob_class_1,
                prob_class_2 = excluded.prob_class_2,
                predicted_class = excluded.predicted_class,
                class_name = excluded.class_name,
                cls_elapsed_seconds = excluded.cls_elapsed_seconds,
                device_id = excluded.device_id,
                branch_name = excluded.branch_name,
                updated_at = excluded.updated_at
        '''
        params = (
            study_uid, series_uid, patient_name, patient_id, folder_name, dicom_dir,
            file_list_json, metadata_json, mask_blob, mask_meta_json,
            seg_elapsed, prob0, prob1, prob2,
            predicted_class, class_name, cls_elapsed,
            device_id, branch_name, now, now
        )

        existed = self.has_result(study_uid)
        max_attempts = 3  # 首次 + 2 次重试
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                with self._lock:
                    with self._connect() as conn:
                        conn.execute(sql, params)
                        conn.commit()
                last_error = None
                break
            except Exception as e:
                last_error = e
                logger.warning(
                    "[AortaDatabase] 保存主动脉结果失败（第 %d/%d 次）: %s",
                    attempt, max_attempts, e
                )
                if attempt < max_attempts:
                    time.sleep(0.2 * attempt)

        if last_error is not None:
            logger.error("[AortaDatabase] 保存主动脉结果失败（已重试）: %s", last_error)
            raise AortaDatabaseError(str(last_error)) from last_error

        logger.info(
            "[AortaDatabase] 主动脉结果已保存%s: study_uid=%s, folder=%s, mask_shape=%s, "
            "predicted_class=%s (%s)",
            "（覆盖已有结果）" if existed else "",
            study_uid[:40], folder_name, mask_meta.get('shape'), predicted_class, class_name
        )
        return True

    def has_result(self, study_uid: str) -> bool:
        """判断指定 StudyInstanceUID 是否已有完整结果"""
        if not study_uid:
            return False
        try:
            with self._connect() as conn:
                row = conn.execute(
                    'SELECT 1 FROM aorta_results WHERE study_uid = ? LIMIT 1',
                    (str(study_uid),)
                ).fetchone()
                return row is not None
        except Exception as e:
            logger.error("[AortaDatabase] 查询结果存在性失败: %s", e)
            return False

    def get_result(self, study_uid: str) -> Optional[AortaStoredResult]:
        """按 StudyInstanceUID 读取完整结果（解码 mask）"""
        if not study_uid:
            return None
        try:
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    'SELECT * FROM aorta_results WHERE study_uid = ?',
                    (str(study_uid),)
                ).fetchone()
        except Exception as e:
            logger.error("[AortaDatabase] 查询结果失败: %s", e)
            raise AortaDatabaseError(str(e)) from e

        if row is None:
            return None

        row_dict = dict(row)
        try:
            metadata = json.loads(row_dict.get('metadata_json') or '{}')
        except Exception:
            metadata = {}
        try:
            file_list = json.loads(row_dict.get('file_list_json') or '[]')
        except Exception:
            file_list = []
        try:
            mask_meta = json.loads(row_dict.get('mask_meta_json') or '{}')
        except Exception:
            mask_meta = {}

        mask = decode_sparse_mask(row_dict.get('mask_blob'), mask_meta)
        spacing_meta = mask_meta.get('spacing')
        if spacing_meta:
            spacing = np.array(spacing_meta, dtype=float)
        else:
            spacing = np.array([1.0, 1.0, 1.0], dtype=float)

        cls_elapsed = float(row_dict.get('cls_elapsed_seconds') or 0.0)
        classification = {
            'prob_class_0': float(row_dict.get('prob_class_0') or 0.0),
            'prob_class_1': float(row_dict.get('prob_class_1') or 0.0),
            'prob_class_2': float(row_dict.get('prob_class_2') or 0.0),
            'predicted_class': int(row_dict.get('predicted_class') if row_dict.get('predicted_class') is not None else -1),
            'class_name': row_dict.get('class_name') or '',
            'elapsed_seconds': cls_elapsed,
        }
        if classification['predicted_class'] < 0:
            probs = [
                classification['prob_class_0'],
                classification['prob_class_1'],
                classification['prob_class_2'],
            ]
            classification['predicted_class'] = int(np.argmax(probs))

        return AortaStoredResult(
            study_uid=row_dict.get('study_uid', ''),
            series_uid=row_dict.get('series_uid', '') or '',
            patient_name=row_dict.get('patient_name', '') or '',
            patient_id=row_dict.get('patient_id', '') or '',
            folder_name=row_dict.get('folder_name', '') or '',
            dicom_dir=row_dict.get('dicom_dir', '') or '',
            file_list=file_list,
            metadata=metadata,
            spacing=spacing,
            mask=mask,
            classification=classification,
            seg_elapsed_seconds=float(row_dict.get('seg_elapsed_seconds') or 0.0),
            cls_elapsed_seconds=cls_elapsed,
            device_id=row_dict.get('device_id', 'UNKNOWN') or 'UNKNOWN',
            branch_name=row_dict.get('branch_name', 'UNKNOWN') or 'UNKNOWN',
            created_at=row_dict.get('created_at', '') or '',
            updated_at=row_dict.get('updated_at', '') or '',
        )

    def delete_result(self, study_uid: str) -> bool:
        """删除指定病例的主动脉结果（维护/调试用）"""
        try:
            with self._lock:
                with self._connect() as conn:
                    conn.execute('DELETE FROM aorta_results WHERE study_uid = ?', (str(study_uid),))
                    conn.commit()
            return True
        except Exception as e:
            logger.error("[AortaDatabase] 删除结果失败: %s", e)
            return False
