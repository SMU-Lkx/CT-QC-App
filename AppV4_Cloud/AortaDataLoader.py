# AppV4_Cloud/AortaDataLoader.py
# -*- coding: utf-8 -*-
"""
主动脉子系统数据加载模块（方案B：独立读取并标准化，不依赖主系统的数据方向）。

职责：
1. 列出扫描目录下的病例（Study）供手动选择。
2. 读取指定病例的 CHEST 序列，并转换为与 V3 主动脉算法一致的 (Z, Y, X) 方向与 spacing。
"""
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pydicom
import SimpleITK as sitk

from DcmProcessor import _collect_dicom_paths, determine_body_part, extract_metadata

logger = logging.getLogger(__name__)


class AortaDataError(Exception):
    """主动脉数据加载通用异常"""


class NoValidSeriesError(AortaDataError):
    """目录中未找到有效 DICOM 序列"""


class NonChestDataError(AortaDataError):
    """所选数据不是 CHEST 类型"""


@dataclass
class AortaCaseData:
    """主动脉病例的标准化数据对象"""
    data: np.ndarray                 # 原始 HU 值数组 (Z, Y, X)
    metadata: Dict[str, Any]         # DICOM 元数据
    spacing: np.ndarray              # (Z, Y, X) spacing
    file_list: List[str]             # 选中的 DICOM 文件列表（按 Z 升序）
    study_uid: str
    series_uid: str
    study_dir: str
    folder_name: str

    @property
    def shape(self):
        return self.data.shape


def _normalize_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """将 DICOM UID 等对象统一转为字符串，避免后续比较/序列化异常"""
    if not isinstance(meta, dict):
        return {}
    meta = dict(meta)
    for key in ('StudyInstanceUID', 'SeriesInstanceUID'):
        if key in meta and meta[key] is not None:
            meta[key] = str(meta[key])
    return meta


def _read_dicom_header(path: str):
    """安全读取 DICOM 文件头"""
    try:
        return pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except Exception as e:
        logger.debug("[AortaDataLoader] 读取DICOM头失败 %s: %s", path, e)
        return None


def _get_slice_z(ds, fallback: float = 0.0) -> float:
    """获取切片 Z 位置"""
    try:
        pos = ds.get('ImagePositionPatient')
        if pos is not None and len(pos) > 2:
            return float(pos[2])
    except Exception:
        pass
    try:
        return float(ds.get('InstanceNumber', fallback))
    except Exception:
        return fallback


def list_aorta_cases(scan_dir: str) -> List[Dict[str, Any]]:
    """
    列出扫描目录下的病例列表。

    通过递归扫描包含 DICOM 文件的目录，按 StudyInstanceUID 归并，
    返回用于界面展示的病例信息列表（按最近修改时间倒序）。
    """
    scan_path = Path(scan_dir) if scan_dir else None
    if scan_path is None or not scan_path.exists() or not scan_path.is_dir():
        logger.warning("[AortaDataLoader] 扫描目录不存在或无效: %s", scan_dir)
        return []

    dicom_exts = {'.dcm', '.ima', '.img'}
    grouped: Dict[str, Dict[str, Any]] = {}

    for root, _dirs, files in os.walk(scan_path):
        dicom_names = [f for f in files if Path(f).suffix.lower() in dicom_exts]
        if not dicom_names:
            continue

        root_path = Path(root)
        first_path = root_path / dicom_names[0]
        ds = _read_dicom_header(str(first_path))
        if ds is None:
            continue

        study_uid = str(ds.get('StudyInstanceUID', '') or '')
        key = study_uid or str(root_path.resolve())
        info = grouped.setdefault(key, {
            'dirs': [],
            'file_count': 0,
            'metadata': None,
            'first_path': first_path,
        })
        info['dirs'].append(root_path)
        info['file_count'] += len(dicom_names)
        if info['metadata'] is None:
            meta = _normalize_meta(extract_metadata(str(first_path)))
            meta['StudyInstanceUID'] = meta.get('StudyInstanceUID') or study_uid
            info['metadata'] = meta

    cases: List[Dict[str, Any]] = []
    for key, info in grouped.items():
        meta = info['metadata'] or {}
        dirs = info['dirs']
        try:
            study_dir = Path(os.path.commonpath([str(d.resolve()) for d in dirs]))
        except ValueError:
            study_dir = dirs[0]
        try:
            mtime = info['first_path'].stat().st_mtime
        except Exception:
            mtime = 0.0
        cases.append({
            'folder_name': study_dir.name,
            'study_dir': str(study_dir),
            'study_uid': meta.get('StudyInstanceUID') or (key if key.startswith('1.') else ''),
            'patient_name': meta.get('PatientName', 'N/A') or 'N/A',
            'patient_id': meta.get('PatientID', 'N/A') or 'N/A',
            'study_date': meta.get('StudyDate', 'N/A') or 'N/A',
            'study_description': meta.get('StudyDescription', '') or '',
            'slice_count': info['file_count'],
            'mtime': mtime,
        })

    cases.sort(key=lambda item: item.get('mtime', 0.0), reverse=True)
    logger.info("[AortaDataLoader] 在 %s 下发现 %d 个病例目录", scan_dir, len(cases))
    return cases


def load_aorta_case(study_dir: str,
                    file_list: Optional[List[str]] = None,
                    study_uid: Optional[str] = None) -> AortaCaseData:
    """
    读取指定 Study 目录的 CHEST 序列并标准化为主动脉算法输入格式。

    标准化规则（与 V3 load_dicom_sequence / NiiProcessor 保持一致）：
    - 只筛选 CHEST 序列，优先选择切片数最多的序列；
    - 按 ImagePositionPatient.Z 升序排序（脚→头），SimpleITK 读取；
    - 翻转 Y、X 轴，使方向与 NII 的 ('S','A','R') 一致；
    - spacing 按 (Z, Y, X) 返回。
    """
    study_path = Path(study_dir)
    if file_list:
        all_files = [str(p) for p in file_list]
    else:
        all_files = _collect_dicom_paths(study_path)

    if not all_files:
        raise NoValidSeriesError(f"目录 {study_path} 下未找到有效 DICOM 文件")

    uid_filter = str(study_uid) if study_uid else None
    series_map: Dict[tuple, Dict[str, Any]] = {}

    for path in all_files:
        ds = _read_dicom_header(path)
        if ds is None:
            continue
        su = str(ds.get('StudyInstanceUID', '') or '')
        if uid_filter and su and su != uid_filter:
            continue
        ser = str(ds.get('SeriesInstanceUID', '') or path)
        z = _get_slice_z(ds)
        info = series_map.setdefault((su, ser), {'paths': [], 'z_pos': []})
        info['paths'].append(path)
        info['z_pos'].append(z)

    if not series_map:
        raise NoValidSeriesError(f"目录 {study_path} 下未找到匹配的 DICOM 序列")

    chest_candidates = []
    for (su, ser), info in series_map.items():
        meta = _normalize_meta(extract_metadata(info['paths'][0]))
        meta['StudyInstanceUID'] = meta.get('StudyInstanceUID') or su
        meta['SeriesInstanceUID'] = meta.get('SeriesInstanceUID') or ser
        if determine_body_part(meta) != 'CHEST':
            continue
        chest_candidates.append((info, meta))

    if not chest_candidates:
        raise NonChestDataError("所选数据不是 CHEST 类型，主动脉分系统只接受 CHEST 数据")

    info, meta = max(chest_candidates, key=lambda item: len(item[0]['paths']))

    # 按 Z 升序排序（与 V3 保持一致：脚部在前，头部在后）
    order = sorted(range(len(info['paths'])),
                   key=lambda i: (info['z_pos'][i], info['paths'][i]))
    sorted_paths = [info['paths'][i] for i in order]

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sorted_paths)
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    try:
        image = reader.Execute()
    except Exception as e:
        raise AortaDataError(f"SimpleITK 读取 DICOM 序列失败: {e}")

    image_array = sitk.GetArrayFromImage(image)
    # 翻转 Y、X 轴，使 DICOM 数据方向与 NII 的 ('S','A','R') 一致
    image_array = np.flip(image_array, axis=1)
    image_array = np.flip(image_array, axis=2)
    image_array = np.ascontiguousarray(image_array)

    spacing = np.array(image.GetSpacing(), dtype=float)[::-1]  # (Z, Y, X)

    study_uid_value = meta.get('StudyInstanceUID', '') or ''
    series_uid_value = meta.get('SeriesInstanceUID', '') or ''
    logger.info(
        "[AortaDataLoader] 加载 CHEST 病例成功: folder=%s, shape=%s, spacing=%s, series_uid=%s",
        study_path.name, image_array.shape, spacing, series_uid_value[:40]
    )

    return AortaCaseData(
        data=image_array,
        metadata=meta,
        spacing=spacing,
        file_list=sorted_paths,
        study_uid=study_uid_value,
        series_uid=series_uid_value,
        study_dir=str(study_path),
        folder_name=study_path.name,
    )
