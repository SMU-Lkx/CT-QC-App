# AppV4_Cloud/DcmProcessor.py
"""
处理DICOM数据的各种函数。
"""
import logging
# logging.basicConfig(
#     level=logging.DEBUG,
#     format='[%(asctime)s] %(levelname)s - %(message)s',
#     force=True)          # 强制覆盖之前所有配置
from typing import Optional, Dict, List
import pydicom
import SimpleITK as sitk
import numpy as np
from pathlib import Path
from collections import defaultdict
from user_settings import match_user_keywords

logger = logging.getLogger(__name__)  # 使用于backend.py一样的配置，全局日志设置
logging.getLogger('SimpleITK').setLevel(logging.ERROR)  # 忽略层距不均一的报警

def _decode_bytes(raw: bytes, fallback: str = 'N/A') -> str:
    """按 UTF-8 → GB18030 顺序尝试解码 DICOM 文本字节（GB18030兼容GBK/GB2312）"""
    for enc in ('utf-8', 'gb18030'):
        try:
            return raw.decode(enc).strip('\x00')
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')


def _dicom_text(ds, keyword: str, default: str = 'N/A') -> str:
    """
    从 Dataset 取文本字段并保证中文正确解码。
    兼容未声明/错误声明 SpecificCharacterSet (0008,0005) 的 GBK/UTF-8 数据。
    """
    value = ds.get(keyword)
    if value is None:
        return default

    # PersonName 等保留原始字节的类型：直接从原始字节解码
    raw = getattr(value, 'original_string', None)
    if isinstance(raw, bytes):
        return _decode_bytes(raw, default)

    s = str(value)
    if s.isascii():
        return s  # 纯ASCII不存在编码问题

    # pydicom 按 latin-1 误解码的非ASCII文本：还原字节后重新解码
    try:
        return _decode_bytes(s.encode('latin-1'), s)
    except UnicodeEncodeError:
        return s  # 已是正确解码的中文（如声明了ISO_IR 192），保持原样


def _is_valid_series(series_meta) -> bool:
    """判断一个序列是否为有效序列"""
    ok, _reason = match_user_keywords(series_meta)
    return ok


# ---------- 递归收集所有 dcm ----------
def _is_dicom_raw(path):
    """魔数判断，异常按 False 处理"""
    try:
        with path.open('rb') as f:
            f.seek(128)
            return f.read(4) == b'DICM'
    except Exception as e:
        logger.debug(f"[DcmProcessor] 魔数读取失败 {path}: {e}")
        return False


def is_image_dicom(file_path: str) -> bool:
    """检查DICOM文件是否包含有效的图像数据"""
    try:
        ds = pydicom.dcmread(file_path, stop_before_pixels=True)

        # 检查必要的图像标签
        if not hasattr(ds, 'ImagePositionPatient'):
            return False

        if not hasattr(ds, 'ImageOrientationPatient'):
            return False

        # 检查SOP Class UID，排除非图像类型
        sop_class_uid = str(ds.get('SOPClassUID', ''))
        non_image_sop_classes = {
            '1.2.840.10008.5.1.4.1.1.88.11',  # Basic Text SR
            '1.2.840.10008.5.1.4.1.1.88.22',  # Comprehensive SR
            '1.2.840.10008.5.1.4.1.1.88.33',  # Chest CAD SR
            '1.2.840.10008.5.1.4.1.1.88.50',  # Enhanced SR
            '1.2.840.10008.5.1.4.1.1.88.59',  # X-Ray Radiation Dose SR
            '1.2.840.10008.5.1.4.1.1.88.65',  # Radiopharmaceutical Radiation Dose SR
            '1.2.840.10008.5.1.4.1.1.88.67',  # Colon CAD SR
            '1.2.840.10008.5.1.4.1.1.88.69',  # Implantation Plan SR
            '1.2.840.10008.5.1.4.1.1.88.70',  # Acquisition Context SR
            '1.2.840.10008.5.1.4.1.1.88.71',  # Simplified Adult Echo SR
            '1.2.840.10008.5.1.4.1.1.88.72',  # Patient Radiation Dose SR
        }

        if sop_class_uid in non_image_sop_classes:
            return False

        # 检查Series Description，排除已知的非图像序列
        series_desc = str(ds.get('SeriesDescription', '')).upper()
        non_image_keywords = {
            'DOSE', 'REPORT', 'SR', 'STRUCTURED', 'DOCUMENT',
            'PRESENTATION', 'KEY OBJECT', 'SPECTROSCOPY'
        }

        if any(keyword in series_desc for keyword in non_image_keywords):
            return False

        return True

    except Exception as e:
        logger.debug(f"[DcmProcessor-is_image_dicom] 检查图像数据失败 {file_path}: {e}")
        return False

def _collect_dicom_paths(root_dir: Path) -> List[str]:
    """返回 root_dir 下（单层 or 递归）所有合法 DICOM 路径"""
    paths: list[str] = []
    if not root_dir.exists() or not root_dir.is_dir():
        logger.warning('[DcmProcessor-_collect...paths] 目录不存在或非目录: %s', root_dir)
        return paths
    try:
        for p in root_dir.rglob('*'):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {'.dcm', '.ima', '.img'}:
                continue
            if _is_dicom_raw(p) and is_image_dicom(str(p)):
                paths.append(str(p))
    except Exception as e:
        logger.error(f"[DcmProcessor-_collect...paths] 目录检查异常 {root_dir}: {e}", exc_info=True)  # exc_info将完整堆栈traceback打印出来
        return paths
            ## 不是图像DICOM就静默跳过，不打 warning（避免刷屏）
    except PermissionError as e:
        logger.error(f"[DcmProcessor-_collect...paths] 目录权限不足 {root_dir}: {e}")
    logger.info(f"[DcmProcessor-_collect...paths] 共收集 {len(paths)} 个 图像DICOM 文件")
    return paths

def find_series_reload(series_uid: str, root_dir: Path):
    """
    在 root_dir 下递归扫描，返回同一 SeriesInstanceUID 的所有 .dcm 文件
    路径按修改时间升序排列，保证 slice 顺序稳定。
    """
    if not root_dir.exists():
        return []

    def _is_dcm(p: Path):
        return p.suffix.lower() in {'.dcm', '.ima', '.img'}

    files = []
    for p in root_dir.rglob('*'):
        if not _is_dcm(p):
            continue
        try:
            # 使用 dcmread 确保读取完整元数据
            ds = pydicom.dcmread(p, stop_before_pixels=True)
            if ds.get('SeriesInstanceUID') == series_uid:
                files.append(p)
        except Exception:
            continue

    # 按文件修改时间升序，保证 slice 顺序
    files.sort(key=lambda x: x.stat().st_mtime)
    logging.info(f"[DcmProcessor-find_series_reload] SeriesUID [{series_uid}] 共找到 {len(files)} 个文件")
    return files

def _group_by_series(dicom_paths):
    """手动把文件列表按 (StudyUID, SeriesUID) 分组，并按物理Z位置排序"""
    # 第一步：收集所有文件的元数据信息
    file_infos = []
    for p in dicom_paths:
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True)
            study_uid = str(ds.get('StudyInstanceUID', ''))
            series_uid = str(ds.get('SeriesInstanceUID', ''))
            instance_num = ds.get('InstanceNumber', 0)
            position = ds.get('ImagePositionPatient', [0, 0, 0])
            z_pos = position[2] if len(position) > 2 else 0

            file_infos.append({
                'path': p,
                'study_uid': study_uid,
                'series_uid': series_uid,
                'instance_num': instance_num,
                'z_pos': z_pos
            })
        except Exception as e:
            logger.warning(f"[DcmProcessor] _group_by_series 读取文件 {p} 失败: {e}")
            continue

    # 第二步：按(study_uid, series_uid)分组
    buckets = defaultdict(list)
    for info in file_infos:
        key = (info['study_uid'], info['series_uid'])
        buckets[key].append(info)

    # 第三步：对每个组内的文件按Z值降序排序（Z值大的头部在前）
    sorted_buckets = {}
    for key, infos in buckets.items():
        # 按Z值降序排序（Z值大的在数组前面，对应头部）
        infos.sort(key=lambda x: x['z_pos'], reverse=True)

        # 只返回路径列表
        sorted_buckets[key] = [info['path'] for info in infos]

        # 调试：检查排序结果
        if len(sorted_buckets[key]) > 0:
            z_positions = [info['z_pos'] for info in infos]
            # logger.debug(f"序列 {key[1][:20]}... 按Z值降序排序: {max(z_positions):.2f} -> {min(z_positions):.2f}")

    return sorted_buckets


def load_dcm_data(folder_path: Path,
                  study_uid: str = None, file_list: list = None) -> tuple:
    logging.info(f'[DcmProcessor-load_dcm_data] 正在加载DICOM数据 <Study目录>: {folder_path}')
    filtered_files = []
    # 如果指定了file_list则直接加载file_list里的数据 （此时file_list经用户确认已完整）
    if file_list is not None:
        filtered_files = file_list

    # 如未指定file_list，则通过study_uid遍历可用数据
    elif study_uid is not None :
        filtered_files = _collect_dicom_paths(folder_path)   # list
    # 通过【手动加载】时，根据所选study_dir目录遍历数据
    elif folder_path is not None:
        filtered_files = _collect_dicom_paths(folder_path)

    all_files = filtered_files
    if not all_files:
        logging.warning(f'[DcmProcessor-load_dcm_data] 未找到StudyUID为<{study_uid}>的DICOM文件')
        return None, None, None

    # 手动分组(Study, Series)
    buckets = _group_by_series(all_files)
    if not buckets:
        logging.warning('未找到任何 DICOM 序列')
        return None, None, None

    # 3. 构造 all_series
    all_series = []
    for (study_uid, series_uid), paths in buckets.items():
        meta = extract_metadata(paths[0])
        meta['dicom_names'] = paths
        meta['slice_count'] = len(paths)
        all_series.append({
            'series_id': series_uid,
            'dicom_names': paths,
            'metadata': meta,
            'slice_count': len(paths)
        })

    logger.info(
        f"\n[DcmProcessor-load_dcm_data] 开始处理Study目录 {folder_path}\n"
        f"├── 递归扫描到的 DICOM 文件总数: {len(all_files)}\n"
        f"├── 找到序列个数: {len(all_series)}"
    )
    for idx, ser in enumerate(all_series, 1):
        series_dir_name = Path(ser['dicom_names'][0]).parent.name
        logger.info(
            f"│   ├── 序列{idx} ({series_dir_name}): "
            f"{ser['metadata'].get('SeriesDescription', 'N/A')} "
            f"({ser['slice_count']} 张) "
            f"[用户规则:{match_user_keywords(ser['metadata'])}  "
            f"轴向:{'AXIAL' in str(ser['metadata'].get('ImageType', ''))}]"
        )

    # 4. 唯一判决：用户关键字规则
    valid_series = [s for s in all_series if _is_valid_series(s['metadata'])]
    if not valid_series:
        logging.warning("[DcmProcessor-load_dcm_data] 目录下无序列通过用户关键字规则")
        return None, None, None

    # 5. 次要偏好：优先轴向，再选切片最多
    axial_valid = [
        s for s in valid_series
        if 'AXIAL' in str(s['metadata'].get('ImageType', '')).upper() or
           'AXIAL' in str(s['metadata'].get('SeriesDescription', '')).upper()
    ]
    selected_series = max(axial_valid if axial_valid else valid_series,
                          key=lambda x: x['slice_count'])

    dicom_names = selected_series['dicom_names']
    metadata = selected_series['metadata']
    logging.info("[DcmProcessor-load_dcm_data] 选中序列：<%s> （%d 张）",
                 Path(dicom_names[0]).parent.name,
                 len(dicom_names))

    # 添加调试信息：检查文件序列
    # dicom_names = debug_file_sequence_info(dicom_names)

    # 验证SimpleITK读取顺序
    # verify_sitk_reading_order(dicom_names)

    # 直接设置方向为idx0=head（因为已经按Z值降序排序）
    metadata['slice_direction'] = "idx0=head"
    # logger.info("[DcmProcessor-load_dcm_data] 已按Z值降序排序，数组索引0对应头部（Z值最大的切片）")

    reader = sitk.ImageSeriesReader()

    # 直接使用已经按Z值排序的文件列表
    reader.SetFileNames(dicom_names)
    sitk.ProcessObject.SetGlobalWarningDisplay(False) # 禁用 SimpleITK 警告显示

    try:
        image = reader.Execute()
    except Exception as e:
        logger.error(f"[DcmProcessor-load_dcm_data] SimpleITK读取失败: {e}")
        return None, None, None

    image_data = sitk.GetArrayFromImage(image)  # [z,y,x]

    # 获取第一个和最后一个切片的Z位置（用于验证）
    ds_first = pydicom.dcmread(dicom_names[0], stop_before_pixels=True)
    ds_last = pydicom.dcmread(dicom_names[-1], stop_before_pixels=True)

    first_z = ds_first.ImagePositionPatient[2] if hasattr(ds_first, 'ImagePositionPatient') else 0
    last_z = ds_last.ImagePositionPatient[2] if hasattr(ds_last, 'ImagePositionPatient') else 0

    # logger.debug(f"[DcmProcessor-load_dcm_data] Z值验证: 数组[0]={first_z:.2f} (头部), 数组[-1]={last_z:.2f} (脚部)")

    # 验证排序是否正确（Z值应该递减）
    if first_z < last_z:
        logger.warning("[DcmProcessor-load_dcm_data] Z值排序异常！数组0索引的Z值比最后一个索引小，可能需要翻转")
        # 自动修正：翻转数组使头部在前
        image_data = np.flip(image_data, axis=0)
        # logger.info("[DcmProcessor-load_dcm_data] 已自动翻转数组，确保头部在数组索引0")
    else:
        pass
        # logger.info("[DcmProcessor-load_dcm_data] Z值排序正确：头部在数组索引0")

    return image_data, metadata, filtered_files


def extract_metadata(dicom_file):
    """从DICOM文件中提取元数据"""
    try:
        dcm_data = pydicom.dcmread(dicom_file, stop_before_pixels=True) # 不读取像素
        metadata = {
            'PatientName': _dicom_text(dcm_data, 'PatientName'),
            'PatientID': _dicom_text(dcm_data, 'PatientID'),
            'PatientBirthDate': _dicom_text(dcm_data, 'PatientBirthDate'),
            'PatientSex': _dicom_text(dcm_data, 'PatientSex'),
            'StudyDate': _dicom_text(dcm_data, 'StudyDate'),
            'StudyTime': _dicom_text(dcm_data, 'StudyTime'),
            'Modality': _dicom_text(dcm_data, 'Modality'),
            'InstitutionName': _dicom_text(dcm_data, 'InstitutionName'),
            'Manufacturer': _dicom_text(dcm_data, 'Manufacturer'),
            'ManufacturerModelName': _dicom_text(dcm_data, 'ManufacturerModelName'),
            'DeviceSerialNumber': _dicom_text(dcm_data, 'DeviceSerialNumber'),
            'SoftwareVersions': _dicom_text(dcm_data, 'SoftwareVersions'),
            'ProtocolName': _dicom_text(dcm_data, 'ProtocolName'),
            'StudyDescription': _dicom_text(dcm_data, 'StudyDescription'),
            'SeriesDescription': _dicom_text(dcm_data, 'SeriesDescription'),
            'SliceThickness': float(dcm_data.get('SliceThickness', -1)),  # 层厚
            'BodyPartExamined': _dicom_text(dcm_data, 'BodyPartExamined'),
            # 扫描类型：ORIGINAL=原始采集图像 / DERIVED=派生图像 PRIMARY=主要图像序列 AXIAL=轴向扫描 / LOCALIZER=预扫定位图像
            'ImageType': dcm_data.get('ImageType', 'AXIAL'),
            'StudyInstanceUID': dcm_data.get('StudyInstanceUID', ''),
            'SeriesInstanceUID': dcm_data.get('SeriesInstanceUID', ''),
            'SeriesNumber': str(dcm_data.get('SeriesNumber', '0')),  # 序列编号
            'Spacing': dcm_data.get('Spacing',  (1.0, 1.0, 1.0)),   # 先设置默认的几何信息，避免崩溃
            'Origin': dcm_data.get('Origin', (0.0, 0.0, 0.0)),
            'Direction': dcm_data.get('Direction', np.eye(3).ravel())
        }
        return metadata
    except Exception as e:
        logger.error(f"[DcmProcessor] extract_metadata 读取 {dicom_file} 失败: {e}")
        return {}

def get_slice_fast(data, plane, idx):
    """根据体素索引从内存中快速获取对应坐标的切片"""
    try:
        if plane == 'sag':
            return data[:, :, idx]  # D, H, W -> sagittal    # data=[z,y,x]
        elif plane == 'cor':
            return data[:, idx, :]  # D, H, W -> coronal
        else:
            return data[idx, :, :]   # D, H, W -> axial
    except Exception as e:
        logger.error(f"[DcmProcessor] get_slice_fast plane={plane} idx={idx} 失败: {e}")

        return np.zeros((1, 1), dtype=data.dtype)


def pick_valid_series_for_watcher(study_dir: Path,
                                  study_uid: str = None,
                                  attempt: int = 1,) -> Optional[Dict]:
    """
    扫描目标目录下的有效序列。纯手动模式：不自动评估，但要把文件列表交出去，让 UI 能点“开始评估”
    """
    # 1. 用内部函数把文件筛出来（不等待、不重试）
    result = _pick_valid_series_internal(
        study_dir=study_dir,
        study_uid=study_uid,
        attempt=attempt
    )
    if not result or not result.get('files'):
        logger.warning("[DcmProcessor-pick_valid...watcher] 未找到有效序列，<%s> 被忽略", study_dir.name)
        return None

    # 2. 只返回最小信息，不跑模型
    logger.info("[DcmProcessor-pick_valid...watcher] 目前发现新 Study<%s>，共 %d 个有效平扫文件",
                study_dir.name, len(result['files']))
    return {
        'StudyDir': str(study_dir),
        'SeriesInstanceUID': result.get('SeriesInstanceUID', 'N/A'),
        'files': result['files'],          # 待评估的序列的文件列表
        'PatientName': result.get('PatientName', ''),
        'StudyDescription': result.get('StudyDescription', ''),
        'SliceCount': len(result['files']),
        'StudyInstanceUID': result.get('StudyInstanceUID', 'N/A'),
    }


def _pick_valid_series_internal(study_dir: Path,
                                study_uid: str = None,
                                attempt: int = 1) -> Optional[Dict]:
    """
    内部实现，供pick_valid_series_for_watcher调用
    """
    all_files = _collect_dicom_paths(study_dir)
    logger.info('[DcmProcessor-pick_valid...internal] Study<%s> 第%d次扫描:共 %d 个文件',
                    study_dir.name, attempt, len(all_files))

    if not all_files:
        display_dir_name = study_uid if study_uid else study_dir.name
        logger.warning('[DcmProcessor-_pick_valid...internal] Study<%s> 第%d次扫描: 目录下无任何 DICOM 文件', display_dir_name, attempt)
        return None

    # 如果指定了study_uid，进一步过滤文件
    if study_uid is not None:
        filtered_files = []
        for file_path in all_files:
            try:
                ds = pydicom.dcmread(file_path, stop_before_pixels=True)
                file_study_uid = str(ds.get('StudyInstanceUID', ''))
                if file_study_uid == study_uid:
                    filtered_files.append(file_path)
                else:
                    logger.debug(f"[DcmProcessor-_pick_valid...internal] 文件 {file_path} 的StudyUID不匹配: {file_study_uid} != {study_uid}")
            except Exception as e:
                logger.debug(f"[DcmProcessor-_pick_valid...internal] 读取文件 {file_path} 失败: {e}")
                continue

        if not filtered_files:
            logger.warning('[DcmProcessor-_pick_valid...internal] Study<%s> 第%d次扫描: 未找到属于 UID=%s 的 DICOM 文件',
                           study_dir.name, attempt, study_uid)
            return None
        all_files = filtered_files

    # 把文件列表按 (StudyUID, SeriesUID) 分组
    buckets = _group_by_series(all_files)
    if not buckets:
        logger.warning('[DcmProcessor-_pick_valid...internal] Study<%s> 第%d次扫描: 未找到任何 DICOM 序列', study_dir.name, attempt)
        return None

    # 构建虚拟序列结构
    all_series = []
    for (study_uid, series_uid), paths in buckets.items():
        try:
            first_meta = extract_metadata(paths[0])
            # 在虚拟目录模式下，我们需要手动设置dicom_names
            first_meta['dicom_names'] = paths
            first_meta['slice_count'] = len(paths)
            all_series.append(first_meta)
        except Exception as e:
            logger.warning(f"[DcmProcessor-_pick_valid...internal] 构建序列信息失败: {e}")
            continue

    if not all_series:
        logger.warning('[DcmProcessor-_pick_valid...internal] <%s> 第%d次扫描: 切片>2 的序列数量为 0', study_dir.name, attempt)
        return None

    logger.info("[DcmProcessor-_pick_valid...internal] 构建虚拟目录：")
    for idx, ser in enumerate(all_series, 1):
        # 在虚拟目录模式下，使用序列描述作为目录名
        series_dir_name = ser.get('SeriesDescription', f'Series_{idx}')
        logger.info(
            f"│   ├── 序列{idx} ({series_dir_name}) "
            f"({ser['slice_count']} 张) "
            f"[有效平扫:{match_user_keywords(ser)}  轴向:{'AXIAL' in str(ser.get('ImageType', ''))}]"
            f"[SeriesUID:{ser.get('SeriesInstanceUID', 'N/A')}]"
        )

    logger.info('[DcmProcessor-_pick_valid...internal] <%s> 第%d次扫描: 开始通过关键字匹配 %d 个候选序列（切片>2）', study_dir.name, attempt, len(all_series))

    # 2) 逐序列检查并记录原因
    reasons, candidate = [], []
    for idx, meta in enumerate(all_series, 1):
        ok, reason = match_user_keywords(meta)
        if not ok:
            reasons.append(f"  序列{idx}: {meta.get('SeriesDescription', '')} → {reason}")
            continue
        candidate.append(meta)

    # [新增] 部位过滤：只保留 HEAD/CHEST
    candidate = [meta for meta in candidate if determine_body_part(meta) in ('HEAD', 'CHEST')]

    if not candidate:
        logger.warning('[DcmProcessor-_pick_valid...internal] <%s> 第%d次扫描: 无目标部位(HEAD/CHEST)序列',
                       study_dir.name, attempt)
        return None

    # 从中选择长度最长的序列作为处理序列
    selected = max(candidate, key=lambda x: len(x['dicom_names']))

    # 4) 构造返回
    return {
        'StudyDir': str(study_dir),
        'SeriesInstanceUID': selected.get('SeriesInstanceUID', 'N/A'),
        'files': selected['dicom_names'],
        'PatientName': selected.get('PatientName', ''),
        'StudyDescription': selected.get('StudyDescription', ''),
        'SliceCount': len(selected['dicom_names']),
        'StudyInstanceUID': selected.get('StudyInstanceUID', 'N/A'),
    }


def determine_body_part(metadata: dict) -> str:
    """判断数据的扫描部位返回 'HEAD' / 'CHEST' / 'Others'"""
    body   = str(metadata.get('BodyPartExamined', '')).upper()
    series = str(metadata.get('SeriesDescription', '')).upper()
    prot   = str(metadata.get('ProtocolName', '')).upper()
    study  = str(metadata.get('StudyDescription', '')).upper()

    txt = ' '.join([body, series, prot, study])

    if any(k in txt for k in ('HEAD', 'BRAIN', 'SKULL', 'CRANIAL', '颅脑', '头部')):
        return 'HEAD'
    if any(k in txt for k in ('CHEST', 'THORAX', 'LUNG', 'PULMONARY', '胸部', '肺')):
        return 'CHEST'
    return 'Others'
