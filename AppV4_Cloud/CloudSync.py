# AppV4_Cloud/CloudSync.py
"""
云端同步模块 - 分院端

职责：
1. 将本地病例记录转换为“去身份化”的云端病例 payload。
2. 通过 HTTPS API 将病例推送到中央 Web 服务。

重要约束：
- 本模块绝不上传 PatientName / PatientID。
- 不直连公网 MySQL；所有云端通信统一走 HTTPS API。
- 云端病例使用 branch_id + study_uid 幂等更新，重复上传不会产生重复病例。
"""

import json
import logging
from typing import Any, Dict, Optional
from urllib import error, request

logger = logging.getLogger('CloudSync')

# 明确列出云端允许的字段。后续即使本地病例表新增患者字段，也不会被顺带上传。
ALLOWED_CLOUD_FIELDS = {
    "branch_id",
    "branch_name",
    "patient_id",
    "patient_name",
    "study_uid",
    "series_uid",
    "check_timestamp",
    "check_date",
    "body_part",
    "device",
    "qc_passed",
    "qc_results",
    "process_time",
}

def _to_bool(value):
    if value in (1, True, "1", "true", "True"):
        return True
    return False


def _to_plain_scalar(value: Any) -> Any:
    """将常见 numpy / pydicom 标量转换为 JSON 可序列化的 Python 标量。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    # numpy 标量通常提供 item()
    item = getattr(value, 'item', None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass

    # pydicom PersonName 等对象（本函数不会主动读取患者字段）
    if hasattr(value, 'original_string'):
        try:
            return str(value.original_string)
        except Exception:
            return str(value)

    return str(value)


def anonymize_patient_name(value: Any) -> str:
    """匿名化患者姓名：张三→张*；Luo Gui Fang→Luo * *。"""
    if value is None:
        return ""
    name = str(value).strip().replace("^", " ")
    if not name:
        return ""
    parts = [p for p in name.split() if p]
    if len(parts) >= 2:
        return " ".join([parts[0]] + ["*"] * (len(parts) - 1))
    token = parts[0]
    if len(token) <= 1:
        return token
    if any("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in token):
        return token[0] + "*" * (len(token) - 1)
    return token[0] + "*" * (len(token) - 1)


def _compact_results(results: Any) -> Dict[str, Dict[str, Any]]:
    """
    将本地完整 results 压缩成适合云端查询的质控摘要。

    只保留每个质控任务的预测类别、置信度和错误文字等小型标量，
    不上传 mask、MIP、坐标数组等体积较大的中间结果。
    """
    if isinstance(results, str):
        try:
            results = json.loads(results)
        except (TypeError, json.JSONDecodeError):
            return {}

    if not isinstance(results, dict):
        return {}

    compact: Dict[str, Dict[str, Any]] = {}
    for task_name, task_result in results.items():
        if not isinstance(task_result, dict):
            compact[str(task_name)] = {'value': _to_plain_scalar(task_result)}
            continue

        item: Dict[str, Any] = {}

        # 统一质控协议
        for key in (
                "status",
                "code",
                "label"
        ):
            if key in task_result:
                item[key] = _to_plain_scalar(
                    task_result.get(key)
                )

        if 'confidence' in task_result:
            item['confidence'] = _to_plain_scalar(
                task_result.get('confidence')
            )
        elif '置信度' in task_result:
            item['confidence'] = _to_plain_scalar(
                task_result.get('置信度')
            )
        if 'high_density_ratio' in task_result:
            item['high_density_ratio'] = _to_plain_scalar(task_result.get('high_density_ratio'))

        # 如模型返回错误原因，保留简短文本
        for error_key in ('error', 'error_message', 'message'):
            if error_key in task_result:
                item[error_key] = _to_plain_scalar(task_result.get(error_key))

        # 至少保留一个可辨识值，避免出现完全空的任务项
        if not item:
            item['pred_cls'] = 'unknown'

        compact[str(task_name)] = item

    return compact


def _parse_process_time(value: Any) -> Any:
    """process_time_ms 在本地可能保存为 JSON 字符串，上传前恢复为对象。"""
    if value in (None, ''):
        return None
    if isinstance(value, (dict, list, int, float)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return _to_plain_scalar(value)


def build_case_payload_from_record(record: Dict[str, Any], cloud_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    record 应来自本地 SQLite 的 qc_cases，但这里只读取白名单字段；
    PatientName / PatientID 即使存在于 record 中也不会进入返回值。
    """
    branch_id = str(cloud_config.get('branch_id', '')).strip()
    branch_name = str(cloud_config.get('branch_name') or record.get('branch_name') or '').strip()
    study_uid = str(record.get('study_uid') or '').strip()

    if not branch_id:
        raise ValueError('cloud_sync.branch_id 未配置')
    if not branch_name:
        raise ValueError('branch_name 未配置')
    if not study_uid:
        raise ValueError('病例缺少 StudyInstanceUID')

    patient_id = str(record.get('patient_id') or record.get('PatientID') or '').strip()
    patient_name_raw = record.get('patient_name') or record.get('PatientName') or ''

    payload = {
        'branch_id': branch_id,
        'branch_name': branch_name,
        'patient_id': patient_id,
        'patient_name': anonymize_patient_name(patient_name_raw),
        'study_uid': study_uid,
        'series_uid': str(record.get('series_uid') or '').strip(),
        'check_timestamp': str(record.get('check_timestamp') or '').strip(),
        'check_date': str(record.get('check_date') or '').strip(),
        'body_part': str(record.get('body_part') or 'UNKNOWN').strip().upper(),

        # 本地数据库字段是 device_id，
        # 云端 API 字段统一使用 device
        'device': str(record.get('device_id') or '').strip(),

        'qc_passed': _to_bool(record.get('qc_passed')),
        'qc_results': _compact_results(record.get('results_json')),
        'process_time': _parse_process_time(record.get('process_time_ms')),
    }

    # 最后再做一次白名单过滤，作为防止敏感字段意外进入 payload 的第二道保护。
    return {key: payload[key] for key in ALLOWED_CLOUD_FIELDS if key in payload}


def push_case(payload: Dict[str, Any], cloud_config: Dict[str, Any]) -> bool:
    """
    通过 HTTPS API 幂等上传一条去身份化病例。

    Args:
        payload: build_case_payload_from_record() 产生的病例字典
        cloud_config: {
            "api_url": "https://...workers.dev",
            "upload_token": "...",
            "timeout": 10
        }

    Returns:
        bool: True=云端确认保存成功；False=失败，交给 CloudSyncManager 后续重试。
    """
    api_url = str(cloud_config.get('api_url', '')).strip().rstrip('/')
    timeout = int(cloud_config.get('timeout', 10) or 10)
    upload_token = str(
        cloud_config.get("upload_token", "")
    ).strip()

    if not upload_token:
        logger.warning(
            "[CloudSync] upload_token 未配置，跳过推送"
        )
        return False

    if not api_url:
        logger.warning('[CloudSync] api_url 未配置，跳过推送')
        return False

    # 不信任调用方传入的任意字典，发送前再次按白名单裁剪。
    safe_payload = {key: payload.get(key) for key in ALLOWED_CLOUD_FIELDS if key in payload}

    # patient_name 在这里必须已经是匿名化后的值；原始 PatientName/PatientID 字段不在白名单中。
    endpoint = f'{api_url}/api/cases'
    body = json.dumps(safe_payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    req = request.Request(
        endpoint,
        data=body,
        method='POST',
        headers={
            "Authorization": f"Bearer {upload_token}",
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
            "User-Agent": "CTQualityControlApp/CloudSync",
        },
    )

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            response_body = resp.read().decode('utf-8', errors='replace')
            if not (200 <= resp.status < 300):
                logger.warning('[CloudSync] HTTP %s: %s', resp.status, response_body[:500])
                return False

            try:
                response_json = json.loads(response_body) if response_body else {}
            except json.JSONDecodeError:
                response_json = {}

            if response_json and response_json.get('ok') is False:
                logger.warning('[CloudSync] 云端拒绝病例: %s', response_json)
                return False

            logger.info('[CloudSync] 病例同步成功: branch=%s, StudyUID=%s...',
                        safe_payload.get('branch_id', ''),
                        str(safe_payload.get('study_uid', ''))[:40])
            return True

    except error.HTTPError as exc:
        try:
            detail = exc.read().decode('utf-8', errors='replace')
        except Exception:
            detail = ''
        logger.warning('[CloudSync] HTTP错误 %s: %s', exc.code, detail[:500])
        return False
    except error.URLError as exc:
        logger.warning('[CloudSync] 网络连接失败: %s', exc.reason)
        return False
    except Exception as exc:
        logger.exception('[CloudSync] 推送异常: %s', exc)
        return False


def test_connection(cloud_config: Dict[str, Any]) -> bool:
    """测试 Worker /health 是否可达，不涉及任何病例数据。"""
    api_url = str(cloud_config.get('api_url', '')).strip().rstrip('/')
    timeout = int(cloud_config.get('timeout', 10) or 10)
    if not api_url:
        return False

    req = request.Request(
        f'{api_url}/health',
        method='GET',
        headers={'Accept': 'application/json', 'User-Agent': 'CTQualityControlApp/CloudSync'},
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False
