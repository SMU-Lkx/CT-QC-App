import json
import sys
import uuid
from urllib import request, error

from CloudSync import (
    build_case_payload_from_record,
    push_case,
    test_connection,
)


def get_api_url():
    if len(sys.argv) >= 2:
        return sys.argv[1].strip().rstrip("/")
    return "http://172.16.132.128:8000"


def get_json(url):
    req = request.Request(
        url,
        method="GET",
        headers={
            "Accept": "application/json",
            "User-Agent": "CTQualityControlApp/CloudSync-Test",
        },
    )
    with request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(body) if body else {}


def main():
    api_url = get_api_url()

    print("=" * 70)
    print("CloudSync → FastAPI 端到端测试")
    print("=" * 70)
    print(f"API 地址：{api_url}")
    print()

    study_uid = "TEST.CLOUDSYNC." + uuid.uuid4().hex[:12].upper()

    record = {
        "branch_name": "钱排",
        "study_uid": study_uid,
        "series_uid": "TEST.SERIES.001",
        "check_timestamp": "2026-09-24T15:30:00",
        "check_date": "2026-09-24",
        "body_part": "CHEST",

        # 故意放入，验证不会上传
        "patient_name": "【测试患者-不应上传】",
        "patient_id": "【TEST-PATIENT-ID-不应上传】",

        "qc_passed": 0,
        "results_json": {
            "CHEST_MissAlign": {
                "status": "FAIL",
                "code": "CHEST_MISALIGN",
                "label": "胸部摆位不正",
                "confidence": 0.98,
            },
            "CHEST_MotionArti_Bth": {
                "status": "PASS",
                "code": "CHEST_MOTION",
                "label": "正常",
                "confidence": 0.999995,
            },
            "MetalArti": {
                "status": "PASS",
                "code": "METAL_ARTIFACT",
                "label": "正常",
                "confidence": 1.0,
                "high_density_ratio": 0.0123,
            },
        },
        "process_time_ms": {
            "total": 1234,
            "test": True,
        },
    }

    cloud_config = {
        "api_url": api_url,
        "branch_id": "QP001",
        "branch_name": "钱排",
        "timeout": 15,
    }

    print("[1/5] 构造 CloudSync payload...")
    try:
        payload = build_case_payload_from_record(
            record, cloud_config
        )
    except Exception as exc:
        print(f"❌ payload 构造失败：{exc}")
        return 1

    print("✅ payload 构造成功")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print()

    print("[2/5] 检查去身份化...")
    forbidden = {
        "patient_name",
        "patient_id",
        "PatientName",
        "PatientID",
    }

    leaked = forbidden.intersection(payload.keys())
    if leaked:
        print(
            "❌ 测试失败：payload 中发现禁止上传字段："
            + ", ".join(sorted(leaked))
        )
        return 1

    print("✅ PatientName / PatientID 均未进入 payload")
    print()

    print("[3/5] 测试 FastAPI /health...")
    if not test_connection(cloud_config):
        print("❌ /health 连接失败")
        print("请确认 FastAPI 和（如使用公网 URL）cloudflared 都在运行。")
        return 1

    print("✅ /health 连接成功")
    print()

    print("[4/5] 上传测试病例...")
    print(f"Study UID：{study_uid}")

    if not push_case(payload, cloud_config):
        print("❌ push_case() 上传失败")
        return 1

    print("✅ push_case() 返回成功")
    print()

    print("[5/5] 从 FastAPI 查询刚刚上传的病例...")
    try:
        status, response_json = get_json(
            f"{api_url}/api/cases/{study_uid}"
        )
    except error.HTTPError as exc:
        print(f"❌ HTTP 错误：{exc.code}")
        return 1
    except Exception as exc:
        print(f"❌ 查询失败：{exc}")
        return 1

    if status != 200 or not response_json.get("ok"):
        print("❌ FastAPI 查询失败")
        print(json.dumps(
            response_json,
            ensure_ascii=False,
            indent=2,
        ))
        return 1

    saved_case = response_json.get("case", {})

    leaked_server = forbidden.intersection(saved_case.keys())
    if leaked_server:
        print(
            "❌ 测试失败：服务器保存结果发现患者身份字段："
            + ", ".join(sorted(leaked_server))
        )
        return 1

    print("✅ FastAPI 已成功保存并返回病例")
    print(json.dumps(
        saved_case,
        ensure_ascii=False,
        indent=2,
    ))
    print()

    print("=" * 70)
    print("🎉 CloudSync → FastAPI 测试全部通过")
    print("=" * 70)
    print()
    print("已验证：")
    print("  ✅ CloudSync payload 构造")
    print("  ✅ 患者身份字段未上传")
    print("  ✅ FastAPI /health")
    print("  ✅ POST /api/cases")
    print("  ✅ SQLite 保存")
    print("  ✅ GET /api/cases/{study_uid}")
    print()
    print(f"测试 Study UID：{study_uid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
