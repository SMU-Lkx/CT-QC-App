import json, sys, uuid
from urllib import request
from CloudSync import build_case_payload_from_record, push_case, test_connection

api_url=(sys.argv[1] if len(sys.argv)>1 else "http://172.16.132.128:8000").rstrip('/')
study_uid="TEST.PATIENT."+uuid.uuid4().hex[:12].upper()
record={
 "branch_name":"钱排","study_uid":study_uid,"series_uid":"TEST.SERIES.001",
 "check_timestamp":"2026-09-24T16:30:00","check_date":"2026-09-24","body_part":"CHEST",
 "patient_name":"Luo Gui Fang","patient_id":"013853","qc_passed":0,
 "results_json":{"CHEST_MissAlign":{"status":"FAIL","code":"CHEST_MISALIGN","label":"胸部摆位不正","confidence":0.98}},
 "process_time_ms":{"total":1234}
}
config={"api_url":api_url,"branch_id":"QP001","branch_name":"钱排","timeout":15}
payload=build_case_payload_from_record(record,config)
print("Payload:")
print(json.dumps(payload,ensure_ascii=False,indent=2))
assert payload["patient_id"]=="013853"
assert payload["patient_name"]=="Luo * *"
assert "PatientName" not in payload and "PatientID" not in payload
print("\n[1] 匿名化与 PatientID：PASS")
assert test_connection(config), "/health failed"
print("[2] /health：PASS")
assert push_case(payload,config), "push failed"
print("[3] POST /api/cases：PASS")
req=request.Request(f"{api_url}/api/cases/{study_uid}",headers={"Accept":"application/json"})
with request.urlopen(req,timeout=15) as r: data=json.loads(r.read().decode())
case=data["case"]
assert case.get("patient_id")=="013853"
assert case.get("patient_name")=="Luo * *"
print("[4] SQLite 回读：PASS")
print("\n🎉 PatientID 保留 + PatientName 匿名化测试全部通过")
