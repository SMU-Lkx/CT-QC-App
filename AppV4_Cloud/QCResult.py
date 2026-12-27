# AppV4_Cloud/QCResult.py
"""
质控模型统一输出协议

所有模型最终返回：

{
    "status": "PASS" / "FAIL",
    "code": "唯一英文编码",
    "label": "中文显示名称",
    "confidence": float
}

"""


def qc_pass(
        code: str,
        label: str = "正常",
        confidence: float = 1.0
):
    """
    正常结果
    """

    return {
        "status": "PASS",
        "code": code,
        "label": label,
        "confidence": float(confidence)
    }



def qc_fail(
        code: str,
        label: str,
        confidence: float = 1.0
):
    """
    异常结果
    """

    return {
        "status": "FAIL",
        "code": code,
        "label": label,
        "confidence": float(confidence)
    }