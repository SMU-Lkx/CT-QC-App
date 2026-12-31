# AppV4_Cloud/test_aorta_demo.py
"""
AortaManager 端到端测试脚本（DICOM 输入，不依赖 UI）

改路径 → 编辑下面两个常量 → 直接运行。
与主程序使用同一条加载路径（DcmProcessor.load_dcm_data）。

需要：
    - 权重已就位 AortaNCCT/weights/whole/NCCT_DenseNet121/best_epoch19.pth
    - aorta_config.json 已由 aorta_config.json 复制改名
"""

import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# ==================== 参数区（改这里） ====================
STUDY_DIR = r'D:\job\医共体\CT_QualityControl_Chest\data\DICOM\chidong1\1\LUNG'
CONFIG_PATH = r'C:\Users\lkx\Desktop\CTQualityControlApp\aorta_config.json'
# =========================================================

# 让脚本能 import AppV4_Cloud 下的模块（与软件运行时环境一致）
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'AppV4_Cloud'))

from DcmProcessor import load_dcm_data


def read_spacing(dicom_dir):
    """从 DICOM 读取 (z, y, x) mm 间距。测试用，软件内由 DataManager 提供。"""
    files = sorted(Path(dicom_dir).glob('*.dcm'))
    assert files, f"目录中没有 .dcm 文件: {dicom_dir}"
    img = sitk.ReadImage(str(files[0]))
    sp = img.GetSpacing()  # sitk 顺序 (x, y, z)
    return (float(sp[2]), float(sp[1]), float(sp[0]))


def main():
    study_dir = Path(STUDY_DIR)
    config_path = Path(CONFIG_PATH)
    assert study_dir.is_dir(), f"找不到目录: {study_dir}"
    assert config_path.exists(), f"找不到配置文件: {config_path}"

    # ---- 与主程序相同的 DICOM 加载路径 ----
    data, metadata, file_list = load_dcm_data(study_dir)
    if data is None:
        print("load_dcm_data 返回空，检查目录内容")
        sys.exit(1)

    image = np.ascontiguousarray(data, dtype=np.float32)  # (Z, Y, X) HU
    spacing = read_spacing(study_dir)

    from AortaManager import AortaManager
    manager = AortaManager(str(config_path))

    print(f"Study: {study_dir.name}")
    print(f"输入: shape={image.shape}, spacing=({spacing[0]:.2f}, {spacing[1]:.2f}, {spacing[2]:.2f}) mm")
    print(f"序列描述: {metadata.get('SeriesDescription', 'N/A')}")

    t0 = time.time()
    result = manager._run_pipeline(
        image_array=image,
        spacing=spacing,
        metadata=metadata,
    )
    dt = time.time() - t0

    cls = result['classification']
    print("\n===== 主动脉分析结果 =====")
    print(f"阴性概率: {cls['negative']:.4f}")
    print(f"A 型概率: {cls['A']:.4f}")
    print(f"B 型概率: {cls['B']:.4f}")
    print(f"检出阳性: {cls['detected']}")
    print(f"预测类别: {cls['predicted']}")
    if cls['detected']:
        print("提示: 主动脉夹层可能，建议转上级医院行 CTA 确诊")
    print(f"\n耗时: {dt:.1f} s")


if __name__ == '__main__':
    main()