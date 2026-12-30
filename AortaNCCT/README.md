# AortaNCCT — 主动脉夹层 NCCT 初筛模块

基于平扫 CT（NCCT）的主动脉夹层筛查模块：三分类（阴性 / Stanford A 型 / B 型），
作为 CTQualityControlApp 的一个功能子模块，面向无 CTA 条件的基层医院场景。

> **定位声明**：本模块输出为**筛查提示**，不是诊断结论。输出阳性时，
> 界面统一提示"建议转上级医院行 CTA 确诊"。仅用于研究 / 教学用途。

## 来源

代码与权重来自内部研究交接包 `aortic-dissection-3d`（整段主动脉三维分类实验），
本目录仅保留 **NCCT 整段三分类（DenseNet121）** 推理所需的推理链路，
已剔除训练代码（`train.py`、`metrics.py` 已验证无依赖并移除，保留 `verify.py` 用于权重自检）。
`configs/whole/` 下的 JSON 为原始训练配置，留存备查，推理不依赖。

## 模型

| 模型 | 权重文件 | 大小 | 外部测试表现 |
|---|---|---|---|
| NCCT_DenseNet121（whole128） | `NCCT_DenseNet121/best_epoch19.pth` | 45.6 MB | 宏平均 AUC 0.824，筛查级检出灵敏度 80.3%（57/71），特异度 77.8% |

已知的局限性（务必阅读）：**B 型的 argmax 敏感度仅约 35%**（A 型约 70%），
即部分 B 型病例的预测类别会落在阴性或 A 型上。因此调用方不应只展示 argmax 结论，
应同时展示三个概率，并按"阴性 vs 阳性"的筛查逻辑做首要呈现。

## 权重下载

权重不随仓库分发（`.gitignore` 已排除），从 GitHub Release 下载：

https://github.com/SMU-Lkx/CT-QC-App/releases/tag/v0.1-weights

下载后放到本目录下的 `weights/whole/NCCT_DenseNet121/best_epoch19.pth`
（保持 manifest.csv 中的相对路径结构），并在 Release 页面核对 SHA256。

## 依赖

```powershell
pip install torch nibabel numpy scipy SimpleITK
```

nnU-Net（253）相关依赖（`nnunetv2`）仅在跑主动脉分割时需要，纯分类不用装。

## 用法

命令行单例推理（需要已裁剪的整段主动脉 NCCT + 同空间 body mask）：

```powershell
python -m aorta.predict NCCT_DenseNet121 <裁剪后NCCT.nii.gz> <输出.json> --mask <body_mask.nii.gz> --device cpu
```

输出 JSON 示例：

```json
{
  "detected": true,
  "prediction": "B",
  "probabilities": {"negative": 0.08, "A": 0.22, "B": 0.70}
}
```

字段说明：`detected` = 预测类别非阴性；`prediction` = argmax 类别（negative / A / B）；
`probabilities` 为 softmax 后的三分类概率。

## 权重自检

```powershell
python -m aorta.verify
```

核对权重清单（manifest.csv）中的文件路径与字节数是否齐全。

## 目录

```
aorta/        推理包（models / spatial / predict / densenet / resnet / networks / verify）
configs/      cta.json（推理配置）+ whole/（训练配置，备查）
weights/      manifest.csv（权重索引，权重文件本身从 Release 下载）
```

## 许可与范围

模型及结果限获授权的研究用途。使用前请阅读源文件中的声明。
