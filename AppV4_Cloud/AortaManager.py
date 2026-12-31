# AppV4_Cloud/AortaManager.py
"""
主动脉分析管理器（接口文档 v0.1 实现）
========================================
对外唯一门面：UI / 主流程只与本类的三个信号和 analyze() 打交道，
不 import 任何模型细节。

pipeline（第一步：几何裁剪版）:
    NCCT 体积 → body mask(阈值) → 几何规则裁剪"整段主动脉"区域
    → 重采样 128³ / (x+100)/500 / 掩膜外清零（与交接包 whole_input 等价）
    → NCCT_DenseNet121 → 阴性/A/B 三分类概率

下一步（第二步）：把 _simple_aorta_crop 替换为 nnU-Net 253 分割引擎，
本文件其余部分不动。
"""

import json
import logging
import sys
import threading
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal


class AortaManager(QObject):
    """主动脉分析管理器。线程安全：analyze() 在工作线程中执行。"""

    # ---- 事件契约（接口文档第 5 节）----
    progress = pyqtSignal(int, str)     # (百分比, 阶段描述)
    finished = pyqtSignal(dict)         # 载荷结构见接口文档第 4 节
    error = pyqtSignal(str)

    # ---- 触发条件（接口文档第 2 节）----
    PLAIN_SCAN_KEYWORDS = ('平扫', 'NC', 'non-contrast', 'noncontrast', 'plain')

    def __init__(self, config_path):
        super().__init__()
        cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))

        # 显式读取配置，缺失立即报错（拒绝静默默认）
        self.aorta_package_dir = Path(cfg['aorta_package_dir'])   # AortaNCCT 目录
        self.weights_root = Path(cfg['weights_root'])             # AortaNCCT/weights
        self.device = cfg['device']                               # 'cpu' 或 'cuda'
        self.positive_threshold = float(cfg['positive_threshold'])  # P(A)+P(B) 阳性阈值
        self.torch_num_threads = int(cfg['torch_num_threads'])      # 并行资源约定：≤2
        self.fg_threshold = float(cfg['fg_threshold'])              # body mask 前景阈值(HU)
        self.crop_xy_fraction = float(cfg['crop_xy_fraction'])      # 裁剪：横向半径占体宽比例
        self.crop_z_fraction = float(cfg['crop_z_fraction'])        # 裁剪：纵向半径占体长比例

        # 路径合法性检查
        assert self.aorta_package_dir.is_dir(), \
            f"aorta_package_dir 不存在: {self.aorta_package_dir}"
        assert self.weights_root.is_dir(), \
            f"weights_root 不存在: {self.weights_root}"

        # 模型延迟加载（首次 analyze 时才加载，避免拖慢软件启动）
        self._model = None

    # ==================== 对外接口 ====================

    def analyze(self, image_array, spacing, metadata):
        """异步入口：在工作线程中执行分析，结果经信号返回。

        image_array: (Z, Y, X) float32 原始 HU
        spacing:     (z, y, x) mm
        metadata:    DICOM 元数据 dict（含 StudyInstanceUID 等，引擎只读）
        """
        t = threading.Thread(
            target=self._worker,
            args=(image_array, spacing, metadata),
            daemon=True,
            name='AortaWorker',
        )
        t.start()

    def should_trigger(self, body_part, series_description):
        """触发判断（接口文档第 2 节）：胸部 + 平扫才触发。"""
        if body_part != 'CHEST':
            return False
        desc = (series_description or '').lower()
        return any(kw in desc for kw in self.PLAIN_SCAN_KEYWORDS)

    # ==================== 内部实现 ====================

    def _worker(self, image_array, spacing, metadata):
        try:
            result = self._run_pipeline(image_array, spacing, metadata)
        except Exception as e:
            logging.error(f"[AortaManager] 分析失败: {e}", exc_info=True)
            self.error.emit(str(e))
            return
        self.finished.emit(result)

    def _run_pipeline(self, image_array, spacing, metadata):
        self.progress.emit(5, '主动脉分析：准备数据')

        image = np.ascontiguousarray(image_array, dtype=np.float32)
        if image.ndim != 3:
            raise ValueError(f"期望三维体积，得到 shape={image.shape}")

        # ---- 第一步裁剪（几何规则版，第二步由 253 替换）----
        self.progress.emit(15, '主动脉分析：定位主动脉区域')
        crop, crop_mask = self._simple_aorta_crop(image)

        # ---- 与交接包 whole_input 等价预处理：128³ / (x+100)/500 / 掩膜外清零 ----
        self.progress.emit(35, '主动脉分析：重采样')
        x = self._to_model_input(crop, crop_mask)

        # ---- 分类推理 ----
        self.progress.emit(55, '主动脉分析：DenseNet121 推理中')
        model = self._ensure_model()
        probs = self._forward(model, x)  # [negative, A, B]

        p_neg, p_a, p_b = float(probs[0]), float(probs[1]), float(probs[2])
        detected = (p_a + p_b) >= self.positive_threshold
        predicted = ['negative', 'A', 'B'][int(np.argmax(probs))]

        self.progress.emit(90, '主动脉分析：整理结果')

        # ---- 输出契约（接口文档第 4 节；segmentation 第二步填充）----
        result = {
            'classification': {
                'negative': p_neg,
                'A': p_a,
                'B': p_b,
                'detected': bool(detected),
                'predicted': predicted,
            },
            'segmentation': {
                'available': False,
                'mask': None,
                'labels': {'aorta': 1},
                'stats': {},
            },
        }

        self.progress.emit(100, '主动脉分析：完成')
        logging.info(
            f"[AortaManager] 完成: study={metadata.get('StudyInstanceUID', '?')} "
            f"neg={p_neg:.3f} A={p_a:.3f} B={p_b:.3f} detected={detected}"
        )
        return result

    # ==================== 模型与预处理 ====================

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        import torch  # 延迟导入，避免非分析场景依赖 torch
        torch.set_num_threads(self.torch_num_threads)  # 并行资源约定

        if self.aorta_package_dir not in sys.path:
            sys.path.insert(0, str(self.aorta_package_dir))
        from aorta.models import build

        self.progress.emit(45, '主动脉分析：加载 DenseNet121 权重')
        model = build('NCCT_DenseNet121', weights=self.weights_root)
        model = model.to(torch.device(self.device))
        model.eval()

        self._model = model
        logging.info(f"[AortaManager] 模型加载完成, device={self.device}")
        return model

    def _forward(self, model, x):
        import torch
        with torch.no_grad():
            tensor = torch.from_numpy(x)[None].to(torch.device(self.device))
            logits = model(tensor)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.softmax(logits, dim=1)[0].float().cpu().numpy()
        return probs

    def _simple_aorta_crop(self, image):
        """几何规则裁剪（第一步的简化实现，第二步由 nnU-Net 253 替换）。

        思路：前景阈值得到 body → 主动脉位于体腔中央，
        取前景质心附近的一块作为"整段主动脉"近似区域。
        返回: (crop_image, crop_mask)，mask 为前景布尔裁剪结果(uint8 0/1)。
        """
        fg = image > self.fg_threshold
        if not fg.any():
            raise ValueError("前景为空，无法定位主动脉区域（检查 fg_threshold）")

        coords = np.argwhere(fg)
        z_c, y_c, x_c = coords.mean(axis=0).round().astype(int)
        z_sz, y_sz, x_sz = image.shape

        hz = max(1, int(z_sz * self.crop_z_fraction / 2))
        hy = max(1, int(y_sz * self.crop_xy_fraction / 2))
        hx = max(1, int(x_sz * self.crop_xy_fraction / 2))

        z0, z1 = max(0, z_c - hz), min(z_sz, z_c + hz)
        y0, y1 = max(0, y_c - hy), min(y_sz, y_c + hy)
        x0, x1 = max(0, x_c - hx), min(x_sz, x_c + hx)

        crop = image[z0:z1, y0:y1, x0:x1]
        crop_mask = fg[z0:z1, y0:y1, x0:x1].astype(np.uint8)
        return crop, crop_mask

    def _to_model_input(self, crop, crop_mask):
        """与交接包 aorta/predict.py 的 whole_input 等价：
        B 样条重采样到 128³，(x+100)/500 截断归一化，掩膜外清零。
        """
        import SimpleITK as sitk

        size = (128, 128, 128)
        img = sitk.GetImageFromArray(crop.astype(np.float32))
        msk = sitk.GetImageFromArray(crop_mask.astype(np.uint8))
        msk.CopyInformation(img)

        spacing_new = [n * s / 128 for n, s in
                       zip(img.GetSize()[::-1], img.GetSpacing()[::-1])]

        grid = sitk.Image(size, img.GetPixelID())
        grid.SetDirection(img.GetDirection())
        grid.SetOrigin(img.GetOrigin())
        grid.SetSpacing(spacing_new[::-1])

        identity = sitk.Transform()
        img_r = sitk.Resample(img, grid, identity, sitk.sitkBSpline)
        msk_r = sitk.Resample(msk, grid, identity, sitk.sitkNearestNeighbor)

        x = sitk.GetArrayFromImage(img_r).astype(np.float32)
        inside = sitk.GetArrayFromImage(msk_r) > 0.5
        if not inside.any():
            raise ValueError("裁剪区域重采样后掩膜为空")

        x = np.clip((x + 100) / 500, 0, 1) * inside
        return x[None].astype(np.float32)