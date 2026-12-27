# AppV4_Cloud/ImgProcessor.py
"""
调用深度学习模型进行图像质控，给出预测结果。
"""
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------- 预导入 scipy 和 skimage，避免多线程循环导入 --------
import scipy
import scipy.spatial
import scipy.spatial.distance
from scipy.spatial.distance import euclidean  # 强制预导入
import skimage
from skimage import measure, filters, morphology

# 导入模型类
from Models.onnx_model import (
    Head_MisAreDet_Top, Head_MisAreDet_Bot,
    Head_MisAlgDet, Head_MotionDet,
    Chest_MisAlgDet, Chest_MotionBthDet
)
from Models.Chest_AreaDet import MisAreDet_Top as Chest_MisAreDet_Top
from Models.Chest_AreaDet import MisAreDet_Bot as Chest_MisAreDet_Bot
from Models.MetalDet import MetalDet
import traceback, logging, os, time
import numpy as np
import queue  # 新增：用于线程间数据传递


def safe_pred(model, data, task_name):
    """安全调用模型，返回结果或统一错误结果。"""
    try:
        return model.pred(data)
    except Exception as e:
        logging.error(f"[{task_name}] 模型推理失败: {e}")
        logging.error(traceback.format_exc())
        return {"status": "FAIL", "code": "MODEL_ERROR", "label": "模型错误", "confidence": 0.0}


# -------- 颅脑CT质控模型处理线程 --------


class HEAD_ModelProcessThread(QThread):
    update_progress = pyqtSignal(int)  # 更新进度条信号
    pred_finished = pyqtSignal(dict, int)  # 模型预测完成信号 (results, inference_time_ms)
    misare_mid_finished = pyqtSignal(dict)  # 漏扫检测完成信号
    misalg_finished = pyqtSignal(dict)  # 摆位不正检测完成信号
    asy_finished = pyqtSignal(dict)  # 金属伪影检测完成信号
    motart_finished = pyqtSignal(dict)  # 运动伪影检测完成信号

    def __init__(self):
        super().__init__()
        # 载入模型（在主线程初始化，但实际推理在子线程）
        logging.info("正在加载模型...")
        self.MisAre_Top_model = Head_MisAreDet_Top()
        self.MisAre_Bot_model = Head_MisAreDet_Bot()
        self.MisAlg_model = Head_MisAlgDet()
        self.MotArt_model = Head_MotionDet()
        self.Metal_model = MetalDet()
        logging.info("颅脑模型加载完成")

        # 新增：任务队列，用于主线程向工作线程传递数据
        self._task_queue = queue.Queue(maxsize=1)
        self._is_running = True

    def pred(self, data):
        try:
            self._task_queue.get_nowait()
        except queue.Empty:
            pass
        self._task_queue.put(data)
        if not self.isRunning():
            self._is_running = True  # [新增] 防止 stop() 后重启线程立即退出
            self.start()

    def run(self):
        """
        QThread 的工作线程入口。所有信号从此线程发射，确保线程安全。
        """
        while self._is_running:
            try:
                # 阻塞等待任务，超时1秒以便检查退出标志
                data = self._task_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            self._do_inference(data)

    def _do_inference(self, data):
        """
        实际的推理逻辑，在工作线程中执行
        """
        inference_start = time.time()
        logging.info(f"[ImgProcessor-pred] ====== HEAD 开始推理 ======")
        logging.info(
            f"[ImgProcessor-pred] 输入数据: shape={data.shape}, dtype={data.dtype}, range=[{data.min():.1f}, {data.max():.1f}]")

        try:
            with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as executor:
                tasks = {
                    'HEAD_MissArea_Top': executor.submit(safe_pred, self.MisAre_Top_model, data, 'HEAD_MissArea_Top'),
                    'HEAD_MissArea_Bot': executor.submit(safe_pred, self.MisAre_Bot_model, data, 'HEAD_MissArea_Bot'),
                    'HEAD_MissAlign': executor.submit(safe_pred, self.MisAlg_model, data, 'HEAD_MissAlign'),
                    'HEAD_MotionArti': executor.submit(safe_pred, self.MotArt_model, data, 'HEAD_MotionArti'),
                    'MetalArti': executor.submit(safe_pred, self.Metal_model, data, 'MetalArti'),
                }

                # 从工作线程发射进度信号（安全，因为信号机制本身线程安全）
                self.update_progress.emit(10)
                results = {}
                completed = 0
                total = len(tasks)

                for future in as_completed(tasks.values()):
                    key = next(k for k, v in tasks.items() if v == future)
                    try:
                        result = future.result(timeout=300)
                        results[key] = result
                        completed += 1
                        progress = 10 + int(completed * 80 / total)
                        self.update_progress.emit(progress)
                        logging.info(
                            f"[ImgProcessor-pred] 任务 {key} 完成: {result.get('status', 'UNKNOWN')} - {result.get('label', '未知')}")
                    except Exception as e:
                        logging.error(f"[ImgProcessor-pred] 任务 {key} 失败: {str(e)}")
                        results[key] = {"status": "FAIL", "code": "MODEL_ERROR", "label": "模型错误", "confidence": 0.0}
                inference_time_ms = int((time.time() - inference_start) * 1000)
                logging.info(f'[ImgProcessor-pred] HEAD 推理完成，耗时: {inference_time_ms}ms')
                logging.info(
                    f"[ImgProcessor-pred] 结果摘要: { { k: v.get('label', '未知') for k, v in results.items() } }")

                # 关键：从工作线程发射完成信号
                # 使用 QueuedConnection 确保槽函数在主线程事件循环中执行
                self.pred_finished.emit(results, inference_time_ms)

        except Exception as e:
            error_details = traceback.format_exc()
            logging.error(f"[ImgProcessor-pred] HEAD 外层异常: {e}")
            logging.error(f"[ImgProcessor-pred] 堆栈:\n{error_details}")
            partial_results = {key: {"status": "FAIL", "code": "MODEL_ERROR", "label": "模型错误", "confidence": 0.0}
                               for key in
                               ['HEAD_MissArea_Top', 'HEAD_MissArea_Bot', 'HEAD_MissAlign', 'HEAD_MotionArti',
                                'MetalArti']}
            self.pred_finished.emit(partial_results, 0)

        finally:
            self.update_progress.emit(100)

    def stop(self):
        """安全停止工作线程"""
        self._is_running = False
        self.wait(5000)  # 等待最多5秒

    @staticmethod
    def run_model(model_class, data):
        # 在子进程中重新加载模型
        model = model_class()
        return model.pred(data)


# -------- 胸部CT质控模型处理线程 --------


class CHEST_ModelProcessThread(QThread):
    update_progress = pyqtSignal(int)  # 更新进度条信号
    pred_finished = pyqtSignal(dict, int)  # 模型预测完成信号 (results, inference_time_ms)
    MisAre_Top_finished = pyqtSignal(dict)  # 漏扫肺顶检测完成信号
    MisAre_Bot_finished = pyqtSignal(dict)  # 漏扫胸底检测完成信号
    MisAlg_finished = pyqtSignal(dict)  # 摆位不正检测完成信号
    MotArt_Bth_finished = pyqtSignal(dict)  # 呼吸运动伪影检测完成信号
    MetArt_finished = pyqtSignal(dict)  # 金属伪影检测完成信号

    def __init__(self):
        super().__init__()
        # 载入模型
        logging.info("正在加载胸部模型...")
        self.MisAre_Top_model = Chest_MisAreDet_Top()
        self.MisAre_Bot_model = Chest_MisAreDet_Bot()
        self.MisAlg_model = Chest_MisAlgDet()
        self.MotArt_Bth_model = Chest_MotionBthDet()
        self.Metal_model = MetalDet()
        logging.info("胸部模型加载完成")

        # 新增：任务队列
        self._task_queue = queue.Queue(maxsize=1)
        self._is_running = True

    def pred(self, data):
        try:
            self._task_queue.get_nowait()
        except queue.Empty:
            pass
        self._task_queue.put(data)
        if not self.isRunning():
            self._is_running = True  # [新增] 防止 stop() 后重启线程立即退出
            self.start()

    def run(self):
        """
        QThread 的工作线程入口
        """
        while self._is_running:
            try:
                data = self._task_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            self._do_inference(data)

    def _do_inference(self, data):
        """
        实际的推理逻辑，在工作线程中执行
        """
        inference_start = time.time()
        logging.info(f"[ImgProcessor-pred] ====== CHEST 开始推理 ======")
        logging.info(
            f"[ImgProcessor-pred] 输入数据: shape={data.shape}, dtype={data.dtype}, range=[{data.min():.1f}, {data.max():.1f}]")

        try:
            with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as executor:
                tasks = {
                    'CHEST_MissArea_Top': executor.submit(safe_pred, self.MisAre_Top_model, data, 'CHEST_MissArea_Top'),
                    'CHEST_MissArea_Bot': executor.submit(safe_pred, self.MisAre_Bot_model, data, 'CHEST_MissArea_Bot'),
                    'CHEST_MissAlign': executor.submit(safe_pred, self.MisAlg_model, data, 'CHEST_MissAlign'),
                    'CHEST_MotionArti_Bth': executor.submit(safe_pred, self.MotArt_Bth_model, data,
                                                            'CHEST_MotionArti_Bth'),
                    'MetalArti': executor.submit(safe_pred, self.Metal_model, data, 'MetalArti'),
                }

                self.update_progress.emit(10)
                results = {}
                completed = 0
                total = len(tasks)

                for future in as_completed(tasks.values()):
                    key = next(k for k, v in tasks.items() if v == future)
                    try:
                        result = future.result(timeout=300)
                        results[key] = result
                        completed += 1
                        progress = 10 + int(completed * 80 / total)
                        self.update_progress.emit(progress)
                        logging.info(
                            f"[ImgProcessor-pred] 任务 {key} 完成: {result.get('status', 'UNKNOWN')} - {result.get('label', '未知')}")
                    except Exception as e:
                        logging.error(f"[ImgProcessor-pred] 任务 {key} 失败: {str(e)}")
                        results[key] = {"预测结果": "错误", "置信度": 0.0}

                inference_time_ms = int((time.time() - inference_start) * 1000)
                logging.info(f'[ImgProcessor-pred] CHEST 推理完成，耗时: {inference_time_ms}ms')
                logging.info(
                    f"[ImgProcessor-pred] 结果摘要: { { k: v.get('label', '未知') for k, v in results.items() } }")

                # 从工作线程发射完成信号
                self.pred_finished.emit(results, inference_time_ms)

        except Exception as e:
            error_details = traceback.format_exc()
            logging.error(f"[ImgProcessor-pred] CHEST 外层异常: {e}")
            logging.error(f"[ImgProcessor-pred] 堆栈:\n{error_details}")
            partial_results = {key: {"status": "FAIL", "code": "MODEL_ERROR", "label": "模型错误", "confidence": 0.0}
                               for key in
                               ['CHEST_MissArea_Top', 'CHEST_MissArea_Bot', 'CHEST_MissAlign', 'CHEST_MotionArti_Bth',
                                'MetalArti']}
            self.pred_finished.emit(partial_results, 0)

        finally:
            self.update_progress.emit(100)

    def stop(self):
        """安全停止工作线程"""
        self._is_running = False
        self.wait(5000)

    @staticmethod
    def run_model(model_class, data):
        # 在子进程中重新加载模型
        model = model_class()
        return model.pred(data)