# AppV4_Cloud/DataManager.py
"""
数据管理：负责图像数据、掩码、元数据的加载和更新
"""
import numpy as np
from pathlib import Path
from PyQt5.QtCore import QObject, pyqtSignal
import logging
from DcmProcessor import determine_body_part
from Transforms import AdjustWindowTransform
from collections import OrderedDict
logging.getLogger('SimpleITK').setLevel(logging.ERROR)  # 忽略层距不均一的报警


class DataManager(QObject):
    """单一数据源：管理所有图像、元数据、占位数据"""

    # 信号
    data_updated = pyqtSignal() # data, metadata等原始数据更新
    info_updated = pyqtSignal()  # 发射info_widget_data  患者信息/检查信息更新
    slice_data_updated = pyqtSignal(str, int)  # plane, idx切片更新
    mip_data_updated = pyqtSignal()  # mip_image MIP图像更新(mpr_view经此获取)

    window_level_updated = pyqtSignal(int, int)  # WW, WL 窗宽窗位更新
    pred_updated = pyqtSignal() # 模型预测结果更新
    overlays_updated = pyqtSignal()  # masks_2D, mask_3D, mip_image 掩码/MIP更新
    status_updated = pyqtSignal(str)  # 状态更新

    def __init__(self):
        super().__init__()
        self.data = None  # 唯一原始数据(in32位)
        self.metadata = {}  # 唯一元信息
        self.data_win = None # 进行了窗宽位变化后的展示数据

        # 预测结果-使用属性装饰器来确保数据一致性
        self._pred_results = {}

        # 覆盖层
        self.masks_2D = []
        self.mask_3D = None
        self.mip_image = None

        # 窗宽窗位
        self.WW = 0
        self.WL = 0
        self.Adjust_window = None

        # 缓存
        self._current_file_list = []
        self._current_study_dir = None
        self._current_study_uid = None
        self._current_slices_cache = {}  # 缓存当前切片数据
        self._current_mip_cache = None  # 缓存MIP数据

        # 状态管理
        self._has_valid_data = False
        self._is_placeholder = True

        # 占位数据
        self._placeholder_image = None
        self._init_placeholder_data()

        # InfoWidget数据
        self._info_widget_data = {
            'patient_info': {
                'PatientName': 'N/A',
                'PatientID': 'N/A',
                'StudyDate': 'N/A',
                'StudyTime': 'N/A'
            },
            'pred_results': {},
            'placeholder_table_data': self._get_placeholder_table_data(), # 表格占位数据
            'is_placeholder': True  # 标记是否为占位数据
        }

        self._current_slices_cache = OrderedDict()
        self._MAX_SLICE_CACHE = 200

    def _init_placeholder_data(self):
        """初始化占位数据"""
        # 创建512x512的空白占位图像
        self._placeholder_image = np.zeros((512, 512), dtype=np.uint8)
        logging.debug("[DataManager] 占位图像已初始化")

    @staticmethod
    def _get_placeholder_table_data():
        """生成占位表格数据"""
        return {
            'HEAD_MissArea_Top': {'pred_cls': 'N/A'},
            'HEAD_MissArea_Mid': {'pred_cls': 'N/A'},
            'HEAD_MissArea_Bot': {'pred_cls': 'N/A'},
            'HEAD_MissAlign': {'pred_cls': 'N/A'},
            'HEAD_MotionArti': {'pred_cls': 'N/A'},
            'CHEST_MissArea_Top': {'pred_cls': 'N/A'},
            'CHEST_MissArea_Bot': {'pred_cls': 'N/A'},
            'CHEST_MissAlign': {'pred_cls': 'N/A'},
            'CHEST_MotionArti_Bdy': {'pred_cls': 'N/A'},
            'CHEST_MotionArti_Bth': {'pred_cls': 'N/A'},
            'MetalArti': {'pred_cls': 'N/A'}
        }

    def get_slice_data(self, plane: str, idx: int) -> np.ndarray:
        """获取指定平面和索引的切片数据，如果没有有效数据，返回占位图像"""
        if not self.has_valid_data():
            logging.debug(f"[DataManager-get_slice_data] 无有效数据，返回占位图像，plane={plane}, idx={idx}")
            return self._placeholder_image

        if self.data_win is None:
            logging.warning(f"[DataManager-get_slice_data] data_win为空，返回占位图像")
            return self._placeholder_image

        # 检查缓存
        cache_key = (plane, idx)
        if cache_key in self._current_slices_cache:
            return self._current_slices_cache[cache_key]

        # 提取切片
        try:
            if plane == 'axi':
                slice_data = self.data_win[idx, :, :]
            elif plane == 'sag':
                slice_data = self.data_win[:, :, idx]
            elif plane == 'cor':
                slice_data = self.data_win[:, idx, :]
            elif plane == 'mip':
                # MIP视图特殊处理
                return self.get_mip_data()
            else:
                logging.warning(f"[DataManager-get_slice_data] 未知平面: {plane}")
                return self._placeholder_image

            # 缓存结果（LRU 策略）
            self._current_slices_cache[cache_key] = slice_data

            # 超出限制时移除最旧的
            if len(self._current_slices_cache) > self._MAX_SLICE_CACHE:
                self._current_slices_cache.popitem(last=False)

            return slice_data

        except Exception as e:
            logging.error(f"[DataManager-get_slice_data] 提取切片失败: {e}")
            return self._placeholder_image

    def clear_slice_cache(self):
        """清除切片缓存"""
        self._current_slices_cache.clear()

    def get_mip_data(self) -> np.ndarray:
        """获取MIP数据，如果没有则返回占位图像"""
        # 检查 self.mip_image
        if self.mip_image is not None and not isinstance(self.mip_image, (str, list)):
            return self.mip_image

        # 检查预测结果中是否有MIP
        for result in self.pred_results.values():
            if isinstance(result, dict) and 'MIP' in result:
                mip = result['MIP']
                # 跳过字符串和列表（历史记录中的占位符）
                if isinstance(mip, (str, list)):
                    continue
                self.mip_image = mip
                return self.mip_image

        # 返回占位图像
        logging.debug("[DataManager-get_mip_data] 无MIP数据，返回占位图像")
        return self._placeholder_image

    def has_valid_data(self) -> bool:
        """检查是否有有效数据"""
        return self._has_valid_data

    def set_dcm_data(self, *, image_data: np.ndarray, metadata: dict,
                   study_dir: str, study_uid: str, file_list: list):
        """直接设置已加载的DICOM数据（不再读取文件）"""
        try:
            # 更新数据
            self.data = image_data
            self.metadata = metadata
            self._current_file_list = file_list
            self._current_study_dir = Path(study_dir)
            self._current_study_uid = study_uid
            self._has_valid_data = True
            self._is_placeholder = False

            # 更新InfoWidget数据
            self.update_info_widget_data(
                patient_info={
                    'PatientName': metadata.get('PatientName', '未知'),
                    'PatientID': metadata.get('PatientID', '未知'),
                    'StudyDate': metadata.get('StudyDate', 'N/A'),
                    'StudyTime': metadata.get('StudyTime', 'N/A')
                },
                pred_results={},  # 初始化为空，由调用者后续设置
                placeholder_table_data={},
                is_placeholder=False
            )

            # 设置默认窗宽窗位并应用
            self.set_default_window_level()
            self.apply_window_level(emit_signal=True)

            # 清空之前的预测结果和缓存
            self.pred_results = {}
            self._current_slices_cache.clear()
            self._current_mip_cache = None

            # 发射信号
            self.data_updated.emit()
            self.status_updated.emit(f"数据加载成功: {image_data.shape}")

            logging.info(f"[DataManager.set_dicom_data] 数据设置成功: 类型={image_data.dtype}, 形状={image_data.shape}")
            return True

        except Exception as e:
            logging.error(f"[DataManager.set_dicom_data] 数据设置失败: {e}")
            self.status_updated.emit(f"数据设置失败: {str(e)}")
            return False

    def update_info_widget_data(self, patient_info=None, pred_results=None,
                                placeholder_table_data=None, is_placeholder=None):
        """更新InfoWidget数据"""
        if patient_info is not None:
            self._info_widget_data['patient_info'].update(patient_info)

        if pred_results is not None:
            self._info_widget_data['pred_results'] = pred_results

        if placeholder_table_data is not None:
            self._info_widget_data['placeholder_table_data'] = placeholder_table_data

        if is_placeholder is not None:
            self._info_widget_data['is_placeholder'] = is_placeholder

        # 发射更新信号
        self.info_updated.emit()

    def clear_info_widget_data(self):
        """清空InfoWidget数据（重置为占位状态）"""
        placeholder_data = self._get_placeholder_table_data()
        logging.debug(f"[DataManager-clear_info_widget_data] 生成占位数据，共{len(placeholder_data)}项")
        logging.debug(f"[DataManager-clear_info_widget_data] 占位数据keys: {list(placeholder_data.keys())}")

        self._info_widget_data = {
            'patient_info': {
                'PatientName': 'N/A',
                'PatientID': 'N/A',
                'StudyDate': 'N/A',
                'StudyTime': 'N/A'
            },
            'pred_results': {},
            'placeholder_table_data': placeholder_data,
            'is_placeholder': True
        }
        logging.debug(f"[DataManager-clear_info_widget_data] 发射info_data_updated信号")
        self.info_updated.emit()

    def get_info_widget_data(self):
        """获取InfoWidget数据"""
        return self._info_widget_data.copy()  # 返回副本

    def set_default_window_level(self, emit_signal=False):
        """根据扫描部位设置默认窗宽窗位"""
        if not self.metadata:
            self.WW, self.WL = 400, 40
            return

        body = determine_body_part(self.metadata)
        if body == 'HEAD':
            self.WW, self.WL = 100, 40
        elif body == 'CHEST':
            self.WW, self.WL = 1500, -600
        else:
            self.WW, self.WL = 400, 40

        # 默认不发射信号，由调用者决定
        if emit_signal:
            self.window_level_updated.emit(self.WW, self.WL)

    def apply_window_level(self, ww=None, wl=None, emit_signal=True):
        """应用窗宽窗位"""
        if ww is not None:
            self.WW = ww
        if wl is not None:
            self.WL = wl

        if self.data is None:
            return

        # 创建转换器
        self.Adjust_window = AdjustWindowTransform(
            window_width=self.WW,
            window_center=self.WL
        )

        # 应用窗宽窗位
        self.data_win = self.Adjust_window(image=self.data)['image']
        logging.debug(f"[DataManager-apply_window_level] data_win.shape={self.data_win.shape}")

        # 清除切片缓存（因为数据已更新）
        self.clear_slice_cache()

        # 发射更新信号
        if emit_signal:
            self.window_level_updated.emit(self.WW, self.WL)
            self.data_updated.emit()

    def _extract_overlays(self):
        """从预测结果中提取覆盖层数据"""
        # 清空旧的覆盖层
        self.masks_2D = []
        self.mask_3D = None
        self.mip_image = None

        if not self.pred_results:
            return

        # 胸部漏扫掩码
        if self.pred_results.get('CHEST_MissArea_Top', {}).get('mask') is not None:
            slice_idx = 0
            if self.data is not None:
                slice_idx = 0
            self.masks_2D.append({
                'mask': self.pred_results['CHEST_MissArea_Top']['mask'],
                'slice_idx': slice_idx,
                'color': [204, 0, 204, 128]
            })

        if self.pred_results.get('CHEST_MissArea_Bot', {}).get('mask') is not None:
            slice_idx = 0
            if self.data is not None:
                slice_idx = self.data.shape[0] - 1
            self.masks_2D.append({
                'mask': self.pred_results['CHEST_MissArea_Bot']['mask'],
                'slice_idx': slice_idx,
                'color': [0, 255, 0, 128]
            })

        # 金属掩码
        if self.pred_results.get('MetalArti', {}).get('mask_3D') is not None:
            self.mask_3D = self.pred_results['MetalArti']['mask_3D']

        # MIP图像 - 只接受numpy数组，跳过None或列表
        mip_candidate = None
        if self.pred_results.get('HEAD_MissAlign', {}).get('MIP') is not None:
            mip_candidate = self.pred_results['HEAD_MissAlign']['MIP']
        elif self.pred_results.get('CHEST_MissAlign', {}).get('MIP') is not None:
            mip_candidate = self.pred_results['CHEST_MissAlign']['MIP']

        if mip_candidate is not None and isinstance(mip_candidate, np.ndarray):
            self.mip_image = mip_candidate

    def get_initial_position(self, issue_key=None):
        """获取初始显示位置"""
        if self.data is None:
            return [0, 0, 0]

        z, y, x = self.data.shape

        if issue_key is None:
            return [z // 2, y // 2, x // 2]

        # 根据问题类型确定位置
        if issue_key == "HEAD_MotionArti":
            max_inst = self.pred_results.get('HEAD_MotionArti', {}).get('max_inst', z // 2)
            return [max_inst, y // 2, x // 2]
        elif issue_key == "CHEST_MissArea_Top":
            return [0, y // 2, x // 2]
        elif issue_key == "CHEST_MissArea_Bot":
            return [z - 1, y // 2, x // 2]
        elif issue_key == "CHEST_MotionArti_Bth":
            max_inst = self.pred_results.get('CHEST_MotionArti_Bth', {}).get('max_inst', z // 2)
            return [max_inst, y // 2, x // 2]
        elif issue_key == "MetalArti":
            centroid = self.pred_results.get('MetalArti', {}).get('centroid_vox')
            return centroid if centroid is not None else [z // 2, y // 2, x // 2]
        else:
            return [z // 2, y // 2, x // 2]

    def clear(self):
        """清除所有数据"""
        self.data = None
        self.data_win = None
        self.metadata = {}
        self.pred_results = {}
        self._current_file_list = []
        self._current_study_dir = None
        self._current_study_uid = None

        logging.info("数据管理器已清除")

    @property
    def pred_results(self):
        return self._pred_results

    @pred_results.setter    # 封装，确保数据、覆盖层保持同步。
    def pred_results(self, value):
        """设置预测结果时自动提取覆盖层数据"""
        # [修正] 安全比较，避免 numpy array 的 == 歧义
        if self._dict_equal(value, self._pred_results):
            logging.debug("[DataManager-pred_results] 预测结果未变化，跳过更新")
            return

        self._pred_results = value or {}

        logging.debug(f"[DataManager-pred_results] 设置pred_results: {list(self._pred_results.keys())}")

        # 立即提取覆盖层数据
        self._extract_overlays()

        # 更新InfoWidget数据（但不重置患者信息）
        self._info_widget_data['pred_results'] = self._pred_results
        self.info_updated.emit()

        # 发射预测结果更新信号
        self.pred_updated.emit()

        # 发射覆盖层更新信号
        logging.debug(f"[DataManager] 发射overlays_updated信号")
        self.overlays_updated.emit()

    @staticmethod
    def _dict_equal(a, b):
        """安全比较两个字典，支持 numpy array"""
        if a is b:
            return True
        if type(a) != type(b):
            return False
        if a is None or b is None:
            return a is b
        if not isinstance(a, dict):
            # 基本类型或 numpy array
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
            try:
                return a == b
            except ValueError:
                return False
        # 字典递归比较
        if set(a.keys()) != set(b.keys()):
            return False
        return all(DataManager._dict_equal(a[k], b[k]) for k in a)

    @property
    def current_file_list(self):
        return self._current_file_list

    @current_file_list.setter
    def current_file_list(self, value):
        self._current_file_list = value

    @property
    def current_study_dir(self):
        return self._current_study_dir

    @current_study_dir.setter
    def current_study_dir(self, value):
        self._current_study_dir = value

    @property
    def current_study_uid(self):
        return self._current_study_uid

    @current_study_uid.setter
    def current_study_uid(self, value):
        self._current_study_uid = value
        