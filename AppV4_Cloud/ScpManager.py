# AppV4_Cloud/ScpManager.py
import hashlib
import pathlib
import threading
import time
from typing import Optional, Callable
from pynetdicom import AE, evt
from pynetdicom.sop_class import CTImageStorage
from pydicom.filewriter import dcmwrite
import logging  # 会用到的


# ==== 可配置的DICOM SCP服务器 ====
class DicomSCPServer:
    def __init__(self,
                 ae_title: str = 'CONQUESTSRV1',
                 port: int = 5678,
                 storage_root: str = r'C:\Users',
                 on_file_stored: Optional[Callable] = None):
        """
        初始化SCP服务器，负责数据的接收和存储。
        Args:
            ae_title: AE Title 应用实体标题
            port: 监听端口
            storage_root: 存储所接收DICOM文件存储根目录
            on_file_stored: 文件存储后的回调函数
        """
        self.ae_title = ae_title.encode() if isinstance(ae_title, str) else ae_title
        self.port = port
        self.storage_root = pathlib.Path(storage_root) if storage_root else None
        self.on_file_stored = on_file_stored
        self.server = None
        self.running = False
        self.logger = logging.getLogger('ScpServer')

    @staticmethod
    def conquest_name(ds):
        """生成 Conquest 兼容的目录和文件名"""
        # 优先使用StudyDate，如果没有则使用当前日期
        study_date = ds.get('StudyDate', '')
        if not study_date or len(study_date) < 6:
            study_date = time.strftime('%Y%m%d')

        yyyymm = study_date[:6]
        hash_int = int(hashlib.md5(yyyymm.encode()).hexdigest(), 16) % 1000000
        hash_dir = f'{hash_int:06d}'

        # 使用SOP Instance UID作为文件名，保持唯一性
        sop_uid = ds.SOPInstanceUID
        # 清理SOP UID中的特殊字符，确保文件名安全
        safe_sop = sop_uid.replace('.', '_')
        fname = f'{safe_sop}.dcm'

        return hash_dir, fname

    def handle_store(self, event):
        """最简单的DICOM存储处理"""
        try:
            # 获取数据集
            ds = event.dataset
            ds.file_meta = event.file_meta

            # 生成存储路径
            hash_dir, fname = self.conquest_name(ds)
            target_dir = self.storage_root / hash_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_dir / fname

            # 保存文件
            # dcmwrite(str(target_file), ds, write_like_original=False)
            dcmwrite(str(target_file), ds, enforce_file_format=True)

            # 回调
            if self.on_file_stored:
                metadata = {
                    'patient_id': getattr(ds, 'PatientID', 'Unknown'),
                    'patient_name': str(getattr(ds, 'PatientName', 'Unknown')),
                    'study_uid': getattr(ds, 'StudyInstanceUID', ''),
                    'series_uid': getattr(ds, 'SeriesInstanceUID', ''),
                    'file_path': str(target_file),
                    'series_number': getattr(ds, 'SeriesNumber', 0),
                    'instance_number': getattr(ds, 'InstanceNumber', 0),
                    'modality': getattr(ds, 'Modality', 'CT')
                }
                self.on_file_stored(str(target_file))

            # self.logger.info(f'DICOM存储成功: {target_file}')
            # self.logger.info(f'  StudyUID: {getattr(ds, "StudyInstanceUID", "N/A")}')
            # self.logger.info(f'  SeriesUID: {getattr(ds, "SeriesInstanceUID", "N/A")}')

            return 0x0000  # Success

        except Exception as e:
            self.logger.error(f'存储DICOM失败: {e}', exc_info=True)
            return 0xC001  # 存储失败

    def start(self):
        """启动SCP服务器"""
        if self.running:
            self.logger.warning('SCP服务器已在运行')
            return

        try:
            # 设置pynetdicom日志级别
            for logger_name in ['pynetdicom', 'pynetdicom.acse', 'pynetdicom.dimse']:
                logging.getLogger(logger_name).setLevel(logging.WARNING)

            self.ae = AE(self.ae_title)

            self.logger.info(f"[ScpManager-start] AE Title: {self.ae_title}, Port: {self.port}")

            # 只添加必要的传输语法，避免冲突
            transfer_syntaxes = [
                '1.2.840.10008.1.2',  # Implicit VR Little Endian
                '1.2.840.10008.1.2.1',  # Explicit VR Little Endian
                '1.2.840.10008.1.2.2',  # Explicit VR Big Endian
                '1.2.840.10008.1.2.4.70',  # JPEG Lossless
            ]

            self.ae.add_supported_context(CTImageStorage, ['1.2.840.10008.1.2.4.57'])
            self.logger.info(f"[ScpManager-start] 支持的传输语法: {transfer_syntaxes}")

            # 为每个传输语法添加单独的上下文
            for ts in transfer_syntaxes:
                if ts != '1.2.840.10008.1.2.4.57':  # 避免重复添加
                    try:
                        self.ae.add_supported_context(CTImageStorage, [ts])
                        # self.logger.debug(f"[ScpManager-start] 添加传输语法: {ts}")
                    except Exception as e:
                        self.logger.warning(f"[ScpManager-start] 添加传输语法 {ts} 失败: {e}")

            handlers = [(evt.EVT_C_STORE, self.handle_store)]

            self.logger.info(f'[ScpManager-start] 启动DICOM SCP服务器: {self.ae_title.decode()} 端口: {self.port}')
            if self.storage_root:
                self.logger.info(f'[ScpManager-start] 存储目录: {self.storage_root}')

            # 在单独的线程中启动服务器
            def run_server():
                self.server = self.ae.start_server(
                    ('0.0.0.0', self.port),
                    evt_handlers=handlers,
                    block=True
                )

            self.thread = threading.Thread(target=run_server, daemon=True)
            self.thread.start()
            self.running = True
            self.logger.info('[ScpManager-start] DICOM SCP服务器已启动')

        except Exception as e:
            self.logger.error(f'[ScpManager-start] 启动SCP服务器失败: {e}')
            self.running = False

    def stop(self):
        """停止SCP服务器"""
        if self.server:
            self.server.shutdown()
            self.running = False
            self.logger.info('[ScpManager-stop] DICOM SCP服务器已停止')

    def is_running(self):
        """检查服务器是否在运行"""
        return self.running


class SCPManager:
    """DICOM SCP管理器"""

    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.scp_server = None
        self.logger = logging.getLogger('SCPManager')

    def init_scp_server(self):
        """初始化SCP服务器"""
        try:
            template = getattr(self, '_template', None)
            if template is None:
                self.logger.warning('[SCPManager] 未找到分院模板，拒绝启动SCP服务器')
                return

            mode = template.get('data_source', {}).get('mode', 'local_watch')
            if mode != 'scp':
                self.logger.info(f'[SCPManager] 当前数据源模式为 {mode}，不启动SCP服务器')
                return

            scp_config = template.get("data_source", {}).get("scp_config", {})
            storage_dir = template.get("scan_dir", "/")
            ae_title = scp_config.get('ae_title', 'CONQUESTSRV1')
            port = int(scp_config.get('port', 5678))

            if storage_dir == '/':
                self.logger.warning('[SCPManager-init_scp_server] 未设置SCP存储目录，SCP功能将禁用')
                return

            # 创建SCP服务器实例
            self.scp_server = DicomSCPServer(
                ae_title=ae_title,
                port=port,
                storage_root=storage_dir,
                on_file_stored=self.on_file_stored
            )

            # 启动SCP服务器
            self.scp_server.start()

            self.logger.info(f'[SCPManager-init_scp_server] SCP服务器已启动: {ae_title}:{port} 存储目录: {storage_dir}')

        except Exception as e:
            self.logger.error(f'[SCPManager-init_scp_server] 初始化SCP服务器失败: {e}')

    def on_file_stored(self, file_path: str):
        """文件存储后的回调"""
        pass
        # self.logger.debug(f'文件已存储到监控目录: {file_path}')
        # 注意：不要在这里触发复杂的处理逻辑，让SeriesWatcher来负责检测

    def stop(self):
        """停止SCP服务器"""
        if self.scp_server:
            self.scp_server.stop()
            self.logger.info('[SCPManager-stop] SCP服务器已停止')

    def is_running(self):
        """检查服务器是否在运行"""
        return self.scp_server and self.scp_server.is_running()

    def restart(self, new_config=None):
        """重启SCP服务器"""
        self.stop()

        if new_config:
            self.config_manager.update_scp_config(
                new_config['enabled'],
                new_config['ae_title'],
                new_config['port'],
                self.config_manager.get_scan_dir()  # 始终使用监控目录
            )

        self.init_scp_server()
