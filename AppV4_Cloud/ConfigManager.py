# AppV4_Cloud/ConfigManager.py
import os, json
import configparser
import chardet
import logging


class ConfigManager:
    """配置管理器"""
    def __init__(self):
        self.config_dir = os.path.join(os.getenv('APPDATA'), 'CTQualityControlApp')
        self.config_path = os.path.join(self.config_dir, 'config.ini')
        self.config = configparser.ConfigParser()

    def load_config(self):
        """加载配置文件"""
        os.makedirs(self.config_dir, exist_ok=True)

        if not os.path.exists(self.config_path):
            self._create_default_config()
            return self.config

        # 检测文件编码并读取
        with open(self.config_path, 'rb') as f:
            raw = f.read()

        detect_result = chardet.detect(raw) or {}
        encoding = detect_result.get('encoding') or 'utf-8'

        # 简体中文环境编码处理
        if encoding and encoding.lower() not in {'gbk', 'gb2312', 'gb18030'}:
            try:
                _ = raw.decode('gb18030')
                encoding = 'gb18030'
            except UnicodeDecodeError:
                pass

        text = raw.decode(encoding, errors='ignore')
        self.config.read_string(text)

        # 确保有必要的配置节
        self._ensure_config_sections()

        return self.config

    def _create_default_config(self):
        """创建默认配置"""
        self.config['Settings'] = {
            'scan_dir': r'/',
            'log_level': 'INFO',
            'max_log_files': '2100',
            'stable_seconds': '6',
            'branch_name': '信宜分院',    # [新增] 分院名称
        }
        self.config['DICOM_SCP'] = {
            'enabled': 'true',
            'ae_title': 'CONQUESTSRV1',
            'port': '5678',
        }

        self.config['Keywords'] = {
            # 这里是空的，我们会在下面用JSON字符串存储复杂结构
        }

        # 设置默认关键字规则（JSON格式）
        default_keywords = {
            "SeriesDescription": {"include": ["stnd", "standard", "axial", "胸部"],
                                  "exclude": ["spine", "abdomen", "localizer"]},
            "StudyDescription":  {"include": [],
                                  "exclude": ["abdomen"]},
            "ProtocolName":      {"include": [],
                                  "exclude": []},
            "BodyPartExamined":  {"include": ["HEAD", "CHEST"],
                                  "exclude": []},
        }
        # 将关键字规则存储为JSON字符串
        self.config['Keywords']['rules'] = json.dumps(default_keywords, ensure_ascii=False)

        self.save_config()

    def get_keyword_rules(self):
        """获取关键字规则"""
        if 'Keywords' not in self.config:
            return self.get_default_keyword_rules()

        try:
            rules_json = self.config['Keywords'].get('rules', '')
            if rules_json:
                return json.loads(rules_json)
        except (json.JSONDecodeError, KeyError):
            pass

        # 如果获取失败，返回默认规则
        return self.get_default_keyword_rules()

    @staticmethod
    def get_default_keyword_rules():
        """获取默认关键字规则"""
        return {
            "SeriesDescription": {
                "include": ["stnd", "standard", "axial", "chest", "lung", "head", "brain"],
                "exclude": ["spine", "abdomen", "localizer", "scout", "topo", "reference"]
            },
            "StudyDescription": {
                "include": [],
                "exclude": ["abdomen", "spine"]
            },
            "ProtocolName": {
                "include": ["CHEST", "LUNG", "HEAD", "BRAIN"],
                "exclude": ["LOCALIZER", "SCOUT", "REF"]
            },
            "BodyPartExamined": {
                "include": ["CHEST", "LUNG", "HEAD", "BRAIN"],
                "exclude": []
            }
        }

    def get_device_id(self):
        return self.config.get('Settings', 'device_id', fallback='UNKNOWN')

    def get_branch_name(self):
        """获取分院名称"""
        return self.config.get('Settings', 'branch_name', fallback='UNKNOWN')

    def set_keyword_rules(self, rules):
        """设置关键字规则"""
        if 'Keywords' not in self.config:
            self.config['Keywords'] = {}

        # 将规则转换为JSON字符串
        self.config['Keywords']['rules'] = json.dumps(rules, ensure_ascii=False)
        self.save_config()

    def _ensure_config_sections(self):
        """确保配置文件中存在必要的配置节"""
        if 'Settings' not in self.config:
            self.config['Settings'] = {}

        settings_defaults = {
            'scan_dir': r'/',
            'log_level': 'INFO',
            'max_log_files': '2100',
            'stable_seconds': '6',
            'silent_mode': 'false',  # [新增]
        }

        for key, value in settings_defaults.items():
            if key not in self.config['Settings']:
                self.config['Settings'][key] = value

        if 'DICOM_SCP' not in self.config:
            self.config['DICOM_SCP'] = {}

        scp_defaults = {
            'enabled': 'true',
            'ae_title': 'CONQUESTSRV1',
            'port': '5678',
        }

        for key, value in scp_defaults.items():
            if key not in self.config['DICOM_SCP']:
                self.config['DICOM_SCP'][key] = value

    def save_config(self):
        """保存配置到文件"""
        try:
            with open(self.config_path, 'w', encoding='utf-8') as configfile:
                self.config.write(configfile)
            logging.info(f"配置已保存到: {self.config_path}")
        except Exception as e:
            logging.error(f"保存配置失败: {e}")

    def get_scan_dir(self):
        """获取扫描目录"""
        return self.config.get('Settings', 'scan_dir', fallback='/')

    def get_stable_seconds(self):
        """获取稳定时间"""
        return self.config.getint('Settings', 'stable_seconds', fallback=5)

    def get_scp_config(self):
        """获取SCP配置"""
        return {
            'enabled': self.config.getboolean('DICOM_SCP', 'enabled', fallback=True),
            'ae_title': self.config.get('DICOM_SCP', 'ae_title', fallback='CONQUESTSRV1'),
            'port': self.config.getint('DICOM_SCP', 'port', fallback=5678),
        }

    def update_scan_dir(self, scan_dir):
        """更新扫描目录"""
        self.config.set('Settings', 'scan_dir', scan_dir)
        self.save_config()

    def update_stable_seconds(self, stable_seconds):
        """更新稳定时间"""
        self.config.set('Settings', 'stable_seconds', str(stable_seconds))
        self.save_config()

    def update_scp_config(self, enabled, ae_title, port):
        """更新SCP配置"""
        self.config.set('DICOM_SCP', 'enabled', str(enabled).lower())
        self.config.set('DICOM_SCP', 'ae_title', ae_title)
        self.config.set('DICOM_SCP', 'port', str(port))
        self.save_config()

    def get_silent_mode(self) -> bool:
        """获取静默模式设置"""
        try:
            return self.config.getboolean('Settings', 'silent_mode', fallback=False)
        except Exception:
            return False

    def set_silent_mode(self, enabled: bool):
        """设置静默模式"""
        if not self.config.has_section('Settings'):
            self.config.add_section('Settings')
        self.config.set('Settings', 'silent_mode', str(enabled).lower())
        self.save_config()
