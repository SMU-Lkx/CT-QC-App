# AppV4_Cloud/TemplateManager.py
"""
模板管理器：负责模板的CRUD、验证、激活、测试
"""
import os, sys, shutil
import re
import yaml
import logging
from typing import Dict

logger = logging.getLogger('TemplateManager')

# ========== 常量 ==========
TEMPLATE_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_]+$')
VALID_PLACEHOLDERS = [
    "{hash_dir}", "{date_dir}", "{study_uid}", "{series_uid}",
    "{patient_id}", "{*}", "{**}"
]
VALID_FILE_EXTENSIONS = [".dcm", ".ima", ".img"]
VALID_DATA_SOURCE_MODES = ["scp", "local_watch"]
VALID_TRIGGERS = ["file"]
VALID_DICOM_LOCATIONS = ["direct", "recursive"]
VALID_STABILITY_METHODS = ["file_mtime"]
VALID_SCOPES = ["file", "directory"]
VALID_PRIORITIES = ["axial_first", "most_slices", "first_match"]

# 测试验证限制
MAX_TEST_STUDIES = 10
MAX_TEST_FILES_PER_STUDY = 300

# 必填字段路径
REQUIRED_FIELDS = [
    "meta.name",
    "meta.description",
    "data_source.mode",
    "study_detection.trigger",
    "study_detection.file_extensions",
    "study_detection.pattern",
    "study_detection.dicom_location",
    "stability_check.method",
    "stability_check.interval_seconds",
    "stability_check.max_wait_seconds",
    "data_processing.series_filter.keywords",
    "data_processing.series_filter.min_slice_count",
    "data_processing.selection_strategy.priority",
    "scan_dir",
]

# 字段类型枚举
FIELD_ENUMS = {
    "data_source.mode": VALID_DATA_SOURCE_MODES,
    "study_detection.trigger": VALID_TRIGGERS,
    "study_detection.dicom_location": VALID_DICOM_LOCATIONS,
    "stability_check.method": VALID_STABILITY_METHODS,
    "stability_check.scope": VALID_SCOPES,
    "data_processing.selection_strategy.priority": VALID_PRIORITIES,
}

# 取值范围
FIELD_RANGES = {
    "stability_check.interval_seconds": (1, 300),
    "stability_check.max_wait_seconds": (5, 600),
    "data_processing.series_filter.min_slice_count": (1, 1000),
}


class TemplateValidationError(Exception):
    """模板验证异常"""
    pass


class TemplateManager:
    """模板管理器"""
    def __init__(self):
        self.config_dir = os.path.join(os.getenv('APPDATA'), 'CTQualityControlApp')
        self.index_path = os.path.join(self.config_dir, 'templates.yaml')
        self.active_template = None
        self.active_template_path = None  # [新增] 当前激活模板的文件路径

    # ========== 加载与保存 ==========
    @staticmethod
    def _get_builtin_template_dir() -> str:
        """获取内置模板目录：指向项目/打包根目录下的 templates/"""
        try:
            base = sys._MEIPASS  # 打包环境
        except AttributeError:
            # 开发环境：从 TemplateManager.py 向上两级到项目根目录
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, 'templates')

    def load(self) -> bool:
        """加载模板：优先读外部文件，无索引则首次初始化"""
        try:
            if os.path.exists(self.index_path):
                return self._load_index()

            # 首次启动：从内置模板初始化
            logger.info("[TemplateManager] 首次启动，初始化默认模板...")
            self._init_default_template()
            return True

        except Exception as e:
            logger.error(f"[TemplateManager] 加载失败: {e}")
            raise TemplateValidationError(f"加载模板失败: {e}")

    def _load_index(self) -> bool:
        """从索引文件加载，直接读外部模板文件"""
        try:
            with open(self.index_path, 'r', encoding='utf-8') as f:
                index = yaml.safe_load(f) or {}

            # 兼容旧格式：如果有内联 templates，忽略并提示
            if "templates" in index and isinstance(index["templates"], dict):
                logger.warning("[TemplateManager] 检测到旧格式索引，将重新初始化")
                self._init_default_template()
                return True

            # 新格式：读 active_template_path
            template_path = index.get('active_template_path')
            if not template_path or not os.path.exists(template_path):
                logger.error(f"[TemplateManager] 模板文件不存在: {template_path}")
                raise TemplateValidationError("模板文件丢失，请重新选择")

            with open(template_path, 'r', encoding='utf-8') as f:
                self.active_template = yaml.safe_load(f)

            self.active_template_path = template_path
            logger.info(f"[TemplateManager] 加载模板: {template_path}")
            return True

        except Exception as e:
            logger.error(f"[TemplateManager] 加载索引失败: {e}")
            raise

    def _init_default_template(self):
        """首次启动：拷贝内置钱排模板到用户目录，创建索引"""
        builtin_dir = self._get_builtin_template_dir()
        default_src = os.path.join(builtin_dir, 'ZhengLong.yaml')

        # 如果内置模板不存在，创建空索引让用户手动选择
        if not os.path.exists(default_src):
            logger.warning("[TemplateManager] 内置默认模板不存在")
            self._save_index(None)
            raise TemplateValidationError("未找到默认模板，请手动选择模板文件")

        # 拷贝到用户目录

        default_dst = os.path.join(self.config_dir, 'ZhengLong.yaml')
        shutil.copy2(default_src, default_dst)

        # 创建索引指向该文件
        self.active_template_path = default_dst
        with open(default_dst, 'r', encoding='utf-8') as f:
            self.active_template = yaml.safe_load(f)

        self._save_index(default_dst)
        logger.info(f"[TemplateManager] 已初始化默认模板: {default_dst}")

    def _save_index(self, template_path: str):
        """保存索引文件（纯指针）"""
        index = {
            "version": "2.0",
            "active_template_path": template_path
        }
        os.makedirs(self.config_dir, exist_ok=True)
        with open(self.index_path, 'w', encoding='utf-8') as f:
            yaml.dump(index, f, allow_unicode=True)
        logger.info(f"[TemplateManager] 索引已保存: {template_path}")

    # ========== 激活管理 ==========
    def get_active_template(self) -> Dict:
        """获取当前激活模板"""
        if self.active_template is None:
            raise TemplateValidationError("当前没有激活的模板，请选择模板文件")
        return self.active_template

    def set_active_template(self, template_path: str) -> bool:
        """切换激活模板：直接指定文件路径"""
        if not os.path.exists(template_path):
            raise TemplateValidationError(f"模板文件不存在: {template_path}")

        with open(template_path, 'r', encoding='utf-8') as f:
            self.active_template = yaml.safe_load(f)

        self.active_template_path = template_path
        self._save_index(template_path)
        logger.info(f"[TemplateManager] 激活模板已切换: {template_path}")
        return True


    # ========== 工具方法 ==========
    @staticmethod
    def _get_nested_value(data: Dict, path: str):
        """获取嵌套字典值，支持点号路径如 'meta.name'"""
        keys = path.split('.')
        current = data
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return None
        return current

    @staticmethod
    def _deep_update(base: Dict, override: Dict):
        """深度更新字典"""
        for key, value in override.items():
            if isinstance(value, dict) and key in base and isinstance(base[key], dict):
                TemplateManager._deep_update(base[key], value)
            else:
                base[key] = value


# ========== 快捷函数 ==========
def get_template_manager() -> TemplateManager:
    """获取已加载的TemplateManager单例"""
    tm = TemplateManager()
    tm.load()
    return tm