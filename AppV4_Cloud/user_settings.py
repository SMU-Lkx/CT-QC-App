# AppV4_Cloud/user_settings.py
"""
全局唯一纳排规则引擎
规则文件：程序根目录
格式：
{
  "SeriesDescription": {"include":["axial","stnd"], "exclude":["spine","abdomen"]},
  "ProtocolName":      {"include":[],"exclude":[]},
  ...
}
"""
import re
from PyQt5.QtWidgets import *


class KeywordEngine:
    """关键字规则引擎"""

    def __init__(self, config_manager=None):
        """
        初始化引擎

        Args:
            config_manager: ConfigManager实例
        """
        self.config_manager = config_manager
        self._cache = {}
        self._load()

    def _load(self):
        """从配置管理器加载规则"""
        if self.config_manager:
            self._cache = self.config_manager.get_keyword_rules()
        else:
            self._cache = self.get_default_rules()

    def _save(self):
        """通过配置管理器保存规则"""
        if self.config_manager:
            self.config_manager.set_keyword_rules(self._cache)

    @staticmethod
    def get_default_rules():
        """获取默认规则"""
        return {
            "SeriesDescription": {
                "include": ["stnd", "standard", "axial", "chest", "lung", "head", "brain"],
                "exclude": ["spine", "abdomen", "localizer", "scout", "topo", "reference",
                            "腰椎", "颈椎", "胸椎", "腹部", "骨盆", "lspine", "cspine", "tspine", "pelvis"]
            },
            "StudyDescription": {
                "include": [],
                "exclude": ["abdomen", "spine", "腰椎", "颈椎", "胸椎", "腹部", "骨盆"]
            },
            "ProtocolName": {
                "include": ["CHEST", "LUNG", "HEAD", "BRAIN"],
                "exclude": ["LOCALIZER", "SCOUT", "REF", "腰椎", "颈椎", "胸椎", "腹部"]
            },
            "BodyPartExamined": {
                "include": ["CHEST", "LUNG", "HEAD", "BRAIN"],
                "exclude": ["LSPINE", "CSPINE", "TSPINE", "PELVIS", "ABDOMEN"]
            }
        }
    def get_rules(self):
        """获取当前规则"""
        return self._cache.copy()

    def set_rules(self, rules):
        """设置新规则"""
        self._cache = rules
        self._save()

    def match(self, meta: dict) -> (bool, str):
        """
        使用规则匹配元数据

        Args:
            meta: 包含DICOM标签的字典

        Returns:
            (匹配结果, 原因说明)
        """
        if not self._cache:  # 空规则 → 全放行
            return True, "无规则配置"

        def _hit(txt: str, klist):
            txt = txt.lower()
            for k in klist:
                if re.search(rf'\b{re.escape(k.lower())}\b', txt):
                    return k  # 返回命中的关键字
            return None

        for tag, rule in self._cache.items():
            val = str(meta.get(tag, ''))

            # 1. 先检查 exclude
            if rule.get('exclude'):
                hit_kw = _hit(val, rule['exclude'])
                if hit_kw:
                    return False, f"{tag} 命中排除关键字 '{hit_kw}'"

            # 2. 再检查 include
            if rule.get('include'):
                hit_kw = _hit(val, rule['include'])
                if hit_kw:
                    return True, ""  # 只要命中一个 include 就放行

        # 3. 用户没配 include → 放行
        if not any(rule.get('include') for rule in self._cache.values()):
            return True, "未配置包含规则，默认放行"

        # 4. 配了 include 但一个都没命中 → 剔除
        return False, "未命中任何包含关键字"


# 全局引擎实例
_keyword_engine = None


def get_keyword_engine(config_manager=None):
    """获取全局关键字引擎（单例模式）"""
    global _keyword_engine
    if _keyword_engine is None:
        _keyword_engine = KeywordEngine(config_manager)
    return _keyword_engine


def match_user_keywords(meta: dict, config_manager=None) -> (bool, str):
    """向后兼容的函数"""
    engine = get_keyword_engine(config_manager)
    return engine.match(meta)


class KeywordDialog(QDialog):
    """关键字设置弹窗"""
    def __init__(self, parent=None, config_manager=None):
        super().__init__(parent)
        self.engine = get_keyword_engine(config_manager)
        self.setup_ui()

    def setup_ui(self):
        """设置UI界面"""
        self.setWindowTitle("DICOM 关键字规则设置")
        self.resize(1000, 500)

        main_layout = QVBoxLayout(self)

        # 创建表格
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["DICOM 标签", "纳入关键字（;分隔）", "排除关键字（;分隔）"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked |
                                   QAbstractItemView.SelectedClicked)

        self.fill_table()

        # 按钮栏
        button_layout = QHBoxLayout()
        self.add_btn = QPushButton("新增行")
        self.del_btn = QPushButton("删除行")
        self.save_btn = QPushButton("保存")
        self.reset_btn = QPushButton("恢复默认")

        self.add_btn.clicked.connect(self.add_row)
        self.del_btn.clicked.connect(self.delete_row)
        self.save_btn.clicked.connect(self.save_settings)
        self.reset_btn.clicked.connect(self.reset_to_default)

        button_layout.addWidget(self.add_btn)
        button_layout.addWidget(self.del_btn)
        button_layout.addStretch()
        button_layout.addWidget(self.reset_btn)
        button_layout.addWidget(self.save_btn)

        # 添加到主布局
        main_layout.addWidget(self.table)
        main_layout.addLayout(button_layout)

    def fill_table(self):
        """填充表格数据"""
        self.table.setRowCount(0)
        rules = self.engine.get_rules()

        for tag, rule in rules.items():
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(tag))
            self.table.setItem(row, 1, QTableWidgetItem(";".join(rule["include"])))
            self.table.setItem(row, 2, QTableWidgetItem(";".join(rule["exclude"])))

    def add_row(self):
        """添加新行"""
        self.table.insertRow(self.table.rowCount())

    def delete_row(self):
        """删除选中行"""
        for idx in self.table.selectionModel().selectedRows():
            self.table.removeRow(idx.row())

    def save_settings(self):
        """保存设置"""
        new_rules = {}

        for row in range(self.table.rowCount()):
            tag = self.table.item(row, 0)
            if tag is None:
                continue

            tag_text = tag.text().strip()
            if not tag_text:
                continue

            # 获取包含关键字
            include_item = self.table.item(row, 1)
            include_text = include_item.text() if include_item else ""
            include_keywords = [k.strip() for k in include_text.split(";") if k.strip()]

            # 获取排除关键字
            exclude_item = self.table.item(row, 2)
            exclude_text = exclude_item.text() if exclude_item else ""
            exclude_keywords = [k.strip() for k in exclude_text.split(";") if k.strip()]

            new_rules[tag_text] = {
                "include": include_keywords,
                "exclude": exclude_keywords
            }

        # 保存到引擎
        self.engine.set_rules(new_rules)

        QMessageBox.information(self, "成功", "关键字设置已保存")
        self.accept()

    def reset_to_default(self):
        """恢复默认设置"""
        reply = QMessageBox.question(
            self, "确认",
            "确定要恢复默认关键字设置吗？当前设置将会丢失。",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.engine.set_rules(self.engine.get_default_rules())
            self.fill_table()
            QMessageBox.information(self, "成功", "已恢复默认关键字设置")
