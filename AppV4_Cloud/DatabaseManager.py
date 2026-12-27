# AppV4_Cloud/DatabaseManager.py
"""
质控数据库管理器
【数据存储说明】
本模块使用SQLite数据库存储CT质控相关的所有数据。
SQLite是一个本地文件型数据库，所有数据存储在一个.db文件中，
不需要安装额外软件，不需要联网，Python内置支持。
【存储的数据内容】
1. 质控病例明细（qc_cases表）：每例检查的详细信息
   - 患者标识信息（StudyUID等，用于关联PACS）
   - 检查时间和部位
   - 质控结果（JSON格式存储详细结果）
   - 文件路径（用于重新加载DICOM）
2. 云端同步缓存（pending_sync表）：病例上传失败时的待同步队列
【数据库文件位置】
Windows: C:\\Users\\[用户名]\\AppData\\Roaming\\CTQualityControlApp\\qc_database.db
"""
import json
import datetime
import os
from pathlib import Path
import numpy as np
import sqlite3
import logging
from typing import List, Dict, Optional, Tuple, Any


class DatabaseManager:
    """
    质控数据库管理器

    主要职责：
    - 创建和管理SQLite数据库文件
    - 保存每次质控的详细结果
    - 提供查询接口（单条查询、批量查询、统计查询）
    - 提供本地病例历史查询和筛选

    使用示例：
        db = DatabaseManager()

        # 保存质控结果
        db.save_case(metadata, results, dicom_path, file_list, "CHEST")

        # 查询历史
        cases = db.query_cases(start_date="2025-03-01", body_part="CHEST")

        # 获取本地统计
        stats = db.get_stats_summary(start_date="2025-03-01", end_date="2025-03-05")
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        初始化数据库管理器

        参数:
            db_path: 数据库文件路径，默认放在用户应用数据目录下

        【SQLite连接说明】
        sqlite3.connect() 会打开一个数据库文件。
        如果文件不存在，SQLite会自动创建一个新文件。
        如果文件已存在，则打开现有数据库。
        """
        # 设置数据库文件路径
        if db_path is None:
            # 默认路径：Windows用户目录下的AppData/Roaming/CTQualityControlApp/
            self.db_path = Path.home() / 'AppData' / 'Roaming' / 'CTQualityControlApp' / 'qc_database.db'
        else:
            self.db_path = Path(db_path)

        # 确保目录存在（mkdir创建目录，parents=True表示递归创建父目录，exist_ok=True表示目录已存在时不报错）
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # 获取日志记录器
        self.logger = logging.getLogger('DatabaseManager')

        # 初始化数据库表结构
        # 首次运行时会创建表，后续运行检查表是否存在，无需重复创建
        self._init_tables()

        self.logger.info(f"[DatabaseManager] 数据库初始化完成: {self.db_path}")

    def _init_tables(self):
        """
        初始化数据库表结构

        【SQLite表说明】
        数据库由多个表(table)组成，每个表类似Excel的一个工作表，有固定的列(column)。
        表使用SQL语句创建，定义每列的名称、数据类型和约束。

        【数据类型】
        INTEGER: 整数（如1, 2, 100）
        TEXT: 文本字符串（如"HEAD", "2025-03-05"）
        REAL: 浮点数（如3.14）
        BLOB: 二进制数据（如图像，本模块不使用）

        【约束说明】
        PRIMARY KEY: 主键，唯一标识每一行，自动递增
        UNIQUE: 该列的值不能重复
        NOT NULL: 该列必须有值，不能为空
        DEFAULT: 默认值，如果不指定则使用此值
        CHECK: 检查约束，限制取值范围
        """
        # 【连接数据库】
        # with语句确保连接在使用后自动关闭，避免资源泄漏
        # conn代表数据库连接对象，通过它执行SQL语句
        with sqlite3.connect(self.db_path) as conn:
            # 【创建质控病例表】
            # 这是主表，存储每例检查的详细信息
            # execute()执行SQL语句，三引号"""用于书写多行SQL
            conn.execute('''
                         CREATE TABLE IF NOT EXISTS qc_cases
                         (
                             -- 【主键】自增ID，每插入一条记录自动+1
                             id
                             INTEGER
                             PRIMARY
                             KEY
                             AUTOINCREMENT,

                             -- 【DICOM标识】用于关联PACS系统调取原始图像
                             -- StudyInstanceUID是DICOM标准中的检查唯一标识
                             study_uid
                             TEXT
                             UNIQUE
                             NOT
                             NULL,
                             series_uid
                             TEXT, -- 序列唯一标识

                             -- 【患者信息】仅存储必要标识，不存敏感信息
                             patient_name
                             TEXT, -- 患者姓名（界面显示用）
                             patient_id
                             TEXT, -- 患者ID（院内编号）

                             -- 【检查信息】
                             body_part
                             TEXT
                             CHECK (
                             body_part
                             IN
                         (
                             'HEAD',
                             'CHEST',
                             'UNKNOWN'
                         )
                             ),
                             -- CHECK约束限制只能是这三个值之一

                             -- 【时间信息】
                             -- ISO格式：2025-03-05T14:30:00，便于排序和比较
                             check_timestamp TEXT NOT NULL,
                             -- 单独存储日期，便于按天筛选（格式：2025-03-05）
                             check_date TEXT NOT NULL,

                             -- 【设备信息】分院部署时使用，区分不同分院和设备
                             device_id TEXT DEFAULT 'UNKNOWN', -- 设备编号（如 Philips|Brilliance 64|SN12345）
                             branch_name TEXT DEFAULT 'UNKNOWN', -- 分院名称（如信宜分院）

                         -- 【质控结果】JSON格式存储，保持灵活性
                         -- 包含各检测项的预测结果、置信度、掩码坐标等
                             qc_passed INTEGER CHECK
                         (
                             qc_passed
                             IN
                         (
                             0,
                             1
                         )
                             ), -- 0=失败, 1=通过
                             results_json TEXT, -- 完整results字典的JSON字符串

                         -- 【性能指标】
                         -- 存储 JSON 字符串，格式: {"inference": 纯模型耗时ms, "process": 完整操作耗时ms}
                             process_time_ms TEXT,

                             -- 【文件路径】用于重新加载DICOM进行历史回看
                             dicom_dir TEXT, -- DICOM目录路径
                             file_list_json TEXT, -- 文件列表转为JSON

                         -- 【系统字段】
                             created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP -- 自动记录插入时间
                             )
                         ''')

            # 【创建索引】
            # 索引加速查询，类似书的目录，让数据库快速定位数据
            # 没有索引时，查询需要全表扫描（逐行检查）
            # 在经常用于筛选的列上创建索引

            # 按日期查询（最常用）
            conn.execute('CREATE INDEX IF NOT EXISTS idx_date ON qc_cases(check_date)')
            # 按设备和日期组合查询（分院统计用）
            conn.execute('CREATE INDEX IF NOT EXISTS idx_device_date ON qc_cases(device_id, check_date)')
            # 按部位查询
            conn.execute('CREATE INDEX IF NOT EXISTS idx_body_part ON qc_cases(body_part)')
            # 按结果查询（查失败病例）
            conn.execute('CREATE INDEX IF NOT EXISTS idx_passed ON qc_cases(qc_passed)')

            # 【创建云端同步缓存表】
            conn.execute('''
                CREATE TABLE IF NOT EXISTS pending_sync (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload TEXT NOT NULL,
                    retry_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_try_at TIMESTAMP
                )
            ''')

            # 提交事务（确认上述所有操作）
            # SQLite默认开启事务，commit()将更改永久保存到文件
            conn.commit()

            self.logger.info("[DatabaseManager] 数据库表结构初始化完成")

    # ==================== 核心接口：保存数据 ====================
    def save_case(self,
                  metadata: Dict,
                  results: Dict,
                  dicom_path: str,
                  file_list: List,
                  body_part: str,
                  process_time_ms: str,
                  device_id: str = 'UNKNOWN',
                  branch_name: str = 'UNKNOWN') -> bool:
        """
        保存质控病例到数据库（核心接口）

        这是最主要的保存方法，每次完成质控后调用。
        它会同时做两件事：
        1. 保存详细记录到qc_cases表

        参数:
            metadata: DICOM元数据字典（包含StudyUID、患者信息等）
            results: 质控结果字典（各检测项的预测结果）
            dicom_path: DICOM文件所在目录路径
            file_list: DICOM文件路径列表
            body_part: 检查部位（"HEAD"或"CHEST"）
            process_time_ms: 处理耗时（毫秒）
            device_id: 设备编号（分院部署时区分设备）
            branch_name: 分院名称（分院部署时区分分院）

        返回:
            bool: 保存成功返回True，失败返回False

        【事务说明】
        使用with语句开启事务，确保病例明细完整写入。
        如果中途出错，会自动回滚，保证数据一致性。
        """
        # [新增] 防御性校验
        VALID_PARTS = {'HEAD', 'CHEST', 'UNKNOWN'}
        if body_part not in VALID_PARTS:
            self.logger.warning(
                f"[DatabaseManager] 非目标部位 '{body_part}'，拒绝保存"
            )
            return False

        try:
            # 从metadata提取关键字段
            study_uid = str(metadata.get('StudyInstanceUID', ''))
            series_uid = str(metadata.get('SeriesInstanceUID', ''))
            patient_name = str(metadata.get('PatientName', 'Unknown'))
            patient_id = str(metadata.get('PatientID', ''))

            # 获取当前时间
            now = datetime.datetime.now()
            timestamp_str = now.isoformat()  # ISO格式：2025-03-05T14:30:00.123456
            date_str = now.strftime('%Y-%m-%d')  # 日期格式：2025-03-05

            # 判断质控是否通过（根据results中各检测项的结果）
            qc_passed = self._determine_qc_passed(results)

            # 清理results中的numpy类型，转为可JSON序列化的格式
            clean_results = self._sanitize_for_db(results)

            # 【执行数据库操作】
            with sqlite3.connect(self.db_path) as conn:

                # 【操作1】插入质控明细
                # SQL语句中的?是占位符，防止SQL注入攻击
                # 参数以元组形式传入，SQLite会自动转义特殊字符
                conn.execute('''
                    INSERT OR REPLACE INTO qc_cases
                    (study_uid, series_uid, patient_name, patient_id, body_part,
                     check_timestamp, check_date, device_id, branch_name,
                     qc_passed, results_json, process_time_ms,
                     dicom_dir, file_list_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    study_uid,  # ?1
                    series_uid,  # ?2
                    patient_name,  # ?3
                    patient_id,  # ?4
                    body_part,  # ?5
                    timestamp_str,  # ?6
                    date_str,  # ?7
                    device_id,  # ?8
                    branch_name,  # ?9
                    1 if qc_passed else 0,  # ?10 (SQLite没有布尔类型，用0/1)
                    json.dumps(clean_results, ensure_ascii=False),  # ?11 (字典转JSON字符串)
                    process_time_ms,  # ?12
                    str(dicom_path),  # ?13
                    json.dumps([str(p) for p in file_list], ensure_ascii=False)  # ?14
                ))

                # 提交事务（确认所有更改）
                conn.commit()

            self.logger.info(f"[DatabaseManager] 病例已保存: {patient_name}, UID={study_uid[:20]}...")
            return True

        except Exception as e:
            self.logger.error(f"[DatabaseManager] 保存病例失败: {e}")
            # 出错时返回False，调用方可以决定是否重试或提示用户
            return False

    def _determine_qc_passed(self, results: Dict) -> bool:
        """根据统一QCResult协议判断病例是否合格。"""
        if not results or not isinstance(results, dict):
            return False

        for task_name, result in results.items():
            if not isinstance(result, dict):
                self.logger.warning(f"[DatabaseManager] 质控结果格式错误: {task_name}")
                return False

            status = result.get('status')

            if status == 'FAIL':
                return False

            if status != 'PASS':
                self.logger.warning(f"[DatabaseManager] 未知质控状态: {task_name} -> {status}")
                return False

        return True

    def _determine_qc_status(self, results: Dict) -> str:
        """根据统一QCResult协议确定病例状态。"""
        if not results or not isinstance(results, dict):
            return 'unknown'

        statuses = []

        for task_name, result in results.items():
            if not isinstance(result, dict):
                logging.warning(f"[DatabaseManager] 质控结果格式错误: {task_name}")
                return 'unknown'

            status = result.get('status')

            if status not in ('PASS', 'FAIL'):
                logging.warning(f"[DatabaseManager] 未知质控状态: {task_name} -> {status}")
                return 'unknown'

            statuses.append(status)

        if all(status == 'PASS' for status in statuses):
            return 'passed'

        if any(status == 'FAIL' for status in statuses):
            return 'rejected'

        return 'unknown'

    def _sanitize_for_db(self, obj: Any, key: Optional[str] = None) -> Any:
        """
        递归清理数据，将numpy类型转为Python原生类型，便于JSON序列化
        """
        # numpy整数类型 → Python int
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)

        # numpy浮点数类型 → Python float
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)

        # numpy数组 → Python列表
        if isinstance(obj, np.ndarray):
            # [修改] mask数据：保存为稀疏坐标列表，便于UI重建
            if key in ('mask_3D', 'mask'):
                coords = np.argwhere(obj > 0)  # 获取所有非零元素的坐标
                # 如果坐标太多（掩膜太大），只存形状不存内容
                if len(coords) > 10000:
                    return {'shape': list(obj.shape), 'sparse': 'truncated'}
                # [修改] 保存为列表，UI可以重建
                return {
                    'shape': list(obj.shape),
                    'coords': coords.tolist() if len(coords) > 0 else []
                }

            # MIP图像不存储（太大，且可以重新生成）
            if key == 'MIP':
                return None

            # 小数组直接转列表，大数组只存形状信息
            return obj.tolist() if obj.size <= 100 else f"<array shape={obj.shape}>"

        # Path对象 → 字符串
        if isinstance(obj, Path):
            return str(obj)

        # 字典 → 递归处理每个值
        if isinstance(obj, dict):
            return {k: self._sanitize_for_db(v, key=k) for k, v in obj.items()}

        # 列表/元组 → 递归处理每个元素
        if isinstance(obj, (list, tuple)):
            return [self._sanitize_for_db(i, key=key) for i in obj]

        # 其他类型保持不变
        return obj

    # ==================== 查询接口：读取数据 ====================
    def get_case_by_study_uid(self, study_uid: str) -> Optional[Dict]:
        """
        根据StudyUID获取单条质控记录（历史回看用）

        这是精确查询，用于用户点击历史列表中的某条记录时，
        加载该病例的详细质控结果和DICOM路径。

        参数:
            study_uid: DICOM的StudyInstanceUID

        返回:
            包含该病例所有信息的字典，如果不存在返回None

        【row_factory说明】
        默认查询返回的是元组，通过列索引访问（row[0], row[1]）。
        设置row_factory = sqlite3.Row后，可以通过列名访问（row['study_uid']），更易读。
        """
        with sqlite3.connect(self.db_path) as conn:
            # 设置返回行为字典形式，可通过列名访问
            conn.row_factory = sqlite3.Row

            # 执行查询，?占位符防止SQL注入
            row = conn.execute(
                'SELECT * FROM qc_cases WHERE study_uid = ?',
                (study_uid,)
            ).fetchone()  # fetchone()只取第一条，精确匹配应该只有一条

            if row is None:
                return None

            # 将数据库行转换为Python字典
            return self._row_to_dict(row)

    def query_cases(self,
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None,
                    body_part: Optional[str] = None,
                    qc_passed: Optional[bool] = None,
                    device_id: Optional[str] = None,
                    limit: int = 1000) -> List[Dict]:
        """
        灵活查询质控病例（支持多条件筛选）

        这是主要的列表查询接口，用于：
        - 历史记录列表展示
        - 按条件筛选（某天、某部位、某结果）
        - 生成报表前的数据提取

        参数:
            start_date: 开始日期（含），格式YYYY-MM-DD
            end_date: 结束日期（含），格式YYYY-MM-DD
            body_part: 筛选部位，"HEAD"或"CHEST"
            qc_passed: 筛选结果，True只查通过，False只查失败
            device_id: 筛选特定设备（分院部署用）
            limit: 最多返回多少条，防止数据量过大

        返回:
            符合条件的病例字典列表，按时间倒序（最新的在前）

        【动态SQL构建】
        根据传入的参数动态构建WHERE子句，只包含有值的筛选条件。
        避免无条件时生成"WHERE 1=1"这种冗余代码。
        """

        # 动态构建查询条件
        where_clauses = []  # WHERE子句的各部分
        params = []  # 对应的参数值

        if start_date:
            where_clauses.append('check_date >= ?')
            params.append(start_date)
        if end_date:
            where_clauses.append('check_date <= ?')
            params.append(end_date)
        if body_part:
            where_clauses.append('body_part = ?')
            params.append(body_part)
        if qc_passed is not None:
            where_clauses.append('qc_passed = ?')
            params.append(1 if qc_passed else 0)
        if device_id:
            where_clauses.append('device_id = ?')
            params.append(device_id)

        # 组装SQL语句
        sql = 'SELECT * FROM qc_cases'
        if where_clauses:
            sql += ' WHERE ' + ' AND '.join(where_clauses)
        sql += ' ORDER BY check_timestamp DESC LIMIT ?'
        params.append(limit)

        # 执行查询
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
            # fetchall()返回所有匹配的行，每行是一个Row对象
            return [self._row_to_dict(row) for row in rows]

    def _row_to_dict(self, row: sqlite3.Row) -> Dict:
        result = dict(row)

        # 自动解析JSON字符串字段
        json_fields = ['results_json', 'file_list_json']
        for key in json_fields:
            if key in result and result[key]:
                try:
                    result[key.replace('_json', '')] = json.loads(result[key])
                except json.JSONDecodeError:
                    pass

        # [新增] 递归重建 numpy 数组（mask 数据）
        def _rebuild_numpy(obj):
            if isinstance(obj, dict):
                # 检查是否是稀疏 mask 格式
                if 'shape' in obj and 'coords' in obj:
                    shape = tuple(obj['shape'])
                    mask = np.zeros(shape, dtype=np.uint8)
                    if obj['coords']:
                        coords = np.array(obj['coords'])
                        if coords.ndim == 2 and coords.shape[1] == 3:
                            mask[coords[:, 0], coords[:, 1], coords[:, 2]] = 1
                    return mask
                elif 'sparse' in obj and obj['sparse'] == 'truncated':
                    # 被截断的 mask，返回全零数组
                    shape = tuple(obj.get('shape', (1, 512, 512)))
                    return np.zeros(shape, dtype=np.uint8)
                # 普通字典，递归处理
                return {k: _rebuild_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [_rebuild_numpy(i) for i in obj]
            return obj

        # 重建 results 中的 numpy 数组
        if 'results' in result:
            result['results'] = _rebuild_numpy(result['results'])

        # 将整数0/1转为布尔值
        if 'qc_passed' in result:
            result['qc_passed'] = bool(result['qc_passed'])

        # 计算 qc_status
        results = result.get('results', {})
        result['qc_status'] = self._determine_qc_status(results)

        return result

    # ==================== 管理接口：维护操作 ====================
    def get_database_info(self) -> Dict:
        """
        获取数据库统计信息（调试用）

        返回数据库文件大小、记录数、日期范围等元信息。
        """
        with sqlite3.connect(self.db_path) as conn:
            # 统计各表记录数
            case_count = conn.execute('SELECT COUNT(*) FROM qc_cases').fetchone()[0]
            # 获取日期范围
            date_range = conn.execute('''
                                      SELECT MIN(check_date), MAX(check_date)
                                      FROM qc_cases
                                      ''').fetchone()

            # 获取文件大小（字节）
            db_size = self.db_path.stat().st_size

            return {
                'db_path': str(self.db_path),
                'db_size_mb': round(db_size / (1024 * 1024), 2),  # 转为MB
                'total_cases': case_count,
                'earliest_date': date_range[0],
                'latest_date': date_range[1]
            }

    def delete_old_cases(self, before_date: str) -> int:
        """
        删除指定日期之前的旧病例（数据清理用）

        保留策略：明细保留90天，统计永久保留。

        参数:
            before_date: 删除此日期之前的记录，格式YYYY-MM-DD

        返回:
            删除的记录数
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute('DELETE FROM qc_cases WHERE check_date < ?', (before_date,))
            deleted = cursor.rowcount  # 获取影响的行数
            conn.commit()
            self.logger.info(f"[DatabaseManager] 已删除 {deleted} 条旧记录（{before_date}之前）")
            return deleted

    def clear_all_data(self):
        """
        清空所有数据（调试用，危险操作）

        删除所有表的数据，但保留表结构。
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('DELETE FROM qc_cases')
            conn.commit()
        self.logger.warning("[DatabaseManager] 所有数据已清空")

    def load_history(self, limit: int = 10) -> List[Dict]:
        """
        加载最近N条历史记录，返回与旧HistoryManager兼容的格式
        参数:
            limit: 最多返回多少条，默认10条
        返回:
            历史记录字典列表，按时间倒序（最新的在前）
        """
        # 从数据库查询最近N条记录，按时间倒序
        records = self.query_cases(limit=limit)

        compatible_records = []
        for rec in records:
            # 将ISO格式时间转为格式：YYYY-MM-DD_HH-MM
            # 例如：2025-03-05T14:30:00.123456 → 2025-03-05_14-30
            iso_timestamp = rec.get('check_timestamp', '')
            if iso_timestamp:
                try:
                    dt = datetime.datetime.fromisoformat(iso_timestamp)
                    timestamp_str = dt.strftime('%Y-%m-%d_%H-%M')
                except ValueError:
                    timestamp_str = iso_timestamp.replace('T', '_').replace(':', '-')[:16]
            else:
                timestamp_str = 'N/A'

            compatible_rec = {
                'timestamp': timestamp_str,           # 旧格式：YYYY-MM-DD_HH-MM
                'patient_name': rec.get('patient_name', 'Unknown'),
                'study_uid': rec.get('study_uid', ''),
                'body_part': rec.get('body_part', 'UNKNOWN'),
                'dicom_dir': rec.get('dicom_dir', ''),
                'file_list': rec.get('file_list', []),
                'results': rec.get('results', {}),
            }
            compatible_records.append(compatible_rec)

        self.logger.info(f"[DatabaseManager-load_history] 加载历史记录: {len(compatible_records)} 条")
        return compatible_records

    # [新增] 在 DatabaseManager 类中添加以下方法
    def query_cases_paginated(self,
                              start_date: Optional[str] = None,
                              end_date: Optional[str] = None,
                              body_part: Optional[str] = None,
                              qc_passed: Optional[bool] = None,
                              page: int = 1,
                              page_size: int = 20) -> Tuple[List[Dict], int]:
        """
        分页查询质控病例，返回 (当前页数据, 总记录数)

        参数:
            page: 页码，从1开始
            page_size: 每页条数
        """
        # 构建 WHERE 子句（复用 query_cases 的逻辑）
        where_clauses = []
        params = []

        if start_date:
            where_clauses.append('check_date >= ?')
            params.append(start_date)
        if end_date:
            where_clauses.append('check_date <= ?')
            params.append(end_date)
        if body_part:
            where_clauses.append('body_part = ?')
            params.append(body_part)
        if qc_passed is not None:
            where_clauses.append('qc_passed = ?')
            params.append(1 if qc_passed else 0)

        where_sql = ' WHERE ' + ' AND '.join(where_clauses) if where_clauses else ''

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            # 查询总记录数
            count_sql = f'SELECT COUNT(*) FROM qc_cases{where_sql}'
            total = conn.execute(count_sql, params.copy()).fetchone()[0]

            # 查询当前页数据
            offset = (page - 1) * page_size
            data_sql = f'SELECT * FROM qc_cases{where_sql} ORDER BY check_timestamp DESC LIMIT ? OFFSET ?'
            query_params = params + [page_size, offset]

            rows = conn.execute(data_sql, query_params).fetchall()
            data = [self._row_to_dict(row) for row in rows]

            return data, total

    def get_stats_summary(self, start_date: Optional[str] = None,
                          end_date: Optional[str] = None) -> Dict:
        """
        获取本地病例统计摘要（实时聚合qc_cases）
        """
        where_sql = ''
        params = []

        if start_date or end_date:
            conditions = []
            if start_date:
                conditions.append('check_date >= ?')
                params.append(start_date)
            if end_date:
                conditions.append('check_date <= ?')
                params.append(end_date)
            where_sql = ' WHERE ' + ' AND '.join(conditions)

        with sqlite3.connect(self.db_path) as conn:
            # 总例数
            total = conn.execute(
                f'SELECT COUNT(*) FROM qc_cases{where_sql}', params
            ).fetchone()[0]

            # 通过数
            passed = conn.execute(
                f'SELECT COUNT(*) FROM qc_cases{where_sql}{" AND" if where_sql else " WHERE"} qc_passed = 1',
                params
            ).fetchone()[0] if total > 0 else 0

            # 各部位统计
            body_stats = conn.execute(
                f'SELECT body_part, COUNT(*) as cnt FROM qc_cases{where_sql} GROUP BY body_part',
                params
            ).fetchall()

            return {
                'total_cases': total,
                'passed_cases': passed,
                'failed_cases': total - passed,
                'body_part_distribution': {row[0]: row[1] for row in body_stats}
            }

    def delete_case(self, study_uid: str) -> bool:
        """
        删除指定病例（谨慎使用）
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('DELETE FROM qc_cases WHERE study_uid = ?', (study_uid,))
                conn.commit()
                return True
        except Exception as e:
            self.logger.error(f"[DatabaseManager] 删除病例失败: {e}")
            return False

    def get_pending_sync_count(self) -> int:
        """获取待云端同步的记录数"""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM pending_sync WHERE retry_count < 5"
            ).fetchone()
            return row[0] if row else 0
