# coding=utf-8
# AppV3_Xinyi/LogHandler.py
from PyQt5.QtCore import QObject, pyqtSignal, QMutex
import logging
import os

DEBUG_FILE_LIST = True  # todo

_mutex = QMutex()
_handler = None

def global_handler():
    global _handler
    _mutex.lock()
    try:
        if _handler is None:
            _handler = LogHandler()
            _handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            logging.getLogger().addHandler(_handler)
        return _handler
    finally:
        _mutex.unlock()

class LogHandler(QObject, logging.Handler):
    log_signal = pyqtSignal(str)

    def __init__(self):
        QObject.__init__(self)
        logging.Handler.__init__(self)

    def emit(self, record):
        msg = self.format(record)
        self.log_signal.emit(msg)

def read_current_log_content(max_lines=1000):
    """
    读取当前活跃日志文件的最后 max_lines 行，避免大文件卡死。
    返回字符串。
    """
    from AppManager import CURRENT_LOG_FILE_PATH
    log_path = CURRENT_LOG_FILE_PATH

    if not os.path.exists(log_path):
        return "[日志文件尚未生成]"

    try:
        with open(log_path, 'rb') as f:
            # 读取最后 N 行（简单实现）
            lines = f.readlines()
            last_lines = lines[-max_lines:] if len(lines) > max_lines else lines
            content = b''.join(last_lines).decode('utf-8', errors='replace')
        return content
    except Exception as e:
        return f"[读取日志失败: {e}]"

def _log_file_list(tag: str, files):
    """统一打印文件列表调试信息"""
    if not DEBUG_FILE_LIST:
        return
    if not files:
        logging.info(f'[FILE-LIST][{tag}] 文件列表为空！')
        return

    logging.info(f'[FILE-LIST][{tag}] 共 {len(files)} 个文件')
    for i, f in enumerate(files, 1):          # 去掉 [:5] 即可全部打印
        logging.info(f'[FILE-LIST][{tag}]  {i}: {f}')
