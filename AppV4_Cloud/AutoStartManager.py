# AppV4_Cloud/AutoStartManager.py
import sys
import os
import winreg


class AutoStartManager:
    """Windows 开机自启动管理器"""

    REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
    APP_NAME = "CTQualityControlApp"

    @classmethod
    def get_exe_path(cls):
        """获取启动命令（打包后 .exe / 源码 python + 脚本）"""
        if getattr(sys, 'frozen', False):
            # 打包环境：直接返回 .exe 路径
            return sys.executable
        else:
            # 源码环境：返回 python.exe + 脚本路径（用于调试验证）
            # [修改] 包含脚本路径，否则开机只启动空 Python
            script_path = os.path.abspath(sys.argv[0]) if sys.argv else ""
            if script_path:
                return f'"{sys.executable}" "{script_path}"'
            return sys.executable

    @classmethod
    def is_enabled(cls):
        """查询是否已设置开机自启动"""
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, cls.REG_PATH, 0, winreg.KEY_READ) as key:
                value, _ = winreg.QueryValueEx(key, cls.APP_NAME)
                return value == cls.get_exe_path()
        except (FileNotFoundError, OSError):
            return False

    @classmethod
    def enable(cls):
        """启用开机自启动"""
        exe_path = cls.get_exe_path()
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, cls.REG_PATH, 0, winreg.KEY_WRITE) as key:
            winreg.SetValueEx(key, cls.APP_NAME, 0, winreg.REG_SZ, exe_path)

    @classmethod
    def disable(cls):
        """禁用开机自启动"""
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, cls.REG_PATH, 0, winreg.KEY_WRITE) as key:
                winreg.DeleteValue(key, cls.APP_NAME)
        except FileNotFoundError:
            pass