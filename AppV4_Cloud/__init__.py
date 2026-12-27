# AppV4_Cloud/__init__.py
import os
import sys

# 将 AppV4_Cloud 目录添加到路径，支持内部绝对导入
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)