"""
工具模块

提供日志管理、通用工具等功能
"""

from .logger import get_logger, setup_global_logger

__all__ = [
    'get_logger',
    'setup_global_logger'
]