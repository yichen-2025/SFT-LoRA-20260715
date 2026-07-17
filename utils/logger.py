"""
日志工具模块

提供统一的日志配置和管理功能，所有日志文件保存在 logs/ 目录下
"""

import os
import logging
from datetime import datetime
from typing import Optional

from config import DATA_CONFIG


def get_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    log_format: str = "%(asctime)s - %(levelname)s - %(filename)s - %(lineno)d - %(message)s",
    date_format: str = "%Y-%m-%d %H:%M:%S"
) -> logging.Logger:
    """
    获取日志记录器

    Args:
        name: 日志记录器名称，通常使用 __name__
        log_file: 日志文件名（不含路径），默认为自动生成（带时间戳）
        level: 日志级别，默认 logging.INFO
        log_format: 日志格式，默认包含时间、级别、文件名、行号和消息
        date_format: 日期格式，默认 "%Y-%m-%d %H:%M:%S"

    Returns:
        配置好的日志记录器对象

    特性：
        - 日志同时输出到控制台和文件
        - 日志文件自动保存在 logs/ 目录下
        - 支持自动生成带时间戳的日志文件名
        - 避免重复添加处理器
    """
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加处理器
    if logger.handlers:
        return logger

    # 确保日志目录存在
    os.makedirs(DATA_CONFIG.logs_dir, exist_ok=True)

    # 如果未指定日志文件名，自动生成带时间戳的文件名
    if log_file is None:
        log_file = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    elif not log_file.endswith(".log"):
        log_file = f"{log_file}.log"

    # 构建完整的日志文件路径
    log_path = os.path.join(DATA_CONFIG.logs_dir, log_file)

    # 创建格式器
    formatter = logging.Formatter(log_format, datefmt=date_format)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # 创建文件处理器
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # 添加处理器
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def setup_global_logger(
    log_file: str = "app",
    level: int = logging.INFO
) -> logging.Logger:
    """
    设置全局日志记录器

    Args:
        log_file: 日志文件名前缀，默认 "app"
        level: 日志级别，默认 logging.INFO

    Returns:
        全局日志记录器对象

    示例:
        from utils.logger import setup_global_logger
        logger = setup_global_logger()
        logger.info("程序启动")
    """
    return get_logger("global", log_file=log_file, level=level)