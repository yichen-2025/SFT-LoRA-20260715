"""
数据模块

提供数据预处理、数据集加载等功能
"""

from .preprocessor import (
    DataPreprocessor,
    preprocess,
    split_train_test,
    shrink
)

__all__ = [
    'DataPreprocessor',
    'preprocess',
    'split_train_test',
    'shrink'
]