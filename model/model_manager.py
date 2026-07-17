"""
模型管理模块

负责大语言模型的加载、保存和管理
"""

import os

# 设置 HuggingFace 镜像源（必须在导入 transformers 之前设置）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


from datetime import datetime
from typing import Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import MODEL_CONFIG, DATA_CONFIG
from utils.logger import get_logger


# 获取日志记录器
logger = get_logger(__name__, log_file="model_manager")


class ModelManager:
    """
    模型管理器类

    负责从 HuggingFace 下载模型、加载本地模型、保存模型等操作
    """

    def __init__(self, model_name: str = MODEL_CONFIG.model_name):
        """
        初始化模型管理器

        Args:
            model_name: 模型名称或路径，默认 "Qwen/Qwen2.5-1.5B-Instruct"
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = MODEL_CONFIG.device

    def load_model(
        self,
        save_path: Optional[str] = None,
        force_download: bool = False
    ) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """
        加载模型

        Args:
            save_path: 模型保存路径，默认为自动生成（Qwen/模型名）
            force_download: 是否强制重新下载，默认 False

        Returns:
            分词器和模型对象

        如果本地已存在模型且 force_download=False，则加载本地模型；
        否则从 HuggingFace 下载并保存到本地。
        """
        # 设置默认保存路径
        if save_path is None:
            save_path = f"{DATA_CONFIG.model_dir}/{self.model_name.split('/')[-1]}"

        # 检查本地是否已有模型
        if os.path.exists(save_path) and not force_download:
            logger.info(f"本地模型已存在，直接加载: {save_path}")
            return self._load_from_local(save_path)

        # 从 HuggingFace 下载模型
        logger.info(f"开始下载模型: {self.model_name}")
        return self._download_from_huggingface(save_path)

    def _load_from_local(
        self,
        save_path: str
    ) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """
        从本地加载模型

        Args:
            save_path: 本地模型路径

        Returns:
            分词器和模型对象
        """
        # 加载分词器
        logger.info("开始加载分词器")
        self.tokenizer = AutoTokenizer.from_pretrained(save_path)
        logger.info("分词器加载完成")

        # 加载模型
        logger.info("开始加载模型")
        self.model = AutoModelForCausalLM.from_pretrained(save_path)
        logger.info("模型加载完成")

        # 设置 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("已设置 pad_token 为 eos_token")

        return self.tokenizer, self.model

    def _download_from_huggingface(
        self,
        save_path: str
    ) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """
        从 HuggingFace 下载模型

        Args:
            save_path: 模型保存路径

        Returns:
            分词器和模型对象
        """
        logger.info("开始导入第三方库")

        # 加载分词器
        logger.info("开始加载分词器")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        logger.info("分词器加载完成")

        # 加载模型
        logger.info("开始加载模型")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        logger.info("模型加载完成")

        # 确保保存目录存在
        os.makedirs(save_path, exist_ok=True)

        # 保存分词器
        logger.info(f"保存分词器到: {save_path}")
        self.tokenizer.save_pretrained(save_path)

        # 保存模型
        logger.info(f"保存模型到: {save_path}")
        self.model.save_pretrained(save_path)

        # 设置 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("已设置 pad_token 为 eos_token")

        logger.info(f"模型已成功下载并保存至: {save_path}")

        return self.tokenizer, self.model

    def save_model(self, save_path: Optional[str] = None) -> str:
        """
        保存模型

        Args:
            save_path: 保存路径，默认为自动生成（带时间戳）

        Returns:
            实际保存路径
        """
        if save_path is None:
            save_path = f"{DATA_CONFIG.model_dir}/model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 确保目录存在
        os.makedirs(save_path, exist_ok=True)

        # 保存分词器和模型
        self.tokenizer.save_pretrained(save_path)
        self.model.save_pretrained(save_path)

        logger.info(f"模型已保存至: {save_path}")

        return save_path

    def to_device(self, device: Optional[str] = None) -> None:
        """
        将模型移动到指定设备

        Args:
            device: 目标设备，"cuda" 或 "cpu"，默认为配置中的设备
        """
        if device is None:
            device = self.device

        if self.model is None:
            raise ValueError("模型尚未加载，请先调用 load_model()")

        self.device = device
        self.model = self.model.to(device)
        logger.info(f"模型已移动到设备: {device}")

    def check_gpu_availability(self) -> bool:
        """
        检查 GPU 是否可用

        Returns:
            True 表示 GPU 可用，False 表示不可用
        """
        return torch.cuda.is_available()


# 快捷函数
def load_model(
    model_name: str = MODEL_CONFIG.model_name,
    save_path: Optional[str] = None
) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """
    快捷加载模型函数

    Args:
        model_name: 模型名称或路径
        save_path: 模型保存路径

    Returns:
        分词器和模型对象
    """
    manager = ModelManager(model_name=model_name)
    return manager.load_model(save_path)


