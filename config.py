"""
配置文件模块

包含模型参数、训练参数、数据路径等全局配置
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """
    模型配置类

    Attributes:
        model_name: 模型名称或路径，如 "Qwen/Qwen2.5-1.5B-Instruct"
        save_path: 模型保存路径，默认为 None（自动生成）
        device: 运行设备，"cuda" 或 "cpu"
    """
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    save_path: Optional[str] = None
    device: str = "cuda"


@dataclass
class LoraConfig:
    """
    LoRA 适配器配置类

    Attributes:
        r: LoRA 秩，默认 16
        lora_alpha: LoRA alpha 值，默认 32
        lora_dropout: Dropout 概率，默认 0.1
        bias: Bias 类型，可选 "none", "all", "lora_only"
        task_type: 任务类型，默认 "CAUSAL_LM"
        target_modules: 目标模块列表
    """
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list = None

    def __post_init__(self):
        """初始化后设置默认目标模块"""
        if self.target_modules is None:
            self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass
class TrainingConfig:
    """
    训练参数配置类

    Attributes:
        eval_strategy: 验证策略，默认 "epoch"
        save_strategy: 保存策略，默认 "epoch"
        per_device_train_batch_size: 每设备训练批次大小，默认 4
        gradient_accumulation_steps: 梯度累积步数，默认 1
        num_train_epochs: 训练轮数，默认 3
        weight_decay: 权重衰减，默认 0.005
        learning_rate: 学习率，默认 5e-5
        lr_scheduler_type: 学习率调度器类型，默认 "cosine"
        warmup_ratio: 预热比例，默认 0.05
        fp16: 是否启用混合精度训练，默认 True
        load_best_model_at_end: 是否在训练结束时加载最佳模型，默认 True
        greater_is_better: 指标是否越大越好，默认 False
        logging_steps: 日志记录步数，默认 10
        save_steps: 模型保存步数，默认 100
        eval_steps: 验证步数，默认 100
        save_total_limit: 保存模型总数限制，默认 1
        remove_unused_columns: 是否移除未使用列，默认 True
        report_to: 报告目标，默认 "none"
        dataloader_num_workers: 数据加载器工作进程数，默认 0
        early_stopping_patience: 早停耐心值，默认 3
    """
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    num_train_epochs: int = 3
    weight_decay: float = 0.005
    learning_rate: float = 5e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    fp16: bool = True
    load_best_model_at_end: bool = True
    greater_is_better: bool = False
    metric_for_best_model: str = "eval_loss"
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 1
    remove_unused_columns: bool = True
    report_to: str = "none"
    dataloader_num_workers: int = 0
    early_stopping_patience: int = 3


@dataclass
class DataConfig:
    """
    数据配置类

    Attributes:
        raw_datasets_dir: 原始数据集目录
        processed_dir: 处理后数据集目录
        train_dir: 训练集目录
        test_dir: 测试集目录
        results_dir: 预测结果目录
        lora_reports_dir: LoRA微调报告目录
        test_reports_dir: 测试报告目录
        model_dir: 模型存储目录
        logs_dir: 日志文件目录
        label_name: 标签列名，默认 "Label"
        benign_label: 正常流量标签，默认 "BENIGN"
        eval_size: 验证集比例，默认 0.2
        test_size: 测试集比例，默认 0.2
        random_state: 随机种子，默认 42
        max_length: 最大序列长度，默认 512
    """
    raw_datasets_dir: str = "raw_datasets"
    processed_dir: str = "processed"
    train_dir: str = "train"
    test_dir: str = "test"
    results_dir: str = "results"
    lora_reports_dir: str = "lora_reports"
    test_reports_dir: str = "test_reports"
    model_dir: str = "Qwen"
    logs_dir: str = "logs"
    label_name: str = "Label"
    benign_label: str = "BENIGN"
    eval_size: float = 0.2
    test_size: float = 0.2
    random_state: int = 42
    max_length: int = 512


@dataclass
class GenerationConfig:
    """
    生成参数配置类

    Attributes:
        max_new_tokens: 最大生成长度，默认 50
        do_sample: 是否采样，默认 False
        temperature: 温度系数，默认 0.1
        top_p: Top-P 采样参数，默认 0.9
        repetition_penalty: 重复惩罚，默认 1.2
    """
    max_new_tokens: int = 50
    do_sample: bool = False
    temperature: float = 0.1
    top_p: float = 0.9
    repetition_penalty: float = 1.2


# 全局配置实例
MODEL_CONFIG = ModelConfig()
LORA_CONFIG = LoraConfig()
TRAINING_CONFIG = TrainingConfig()
DATA_CONFIG = DataConfig()
GENERATION_CONFIG = GenerationConfig()


def init_directories():
    """
    初始化项目目录结构

    创建所有必要的目录，如果目录已存在则跳过
    """
    directories = [
        DATA_CONFIG.raw_datasets_dir,
        DATA_CONFIG.processed_dir,
        DATA_CONFIG.train_dir,
        DATA_CONFIG.test_dir,
        DATA_CONFIG.results_dir,
        DATA_CONFIG.lora_reports_dir,
        DATA_CONFIG.test_reports_dir,
        DATA_CONFIG.model_dir,
        DATA_CONFIG.logs_dir
    ]

    for dir_path in directories:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"创建目录: {dir_path}")


# 设置 HuggingFace 镜像源
def set_hf_mirror():
    """
    设置 HuggingFace 下载镜像源

    使用 hf-mirror.com 加速模型下载
    """
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"