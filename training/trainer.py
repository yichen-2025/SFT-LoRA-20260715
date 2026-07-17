"""
训练模块

负责使用 LoRA 技术对大语言模型进行高效微调
"""

import os

# 设置 HuggingFace 镜像源（必须在导入 transformers 之前设置）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


from datetime import datetime
from typing import Optional, Dict, Any, Tuple, Union

import torch
import pandas as pd
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    TrainingArguments,
    Trainer,
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
    DataCollatorForLanguageModeling
)
from sklearn.model_selection import train_test_split

from config import (
    MODEL_CONFIG,
    LORA_CONFIG,
    TRAINING_CONFIG,
    DATA_CONFIG
)
from prompts import BASE_INSTRUCTION, format_chat_prompt
from utils.logger import get_logger


# 获取日志记录器
logger = get_logger(__name__, log_file="fine-tune")


class ModelTrainer:
    """
    模型微调类

    使用 LoRA（Low-Rank Adaptation）技术对大语言模型进行高效微调，
    只训练少量参数，显著降低显存占用。
    """

    # 标签常量
    LABEL_NORMAL = "正常流量"
    LABEL_MALICIOUS = "恶意流量"

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        model: AutoModelForCausalLM,
        dataset: Union[pd.DataFrame, list],
        model_name: Optional[str] = None,
        eval_size: float = DATA_CONFIG.eval_size,
        lora_config: Optional[Dict[str, Any]] = None,
        training_args: Optional[Dict[str, Any]] = None,
        instruction: str = BASE_INSTRUCTION
    ):
        """
        初始化模型微调器

        Args:
            tokenizer: 分词器对象
            model: 预训练模型对象
            dataset: 训练数据集（DataFrame 或列表）
            model_name: 模型名称，用于标识和保存
            eval_size: 验证集比例，默认 0.2
            lora_config: LoRA 配置参数，覆盖默认配置
            training_args: 训练参数，覆盖默认配置
            instruction: 指令提示词

        Raises:
            ValueError: 如果数据集格式不支持
        """
        self.tokenizer = tokenizer
        self.model = model
        self.model_name = model_name or "unknown_model"
        self.instruction = instruction

        # 设置 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 验证数据集格式并获取基本信息
        self._validate_dataset(dataset)
        self.dataset_size = len(dataset)
        self.eval_size = eval_size
        self.label_normal_count = sum(
            1 for item in dataset['output'] if item == self.LABEL_NORMAL
        ) if hasattr(dataset, 'iloc') else sum(
            1 for item in dataset if item.get('output') == self.LABEL_NORMAL
        )
        self.label_malicious_count = self.dataset_size - self.label_normal_count

        # 划分训练集和验证集
        self.train_dataset, self.eval_dataset = self._split_train_eval(
            dataset, eval_size=eval_size
        )

        # 初始化 LoRA 配置
        self.lora_config = self._init_lora_config(lora_config)

        # 初始化训练参数
        self.training_args = self._init_training_args(training_args)

        # 初始化早停回调
        self.early_stop_callback = EarlyStoppingCallback(
            early_stopping_patience=TRAINING_CONFIG.early_stopping_patience
        )

        # 训练器对象
        self.trainer = None

        # 计时变量
        self.process_time = 0
        self.train_time = 0

        # 设备
        self.device = torch.device(
            MODEL_CONFIG.device if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

    def _validate_dataset(self, dataset: Union[pd.DataFrame, list]) -> None:
        """
        验证数据集格式

        Args:
            dataset: 数据集

        Raises:
            ValueError: 如果数据集格式不支持
        """
        if not (hasattr(dataset, 'iloc') or isinstance(dataset, list)):
            raise ValueError(
                "数据集格式不支持，请提供 DataFrame 或列表格式"
            )

    def _split_train_eval(
        self,
        dataset: Union[pd.DataFrame, list],
        eval_size: float = 0.2,
        random_state: int = DATA_CONFIG.random_state
    ) -> Tuple[Union[pd.DataFrame, list], Union[pd.DataFrame, list]]:
        """
        划分训练集和验证集

        Args:
            dataset: 完整数据集
            eval_size: 验证集比例
            random_state: 随机种子

        Returns:
            训练集和验证集

        使用分层抽样，保证正负样本比例一致
        """
        if hasattr(dataset, 'iloc'):  # DataFrame
            train_df, eval_df = train_test_split(
                dataset,
                test_size=eval_size,
                stratify=dataset['output'],
                random_state=random_state
            )
            return train_df, eval_df
        else:  # 列表
            # 按标签分组
            normal_items = [item for item in dataset if item.get('output') == self.LABEL_NORMAL]
            malicious_items = [item for item in dataset if item.get('output') == self.LABEL_MALICIOUS]

            # 分别划分
            train_normal, eval_normal = train_test_split(
                normal_items, test_size=eval_size, random_state=random_state
            )
            train_malicious, eval_malicious = train_test_split(
                malicious_items, test_size=eval_size, random_state=random_state
            )

            # 合并
            train_data = train_normal + train_malicious
            eval_data = eval_normal + eval_malicious

            # 打乱顺序
            import random
            random.seed(random_state)
            random.shuffle(train_data)
            random.shuffle(eval_data)

            return train_data, eval_data

    def _init_lora_config(
        self,
        lora_config: Optional[Dict[str, Any]] = None
    ) -> LoraConfig:
        """
        初始化 LoRA 配置

        Args:
            lora_config: 自定义 LoRA 配置参数

        Returns:
            LoRA 配置对象
        """
        default_config = {
            "r": LORA_CONFIG.r,
            "lora_alpha": LORA_CONFIG.lora_alpha,
            "lora_dropout": LORA_CONFIG.lora_dropout,
            "bias": LORA_CONFIG.bias,
            "task_type": LORA_CONFIG.task_type,
            "target_modules": LORA_CONFIG.target_modules,
        }

        if lora_config:
            default_config.update(lora_config)

        return LoraConfig(**default_config)

    def _init_training_args(
        self,
        training_args: Optional[Dict[str, Any]] = None
    ) -> TrainingArguments:
        """
        初始化训练参数

        Args:
            training_args: 自定义训练参数

        Returns:
            训练参数对象
        """
        # 构建输出目录
        output_dir = f"{DATA_CONFIG.model_dir}/fine-tuned-{self.model_name}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        default_args = {
            "output_dir": output_dir,
            "eval_strategy": TRAINING_CONFIG.eval_strategy,
            "save_strategy": TRAINING_CONFIG.save_strategy,
            "per_device_train_batch_size": TRAINING_CONFIG.per_device_train_batch_size,
            "gradient_accumulation_steps": TRAINING_CONFIG.gradient_accumulation_steps,
            "num_train_epochs": TRAINING_CONFIG.num_train_epochs,
            "weight_decay": TRAINING_CONFIG.weight_decay,
            "learning_rate": TRAINING_CONFIG.learning_rate,
            "lr_scheduler_type": TRAINING_CONFIG.lr_scheduler_type,
            "warmup_ratio": TRAINING_CONFIG.warmup_ratio,
            "fp16": TRAINING_CONFIG.fp16,
            "load_best_model_at_end": TRAINING_CONFIG.load_best_model_at_end,
            "greater_is_better": TRAINING_CONFIG.greater_is_better,
            "metric_for_best_model": TRAINING_CONFIG.metric_for_best_model,
            "logging_steps": TRAINING_CONFIG.logging_steps,
            "save_steps": TRAINING_CONFIG.save_steps,
            "eval_steps": TRAINING_CONFIG.eval_steps,
            "save_total_limit": TRAINING_CONFIG.save_total_limit,
            "remove_unused_columns": TRAINING_CONFIG.remove_unused_columns,
            "report_to": TRAINING_CONFIG.report_to,
            "dataloader_num_workers": TRAINING_CONFIG.dataloader_num_workers,
        }

        if training_args:
            default_args.update(training_args)

        return TrainingArguments(**default_args)

    def _process_dataset(
        self,
        max_length: int = DATA_CONFIG.max_length,
        format_type: str = "chat"
    ) -> None:
        """
        处理数据集，转换为模型训练格式

        Args:
            max_length: 最大序列长度，默认 512
            format_type: 格式类型，可选 "chat"（推荐）或 "instruction"

        处理流程：
        1. 将每个样本格式化为聊天格式或指令格式
        2. 对文本进行分词
        3. 设置 labels，将 prompt 部分 mask 掉（只计算 assistant 回复部分的 loss）
        """
        def format_sample(example):
            """格式化单个样本"""
            instruction = example.get('instruction', self.instruction)
            input_text = example.get('input', '')
            output = example.get('output', '')

            return {"text": format_chat_prompt(instruction, input_text, output)}

        # 处理训练集
        if hasattr(self.train_dataset, 'iloc'):  # DataFrame
            train_texts = [format_sample(row) for _, row in self.train_dataset.iterrows()]
        else:  # 列表
            train_texts = [format_sample(item) for item in self.train_dataset]

        # 处理验证集
        if hasattr(self.eval_dataset, 'iloc'):  # DataFrame
            eval_texts = [format_sample(row) for _, row in self.eval_dataset.iterrows()]
        else:  # 列表
            eval_texts = [format_sample(item) for item in self.eval_dataset]

        # 转换为 Dataset 对象
        self.train_dataset = Dataset.from_list(train_texts)
        self.eval_dataset = Dataset.from_list(eval_texts)

        # 分词函数（包含 label masking）
        def tokenize_function(examples):
            """对样本进行分词并设置 labels"""
            # 确保 examples["text"] 是列表
            texts = examples["text"]
            if isinstance(texts, str):
                texts = [texts]

            tokenized = self.tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors=None
            )

            # 初始化 labels，复制 input_ids
            input_ids = tokenized['input_ids']
            labels = []
            for i in range(len(input_ids)):
                # 深拷贝 input_ids 作为 labels
                labels.append(list(input_ids[i]))

            # 对每个样本进行 label masking
            for i in range(len(labels)):
                text = texts[i]
                # 找到 assistant 开始的位置
                assistant_start = text.find("<|im_start|>assistant\n")
                if assistant_start != -1:
                    # 计算 prompt 部分的 token 数量
                    prompt_text = text[:assistant_start]
                    prompt_tokens = self.tokenizer(
                        prompt_text,
                        add_special_tokens=False
                    )["input_ids"]
                    # 将 prompt 部分的 label 设置为 -100（不计算 loss）
                    prompt_len = min(len(prompt_tokens), max_length)
                    # 确保不越界
                    if prompt_len > 0:
                        labels[i][:prompt_len] = [-100] * prompt_len

            tokenized['labels'] = labels
            return tokenized

        # 对训练集和验证集进行分词
        self.train_dataset = self.train_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=100,
            remove_columns=["text"]
        )

        self.eval_dataset = self.eval_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=100,
            remove_columns=["text"]
        )

    def get_training_report(self) -> pd.Series:
        """
        获取训练报告

        Returns:
            包含训练配置和统计信息的 Series

        报告内容包括：
        - 模型名称、输出目录
        - LoRA 配置参数（r, lora_alpha, lora_dropout）
        - 训练参数（epoch, batch_size, learning_rate 等）
        - 数据集统计信息
        - 处理时间和训练时间
        """
        report = pd.Series(
            index=[
                "model_name",
                "output_dir",
                "r",
                "lora_alpha",
                "lora_dropout",
                "num_train_epochs",
                "per_device_train_batch_size",
                "gradient_accumulation_steps",
                "lr_scheduler_type",
                "fp16",
                "learning_rate",
                "dataset_size",
                "eval_size",
                "label_normal_count",
                "label_malicious_count",
                "process_time",
                "train_time"
            ],
            data=[
                self.model_name,
                self.training_args.output_dir,
                self.lora_config.r,
                self.lora_config.lora_alpha,
                self.lora_config.lora_dropout,
                self.training_args.num_train_epochs,
                self.training_args.per_device_train_batch_size,
                self.training_args.gradient_accumulation_steps,
                self.training_args.lr_scheduler_type,
                self.training_args.fp16,
                self.training_args.learning_rate,
                self.dataset_size,
                self.eval_size,
                self.label_normal_count,
                self.label_malicious_count,
                self.process_time,
                self.train_time
            ]
        )
        return report

    def train(
        self,
        max_length: int = DATA_CONFIG.max_length,
        format_type: str = "chat"
    ) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """
        训练模型

        Args:
            max_length: 最大序列长度，默认 512
            format_type: 格式类型，默认 "chat"

        Returns:
            训练后的分词器和模型

        训练流程：
        1. 处理数据集（格式化、分词、label masking）
        2. 添加 LoRA 适配器
        3. 启用梯度检查点
        4. 创建训练器并开始训练
        5. 保存模型和训练报告
        """
        logger.info("开始处理数据集...")
        begin = datetime.now()

        # 处理数据集
        self._process_dataset(max_length, format_type)

        self.process_time = datetime.now() - begin
        logger.info(f"数据处理完成，耗时 {self.process_time.total_seconds():.2f} 秒")

        logger.info("开始给模型添加 LoRA 适配器...")
        # 添加 LoRA 适配器
        self.model = get_peft_model(self.model, self.lora_config)
        logger.info("模型添加 LoRA 适配器完成")

        # 启用梯度检查点（节省显存）
        self.model.gradient_checkpointing_enable()

        # 打印可训练参数信息
        self.model.print_trainable_parameters()

        # 创建数据收集器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8,
        )

        # 检查设备
        logger.info(f"当前设备：{self.device}")
        if not torch.cuda.is_available():
            logger.warning("GPU 不可用，将使用 CPU 训练，这可能会非常慢")
            try:
                user_input = input("是否继续训练？（y/n）：")
                if user_input.lower() != "y":
                    logger.info("用户取消训练")
                    return self.tokenizer, self.model
            except KeyboardInterrupt:
                logger.info("用户中断操作")
                return self.tokenizer, self.model

        # 创建训练器
        self.trainer = Trainer(
            model=self.model,
            args=self.training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
            callbacks=[self.early_stop_callback]
        )

        logger.info("开始训练模型...")
        begin = datetime.now()

        # 开始训练
        self.trainer.train()

        self.train_time = datetime.now() - begin
        logger.info(f"模型训练完成，耗时 {self.train_time.total_seconds():.2f} 秒")

        # 保存微调后的模型
        self.model.save_pretrained(self.training_args.output_dir)
        self.tokenizer.save_pretrained(self.training_args.output_dir)
        logger.info(f"模型已保存至：{self.training_args.output_dir}")

        # 生成训练报告
        report = self.get_training_report()
        report_path = f"{DATA_CONFIG.lora_reports_dir}/lora_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        report.to_csv(report_path)
        logger.info(f"训练报告已保存至：{report_path}")

        return self.tokenizer, self.model

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        dataset: Union[pd.DataFrame, list],
        eval_size: float = DATA_CONFIG.eval_size,
        lora_config: Optional[Dict[str, Any]] = None,
        training_args: Optional[Dict[str, Any]] = None,
        instruction: str = BASE_INSTRUCTION
    ) -> 'ModelTrainer':
        """
        从预训练模型创建微调器

        Args:
            model_name_or_path: 模型名称（HuggingFace）或本地路径
            dataset: 训练数据集
            eval_size: 验证集比例
            lora_config: LoRA 配置参数
            training_args: 训练参数
            instruction: 指令提示词

        Returns:
            ModelTrainer 实例

        这是一个工厂方法，自动加载模型和分词器后创建微调器实例
        """
        model_name = model_name_or_path.split('/')[-1]

        logger.info(f"加载模型：{model_name_or_path}")
        begin = datetime.now()

        # 加载模型和分词器
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

        logger.info(f"模型加载完成，耗时：{datetime.now() - begin}")

        return cls(
            tokenizer=tokenizer,
            model=model,
            dataset=dataset,
            model_name=model_name,
            eval_size=eval_size,
            lora_config=lora_config,
            training_args=training_args,
            instruction=instruction
        )


