"""
评估模块

负责模型的推理预测和性能评估
"""

import os

# 设置 HuggingFace 镜像源（必须在导入 transformers 之前设置）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


from datetime import datetime
from typing import Optional, Tuple

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from config import (
    MODEL_CONFIG,
    DATA_CONFIG,
    GENERATION_CONFIG
)
from prompts import BASE_INSTRUCTION
from utils.logger import get_logger


# 获取日志记录器
logger = get_logger(__name__, log_file="evaluation")


class ModelEvaluator:
    """
    模型评估类

    负责加载模型、执行推理预测、计算评估指标并生成报告
    """

    # 标签常量
    LABEL_NAME = "output"
    LABEL_NORMAL = "正常流量"
    LABEL_MALICIOUS = "恶意流量"

    def __init__(
        self,
        model_file_path: str,
        test_file_path: str,
        lora_adapter_path: Optional[str] = None,
        system_prompt: str = BASE_INSTRUCTION,
        label_name: str = LABEL_NAME
    ):
        """
        初始化模型评估器

        Args:
            model_file_path: 基础模型文件路径
            test_file_path: 测试数据集文件路径
            lora_adapter_path: LoRA 适配器路径（微调后使用）
            system_prompt: 系统提示词
            label_name: 标签列名

        Raises:
            FileNotFoundError: 如果模型文件或测试数据集不存在
        """
        self.system_prompt = system_prompt
        self.label_name = label_name

        # 加载测试数据集
        self._load_test_dataset(test_file_path)

        # 初始化结果字典
        self.result = {
            'label': [],
            'response': [],
            'model_response': [],
            'time': []
        }

        # 将标签转换为数字格式
        self._convert_labels()

        # 加载模型
        self._load_model(model_file_path, lora_adapter_path)

    def _load_test_dataset(self, test_file_path: str) -> None:
        """
        加载测试数据集

        Args:
            test_file_path: 测试数据集文件路径

        Raises:
            FileNotFoundError: 如果测试数据集不存在
        """
        if not os.path.exists(test_file_path):
            raise FileNotFoundError(f"测试数据集不存在: {test_file_path}")

        self.dataset = pd.read_csv(test_file_path)
        logger.info(f"测试数据集加载完成，共 {len(self.dataset)} 条数据")

    def _convert_labels(self) -> None:
        """
        将标签转换为数字格式

        正常流量 -> 0
        恶意流量 -> 1
        """
        for label in self.dataset[self.label_name]:
            self.result['label'].append(self._response_map(label))

    def _load_model(
        self,
        model_file_path: str,
        lora_adapter_path: Optional[str]
    ) -> None:
        """
        加载模型

        Args:
            model_file_path: 基础模型文件路径
            lora_adapter_path: LoRA 适配器路径

        Raises:
            FileNotFoundError: 如果模型文件不存在
        """
        if not os.path.exists(model_file_path):
            raise FileNotFoundError(f"模型文件不存在: {model_file_path}")

        self.model_name = model_file_path.split('/')[-1]
        self.lora_adapter_name = None

        logger.info(f"开始加载模型: {self.model_name}")

        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_file_path)

        # 设置 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载基础模型
        self.model = AutoModelForCausalLM.from_pretrained(model_file_path)

        # 加载 LoRA 适配器（如果提供）
        if lora_adapter_path:
            self.lora_adapter_name = lora_adapter_path.split('/')[-1]
            self.model = PeftModel.from_pretrained(self.model, lora_adapter_path)
            logger.info(f"已加载 LoRA 适配器: {self.lora_adapter_name}")

        # 确定设备
        self.device = torch.device(
            MODEL_CONFIG.device if torch.cuda.is_available() else "cpu"
        )
        self.model = self.model.to(self.device)

        logger.info(f"模型加载完成: {self.model_name}")
        logger.info(f"模型设备: {self.device}")

        # GPU 不可用时的提示
        if not torch.cuda.is_available():
            logger.warning("当前环境不支持 GPU，将使用 CPU 进行推理")
            try:
                user_input = input("是否继续？(y/n): ")
                if user_input.lower() != "y":
                    logger.info("用户取消预测")
                    exit(0)
            except KeyboardInterrupt:
                logger.info("用户中断操作")
                exit(0)

    @staticmethod
    def _response_map(label: str) -> int:
        """
        将标签字符串映射为数字

        Args:
            label: 标签字符串

        Returns:
            0 表示正常流量，1 表示恶意流量，-1 表示无法识别
        """
        if "正常" in label:
            return 0
        elif "恶" in label:
            return 1
        else:
            return -1

    def _response_processing(self, response: str) -> str:
        """
        对模型回复进行清理

        Args:
            response: 模型原始回复

        Returns:
            清理后的回复（去除特殊标记和多余内容）

        清理步骤：
        1. 去除 assistant 标记之前的内容
        2. 去除特殊 token（如 <|im_start|>, <|im_end|>）
        3. 处理思维链格式（提取 </think> 之后的内容）
        """
        # 去除 assistant 标记之前的内容
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()

        # 去除特殊 token
        response = response.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()

        # 处理思维链格式
        if "<think>" in response:
            if "</think>" in response:
                response = response.split("</think>")[-1].strip()
            else:
                response = response.split("<think>")[-1].strip()

        return response

    def send_prompt(self, prompt: str) -> str:
        """
        发送提示词到模型并获取回复

        Args:
            prompt: 输入的提示词

        Returns:
            清理后的模型回复

        生成配置：
        - max_new_tokens: 最大生成长度
        - do_sample: 是否采样
        - temperature: 温度系数
        - top_p: Top-P 采样参数
        - repetition_penalty: 重复惩罚
        """
        # 构建消息
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]

        # 应用聊天模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        # 分词
        inputs = self.tokenizer(
            text,
            return_tensors="pt"
        )

        # 移动到设备
        inputs = inputs.to(self.device)

        # 生成回复（禁用梯度计算以节省内存）
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=GENERATION_CONFIG.max_new_tokens,
                do_sample=GENERATION_CONFIG.do_sample,
                temperature=GENERATION_CONFIG.temperature,
                top_p=GENERATION_CONFIG.top_p,
                repetition_penalty=GENERATION_CONFIG.repetition_penalty,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # 解码回复
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 清理回复
        response = self._response_processing(response)

        logger.info(f"模型清理后的回复: {response}")

        return response

    def predict(self) -> pd.DataFrame:
        """
        对测试数据集进行批量预测

        Returns:
            包含预测结果的 DataFrame

        预测结果包含：
        - label: 原始标签
        - response: 模型预测的数字标签
        - model_response: 模型原始回复
        - time: 每条数据的推理时间
        """
        self.result['response'] = []
        self.result['model_response'] = []
        self.result['time'] = []

        for i, prompt in enumerate(self.dataset['input']):
            logger.info(f"开始处理第 {i} 条数据")
            begin = datetime.now()

            # 获取模型回复
            model_response = self.send_prompt(prompt)

            # 记录结果
            self.result['model_response'].append(model_response)
            self.result['response'].append(self._response_map(model_response))

            # 记录耗时
            end = datetime.now()
            elapsed_time = (end - begin).total_seconds()
            self.result['time'].append(elapsed_time)

            logger.info(f"第 {i} 条数据处理耗时: {elapsed_time:.4f} 秒")

        logger.info("所有数据处理完成")

        return pd.DataFrame(self.result)

    def get_metrics_report(self) -> pd.Series:
        """
        获取模型在测试数据集上的指标报告

        Returns:
            包含评估指标的 Series

        指标包括：
        - 模型名称、LoRA 适配器名称
        - 测试集大小、各类别样本数
        - 混淆矩阵（TP, TN, FP, FN）
        - 准确率、精确率、召回率、F1 值
        - 总耗时、平均耗时
        """
        # 计算混淆矩阵
        cm = confusion_matrix(self.result['label'], self.result['response'])

        # 构建指标报告
        metrics_report = pd.Series(
            index=[
                "model_name",
                "lora_adapter_name",
                "test_size",
                "label_normal_count",
                "label_malicious_count",
                "response_normal_count",
                "response_malicious_count",
                "response_error_count",
                "TP",
                "TN",
                "FP",
                "FN",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "total_time",
                "avg_time",
            ],
            data=[
                self.model_name,
                self.lora_adapter_name,
                len(self.dataset),
                self.result['label'].count(0),
                self.result['label'].count(1),
                self.result['response'].count(0),
                self.result['response'].count(1),
                self.result['response'].count(-1),
                cm[0, 0],  # TP: 正常流量预测为正常流量
                cm[1, 1],  # TN: 恶意流量预测为恶意流量
                cm[0, 1],  # FP: 正常流量预测为恶意流量
                cm[1, 0],  # FN: 恶意流量预测为正常流量
                accuracy_score(self.result['label'], self.result['response']),
                precision_score(self.result['label'], self.result['response'], zero_division=0),
                recall_score(self.result['label'], self.result['response'], zero_division=0),
                f1_score(self.result['label'], self.result['response'], zero_division=0),
                sum(self.result['time']),
                sum(self.result['time']) / len(self.result['time']),
            ]
        )

        return metrics_report

    def execute(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        执行完整的评估流程

        Returns:
            预测结果 DataFrame 和指标报告 Series

        执行流程：
        1. 对测试集进行批量预测
        2. 保存预测结果到 results/ 目录
        3. 计算评估指标
        4. 保存指标报告到 test_reports/ 目录
        """
        # 执行预测
        results = self.predict()

        # 保存预测结果
        result_file_path = f"{DATA_CONFIG.results_dir}/result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results.to_csv(result_file_path, index=False)
        logger.info(f"预测结果已保存至: {result_file_path}")

        # 计算并保存指标报告
        metrics_report = self.get_metrics_report()
        report_file_path = f"{DATA_CONFIG.test_reports_dir}/metrics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        metrics_report.to_csv(report_file_path, encoding="utf-8")
        logger.info(f"指标报告已保存至: {report_file_path}")

        return results, metrics_report


