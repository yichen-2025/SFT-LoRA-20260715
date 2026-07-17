"""
项目主入口文件

提供模型下载、数据预处理、微调训练和评估测试的统一入口

使用示例：
    # 1. 下载模型
    download_model()

    # 2. 预处理数据
    preprocess_data()

    # 3. 微调模型
    fine_tune_model()

    # 4. 评估模型
    evaluate_model()
"""

import os

# 设置 CUDA 调试环境变量（帮助定位 CUDA 错误）
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

# 设置 HuggingFace 镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pandas as pd

from config import DATA_CONFIG, init_directories
from model import load_model
from data import preprocess, split_train_test, shrink
from training import ModelTrainer
from evaluation import ModelEvaluator


def download_model(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    save_path: str = None
) -> None:
    """
    下载大语言模型

    Args:
        model_name: 模型名称，如 "Qwen/Qwen2.5-1.5B-Instruct" 或 "Qwen/Qwen3-1.7B"
        save_path: 模型保存路径，默认为自动生成（Qwen/模型名）

    示例:
        download_model("Qwen/Qwen2.5-1.5B-Instruct")
    """
    print(f"开始下载模型: {model_name}")
    tokenizer, model = load_model(model_name, save_path)
    print(f"模型下载完成，已保存至: {save_path or f'Qwen/{model_name.split("/")[-1]}'}")


def preprocess_data(
    file_name: str = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    save_file_name: str = None,
    label_name: str = "Label",
    benign_label: str = "BENIGN"
) -> pd.DataFrame:
    """
    处理数据集

    将原始CSV数据集中的数值特征转换为自然语言描述
    生成 instruction-input-output 格式的训练数据

    Args:
        file_name: 原始数据集文件名（位于 raw_datasets/ 目录下）
        save_file_name: 保存的处理后数据集文件名
        label_name: 标签列名
        benign_label: 正常流量标签值

    Returns:
        处理后的数据集 DataFrame

    示例:
        df = preprocess_data("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
    """
    print(f"开始处理数据集: {file_name}")
    df = preprocess(file_name, save_file_name, label_name, benign_label)
    print(f"数据集处理完成，共 {len(df)} 条数据")
    print(f"正常流量: {sum(df['output'] == '正常流量')} 条")
    print(f"恶意流量: {sum(df['output'] == '恶意流量')} 条")
    return df


def prepare_train_test(
    df: pd.DataFrame,
    train_size_0: int = 500,
    train_size_1: int = 500,
    test_size_0: int = 200,
    test_size_1: int = 200,
    random_state: int = DATA_CONFIG.random_state
) -> None:
    """
    准备训练集和测试集

    从处理后的数据集抽取指定数量的正负样本，分别保存到 train/ 和 test/ 目录

    Args:
        df: 处理后的数据集
        train_size_0: 训练集中正常流量样本数
        train_size_1: 训练集中恶意流量样本数
        test_size_0: 测试集中正常流量样本数
        test_size_1: 测试集中恶意流量样本数
        random_state: 随机种子

    示例:
        df = pd.read_csv("processed/dataset_xxx.csv")
        prepare_train_test(df, train_size_0=500, train_size_1=500)
    """
    print("开始准备训练集和测试集...")

    # 抽取训练集
    train_df = shrink(df, train_size_0, train_size_1, random_state)
    train_df.to_csv(f"{DATA_CONFIG.train_dir}/train_{len(train_df)}.csv", index=False)
    print(f"训练集已保存至: {DATA_CONFIG.train_dir}/train_{len(train_df)}.csv")
    print(f"  - 正常流量: {sum(train_df['output'] == '正常流量')} 条")
    print(f"  - 恶意流量: {sum(train_df['output'] == '恶意流量')} 条")

    # 剩余数据中抽取测试集
    remaining_df = df[~df.index.isin(train_df.index)]
    test_df = shrink(remaining_df, test_size_0, test_size_1, random_state)
    test_df.to_csv(f"{DATA_CONFIG.test_dir}/test_{len(test_df)}.csv", index=False)
    print(f"测试集已保存至: {DATA_CONFIG.test_dir}/test_{len(test_df)}.csv")
    print(f"  - 正常流量: {sum(test_df['output'] == '正常流量')} 条")
    print(f"  - 恶意流量: {sum(test_df['output'] == '恶意流量')} 条")


def fine_tune_model(
    model_path: str = "Qwen/qwen2.5-1.5b-instruct",
    train_file_path: str = None,
    eval_size: float = DATA_CONFIG.eval_size,
    lora_config: dict = None,
    training_args: dict = None
) -> None:
    """
    使用 LoRA 微调模型

    Args:
        model_path: 基础模型路径
        train_file_path: 训练集文件路径
        eval_size: 验证集比例
        lora_config: LoRA 配置参数
        training_args: 训练参数

    示例:
        fine_tune_model(
            model_path="Qwen/qwen2.5-1.5b-instruct",
            train_file_path="train/train_1000.csv"
        )
    """
    # 如果未指定训练集路径，自动查找最新的训练集
    if train_file_path is None:
        import os
        train_files = sorted([f for f in os.listdir(DATA_CONFIG.train_dir) if f.startswith("train_")])
        if not train_files:
            raise FileNotFoundError("训练集不存在，请先运行 prepare_train_test()")
        train_file_path = f"{DATA_CONFIG.train_dir}/{train_files[-1]}"

    print(f"开始微调模型: {model_path}")
    print(f"训练集: {train_file_path}")

    # 加载训练集
    train_df = pd.read_csv(train_file_path)

    # 创建微调器并训练
    tuner = ModelTrainer.from_pretrained(
        model_name_or_path=model_path,
        dataset=train_df,
        eval_size=eval_size,
        lora_config=lora_config,
        training_args=training_args
    )

    tokenizer, model = tuner.train()
    print(f"模型微调完成，已保存至: {tuner.training_args.output_dir}")


def evaluate_model(
    model_path: str = "Qwen/qwen2.5-1.5b-instruct",
    test_file_path: str = None,
    lora_adapter_path: str = None
) -> None:
    """
    评估模型性能

    Args:
        model_path: 基础模型路径
        test_file_path: 测试集文件路径
        lora_adapter_path: LoRA 适配器路径（微调后使用）

    示例:
        # 评估原始模型
        evaluate_model("Qwen/qwen2.5-1.5b-instruct", "test/test_400.csv")

        # 评估微调后的模型
        evaluate_model(
            model_path="Qwen/qwen2.5-1.5b-instruct",
            test_file_path="test/test_400.csv",
            lora_adapter_path="Qwen/fine-tuned-qwen2.5-1.5b-instruct-xxx"
        )
    """
    # 如果未指定测试集路径，自动查找最新的测试集
    if test_file_path is None:
        import os
        test_files = sorted([f for f in os.listdir(DATA_CONFIG.test_dir) if f.startswith("test_")])
        if not test_files:
            raise FileNotFoundError("测试集不存在，请先运行 prepare_train_test()")
        test_file_path = f"{DATA_CONFIG.test_dir}/{test_files[-1]}"

    print(f"开始评估模型: {model_path}")
    print(f"测试集: {test_file_path}")
    if lora_adapter_path:
        print(f"LoRA 适配器: {lora_adapter_path}")

    # 创建评估器并执行评估
    evaluator = ModelEvaluator(
        model_file_path=model_path,
        test_file_path=test_file_path,
        lora_adapter_path=lora_adapter_path
    )

    results, metrics_report = evaluator.execute()

    # 打印关键指标
    print("\n=== 评估结果 ===")
    print(f"准确率: {metrics_report['accuracy']:.4f}")
    print(f"精确率: {metrics_report['precision']:.4f}")
    print(f"召回率: {metrics_report['recall']:.4f}")
    print(f"F1 值: {metrics_report['f1']:.4f}")
    print(f"平均推理时间: {metrics_report['avg_time']:.4f} 秒/条")
    print(f"总推理时间: {metrics_report['total_time']:.2f} 秒")


def main():
    """
    主函数

    提供完整的工作流程示例：
    1. 初始化目录结构
    2. 下载模型（首次运行）
    3. 预处理数据
    4. 准备训练集和测试集
    5. 微调模型
    6. 评估模型

    用户可以根据需要注释掉不需要的步骤
    """
    print("主函数开始执行")

    # 初始化目录结构
    init_directories()

    # ============== 步骤 1: 下载模型（首次运行需要） ==============
    # download_model("Qwen/Qwen2.5-1.5B-Instruct")

    # ============== 步骤 2: 预处理数据 ==============
    # df = preprocess_data("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

    # ============== 步骤 3: 准备训练集和测试集 ==============
    # df = pd.read_csv(f"{DATA_CONFIG.processed_dir}/dataset_xxx.csv")  # 替换为实际文件名
    # prepare_train_test(df, train_size_0=500, train_size_1=500,test_size_0=200,test_size_1=200,random_state=42)

    # ============== 步骤 4: 微调模型 ==============
    # fine_tune_model(
    #     model_path="Qwen/qwen2.5-1.5b-instruct",
    #     train_file_path="train/train_1000.csv"
    # )

    # ============== 步骤 5: 评估模型 ==============
    # evaluate_model(
    #     model_path="Qwen/qwen2.5-1.5b-instruct",
    #     test_file_path="test/test_400.csv",
    #     lora_adapter_path=None
    # )



if __name__ == "__main__":
    main()