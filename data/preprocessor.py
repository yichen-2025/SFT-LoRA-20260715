"""
数据预处理模块

负责将原始网络流量数据集转换为模型可训练的格式
"""

import pandas as pd
from datetime import datetime
from typing import Optional, Tuple

from config import DATA_CONFIG
from prompts import BASE_INSTRUCTION, format_input_description


class DataPreprocessor:
    """
    数据预处理类

    负责将原始CSV格式的网络流量数据转换为
    instruction-input-output 格式的训练数据
    """

    def __init__(
        self,
        label_name: str = DATA_CONFIG.label_name,
        benign_label: str = DATA_CONFIG.benign_label,
        instruction: str = BASE_INSTRUCTION
    ):
        """
        初始化数据预处理类

        Args:
            label_name: 标签列名，默认 "Label"
            benign_label: 正常流量标签值，默认 "BENIGN"
            instruction: 指令提示词，默认使用基础指令
        """
        self.label_name = label_name
        self.benign_label = benign_label
        self.instruction = instruction

    def preprocess(
        self,
        file_name: str,
        save_file_name: Optional[str] = None
    ) -> pd.DataFrame:
        """
        将原始数据集转换为处理后的数据集

        Args:
            file_name: 原始数据集文件名（位于 raw_datasets/ 目录下）
            save_file_name: 保存的处理后数据集文件名，默认为自动生成

        Returns:
            处理后的数据集 DataFrame，包含 instruction、input、output 三列

        处理流程：
        1. 读取原始CSV文件
        2. 数据清洗（去重、去除空值、清理列名空格）
        3. 添加 instruction 列
        4. 将数值特征转换为自然语言描述，作为 input 列
        5. 将标签映射为 "正常流量" 或 "恶意流量"，作为 output 列
        6. 保存到 processed/ 目录
        """
        # 构建原始数据文件路径
        file_path = f"{DATA_CONFIG.raw_datasets_dir}/{file_name}"

        # 读取原始数据集
        df = pd.read_csv(file_path)

        # 数据清洗
        df = self._clean_data(df)

        # 添加 instruction 列
        df['instruction'] = self.instruction

        # 将数值特征转换为自然语言描述
        df['input'] = df.apply(format_input_description, axis=1)

        # 将标签映射为正常流量/恶意流量
        df['output'] = df[self.label_name].apply(
            lambda x: '正常流量' if x == self.benign_label else '恶意流量'
        )

        # 只保留需要的列
        df = df[['instruction', 'input', 'output']]

        # 保存处理后的数据集
        if save_file_name is None:
            save_file_name = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        save_path = f"{DATA_CONFIG.processed_dir}/{save_file_name}"
        df.to_csv(save_path, index=False)

        print(f"处理后的数据集已保存至: {save_path}")

        return df

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据清洗内部方法

        Args:
            df: 原始数据集

        Returns:
            清洗后的数据集

        清洗步骤：
        1. 去除空值行
        2. 去除重复行
        3. 清理列名中的空格
        """
        df = df.dropna()
        df = df.drop_duplicates()
        df.columns = df.columns.str.strip()
        return df

    def split_train_test(
        self,
        dataset: pd.DataFrame,
        test_size: float = DATA_CONFIG.test_size,
        random_state: int = DATA_CONFIG.random_state
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        划分训练集和测试集

        Args:
            dataset: 处理后的数据集
            test_size: 测试集比例，默认 0.2
            random_state: 随机种子，默认 42

        Returns:
            训练集和测试集 DataFrame

        注意：使用分层抽样，保证正负样本比例在训练集和测试集中一致
        """
        from sklearn.model_selection import train_test_split

        train_df, test_df = train_test_split(
            dataset,
            test_size=test_size,
            stratify=dataset['output'],
            random_state=random_state
        )

        # 保存训练集和测试集
        train_df.to_csv(
            f"{DATA_CONFIG.train_dir}/train_{len(train_df)}.csv",
            index=False
        )
        test_df.to_csv(
            f"{DATA_CONFIG.test_dir}/test_{len(test_df)}.csv",
            index=False
        )

        print(f"训练集已保存至: {DATA_CONFIG.train_dir}/train_{len(train_df)}.csv")
        print(f"测试集已保存至: {DATA_CONFIG.test_dir}/test_{len(test_df)}.csv")

        return train_df, test_df

    def shrink(
        self,
        dataset: pd.DataFrame,
        size_0: int,
        size_1: int,
        random_state: int = DATA_CONFIG.random_state
    ) -> pd.DataFrame:
        """
        从数据集中随机抽取指定数量的正负样本

        Args:
            dataset: 原始数据集
            size_0: 正常流量（label=0）样本数量
            size_1: 恶意流量（label=1）样本数量
            random_state: 随机种子，默认 42

        Returns:
            采样后的数据集，包含 size_0 个正常流量和 size_1 个恶意流量

        注意：采样后会打乱数据顺序
        """
        # 抽取正常流量样本
        label_0 = dataset[
            dataset['output'] == '正常流量'
        ].sample(size_0, random_state=random_state)

        # 抽取恶意流量样本
        label_1 = dataset[
            dataset['output'] == '恶意流量'
        ].sample(size_1, random_state=random_state)

        # 合并并打乱顺序
        result = pd.concat([label_0, label_1], axis=0)
        result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)

        return result


# 快捷函数
def preprocess(
    file_name: str,
    save_file_name: Optional[str] = None,
    label_name: str = DATA_CONFIG.label_name,
    benign_label: str = DATA_CONFIG.benign_label
) -> pd.DataFrame:
    """
    快捷预处理函数

    Args:
        file_name: 原始数据集文件名
        save_file_name: 保存的处理后数据集文件名
        label_name: 标签列名
        benign_label: 正常流量标签值

    Returns:
        处理后的数据集
    """
    preprocessor = DataPreprocessor(label_name=label_name, benign_label=benign_label)
    return preprocessor.preprocess(file_name, save_file_name)


def split_train_test(
    dataset: pd.DataFrame,
    test_size: float = DATA_CONFIG.test_size,
    random_state: int = DATA_CONFIG.random_state
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    快捷划分训练集和测试集函数

    Args:
        dataset: 处理后的数据集
        test_size: 测试集比例
        random_state: 随机种子

    Returns:
        训练集和测试集
    """
    preprocessor = DataPreprocessor()
    return preprocessor.split_train_test(dataset, test_size, random_state)


def shrink(
    dataset: pd.DataFrame,
    size_0: int,
    size_1: int,
    random_state: int = DATA_CONFIG.random_state
) -> pd.DataFrame:
    """
    快捷采样函数

    Args:
        dataset: 原始数据集
        size_0: 正常流量样本数量
        size_1: 恶意流量样本数量
        random_state: 随机种子

    Returns:
        采样后的数据集
    """
    preprocessor = DataPreprocessor()
    return preprocessor.shrink(dataset, size_0, size_1, random_state)