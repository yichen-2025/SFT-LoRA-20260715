# 大语言模型微调用于网络流量分类

基于 LoRA（Low-Rank Adaptation）技术，对大语言模型（如 Qwen 系列）进行高效微调，实现网络流量的恶意/正常分类。

---

## 目录

- [项目简介](#项目简介)
- [框架原理](#框架原理)
- [目录结构](#目录结构)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [模块说明](#模块说明)
- [配置说明](#配置说明)
- [代码修改指南](#代码修改指南)
- [常见问题](#常见问题)

---

## 项目简介

本项目将网络流量的数值特征转换为自然语言描述，利用大语言模型的文本理解能力进行恶意流量检测。通过 LoRA 技术高效微调模型，仅训练少量参数，显著降低显存占用。
本项目仅使用了文本描述模态，后续将尝试多模态融合。本项目可留作对比实验。

**核心功能**：
- 数据预处理：将网络流量特征转换为 instruction-input-output 格式
- 模型下载与管理：支持自动下载和加载 Qwen 系列模型
- LoRA 微调：高效微调大语言模型
- 模型评估：计算准确率、精确率、召回率、F1 值等指标
- 日志管理：统一的日志记录和管理

---

## 框架原理

### 技术架构
```plantuml
┌─────────────────────────────────────────────────────────────┐
│                      数据预处理层                           │
│  原始流量数据 → 特征清洗 → 数值转文本 → Instruction-Input-Output │
└─────────────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────────────┐
│                      模型微调层                             │
│  基座模型（Qwen） + LoRA 适配器 → 微调训练 → 保存 LoRA 权重      │
└─────────────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────────────┐
│                      模型评估层                             │
│  加载模型 + LoRA 适配器 → 推理预测 → 计算评估指标 → 生成报告      │
└─────────────────────────────────────────────────────────────┘
```
### 核心技术

1. **LoRA（Low-Rank Adaptation）**
   - 冻结基座模型参数，仅训练低秩矩阵
   - 大幅降低显存占用，加速训练
   - 生成的适配器文件体积小，便于部署

2. **特征转换**
   - 将网络流量的数值特征（如包大小、持续时间等）转换为自然语言描述
   - 示例：`平均包大小为 1500 字节，流量持续时间为 120 毫秒`

3. **Instruction Tuning**
   - 采用 instruction-input-output 格式组织训练数据
   - 模型学习根据指令和输入进行分类预测

---

## 目录结构
```plantuml
单模态微调/
├── config.py               # 全局配置文件（模型、训练、数据、生成参数）
├── prompts.py              # 提示词模板（指令、输入格式）
├── main.py                 # 项目主入口（统一工作流程）
├── data/                   # 数据模块
│   ├── init .py
│   └── preprocessor.py     # 数据预处理（清洗、特征转换、采样）
├── model/                  # 模型模块
│   ├── init .py
│   └── model_manager.py    # 模型下载、加载、保存
├── training/               # 训练模块
│   ├── init .py
│   └── trainer.py          # LoRA 微调训练逻辑
├── evaluation/             # 评估模块
│   ├── init .py
│   └── evaluator.py        # 模型推理、指标计算、报告生成
├── utils/                  # 工具模块
│   ├── init .py
│   └── logger.py           # 统一日志工具
├── logs/                   # 日志文件夹（自动生成）
│   ├── model_manager.log   # 模型管理日志
│   ├── fine-tune.log       # 微调训练日志
│   └── evaluation.log      # 评估测试日志
├── Qwen/                   # 模型文件夹（自动生成）
│   └── Qwen2.5-1.5B-Instruct/  # 下载的基座模型
├── raw_datasets/           # 原始数据集文件夹
│   └── *.csv               # 原始网络流量数据
├── processed/              # 处理后数据集文件夹（自动生成）
├── train/                  # 训练集文件夹
├── test/                   # 测试集文件夹
├── results/                # 预测结果文件夹（自动生成）
├── lora_reports/           # 训练报告文件夹（自动生成）
└── test_reports/           # 评估报告文件夹（自动生成）
```

---

## 环境准备

### 依赖安装

#### 方式一：使用 requirements.txt（推荐）

```bash
# 1. 创建并激活虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 2. 安装基础依赖（不含 PyTorch）
pip install -r requirements.txt

# 3. 根据 CUDA 版本安装 PyTorch
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# CPU 版本（仅用于测试，训练速度极慢）
pip install torch torchvision torchaudio
```

#### 方式二：使用 Conda 环境

```bash
# 创建并激活 Conda 环境
conda create -n llm-traffic python=3.10
conda activate llm-traffic

# 安装 PyTorch（根据 CUDA 版本选择）
# CUDA 11.8
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
# CUDA 12.1
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# 安装其他依赖
pip install -r requirements.txt
```

### 硬件要求

- **GPU**：建议使用 NVIDIA GPU（显存 ≥ 8GB）
- **CUDA**：已安装 CUDA 11.8+
- **内存**：建议 ≥ 16GB

### 网络设置

项目默认使用 HuggingFace 镜像源，无需额外配置。

---

## 快速开始

### 步骤 1：下载模型

```python
from model import load_model

# 下载 Qwen2.5-1.5B-Instruct 模型
load_model(
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    save_path="Qwen/Qwen2.5-1.5B-Instruct"
)
```
在`main.py`运行：
```python
download_model("Qwen/Qwen2.5-1.5B-Instruct")
```

运行完成后，模型文件保存在 `Qwen/Qwen2.5-1.5B-Instruct/` 目录下。

### 步骤 2：预处理数据

```python
from data import preprocess

# 处理原始数据集
preprocess(
    file_name="Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    save_file_name="processed/dataset_0.csv",
    label_name="Label",
    benign_label="BENIGN"
)
```
在`main.py`运行：
```python
preprocess_data("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
```
处理后的数据集包含 `instruction`、`input`、`output` 三列。

### 步骤 3：划分训练集和测试集

```python
import pandas as pd
from data import shrink

# 读取处理后的数据集
df = pd.read_csv("processed/dataset_0.csv")

# 抽取训练集（500条正常流量 + 500条恶意流量）
train_df = shrink(df, train_size_0=500, train_size_1=500, random_state=42)
train_df.to_csv("train/train_1000.csv", index=False)

# 从剩余数据中抽取测试集（200条正常流量 + 200条恶意流量）
remaining_df = df[~df.index.isin(train_df.index)]
test_df = shrink(remaining_df, test_size_0=200, test_size_1=200, random_state=42)
test_df.to_csv("test/test_400.csv", index=False)
```
在`main.py`运行：
```python
df = pd.read_csv(f"{DATA_CONFIG.processed_dir}/dataset_0.csv")  # 替换为在processed文件夹下的实际文件名
prepare_train_test(df, train_size_0=500, train_size_1=500,test_size_0=200,test_size_1=200,random_state=42)
```
生成的训练集保存在 `train/` 目录，测试集保存在 `test/` 目录。

### 步骤 4：微调模型

```python
from training import ModelTrainer
import pandas as pd

# 加载训练集
train_df = pd.read_csv("train/train_1000.csv")

# 创建训练器并开始微调
tuner = ModelTrainer.from_pretrained(
    model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
    dataset=train_df,
    eval_size=0.2
)

tuner.train()
```
在`main.py`运行：
```python
fine_tune_model(
    model_path="Qwen/qwen2.5-1.5b-instruct",
    train_file_path="train/train_1000.csv"
)
```
微调完成后：
- LoRA 适配器保存在 `Qwen/fine-tuned-qwen2.5-1.5b-instruct-xxx/` 目录
- **微调报告**（包含秩、学习率、训练轮次等）保存在 `lora_reports/` 目录

### 步骤 5：评估模型

```python
from evaluation import ModelEvaluator

# 创建评估器并执行评估
evaluator = ModelEvaluator(
    model_file_path="Qwen/Qwen2.5-1.5B-Instruct",
    test_file_path="test/test_400.csv",
    lora_adapter_path="Qwen/fine-tuned-qwen2.5-1.5b-instruct-xxx"   
)

results, metrics_report = evaluator.execute()
```
在`main.py`运行：
```python
evaluate_model(
    model_path="Qwen/Qwen2.5-1.5B-Instruct",
    test_file_path="test/test_400.csv",
    lora_adapter_path="Qwen/fine-tuned-qwen2.5-1.5b-instruct-xxx"   # 替换为Qwen文件夹下的实际路径
)
```
评估完成后：
- 预测结果保存在 `results/` 目录
- **测试报告**（包含以下指标）保存在 `test_reports/` 目录：
  - `accuracy`：准确率
  - `precision`：精确率
  - `recall`：召回率
  - `f1-score`：F1 分数

---

## 模块说明

### 1. 配置模块（config.py）

定义全局配置参数，使用 dataclass 组织：

- **ModelConfig**：模型名称、设备设置
- **LoraConfig**：LoRA 参数（r、alpha、dropout）
- **TrainingConfig**：训练参数（epoch、batch_size、learning_rate）
- **DataConfig**：数据路径配置
- **GenerationConfig**：推理生成参数

### 2. 提示词模块（prompts.py）

统一管理所有提示词模板：

- **BASE_INSTRUCTION**：基础指令提示词
- **CHAIN_OF_THOUGHT_INSTRUCTION**：思维链指令提示词
- **format_chat_prompt()**：格式化聊天模板

### 3. 数据模块（data/preprocessor.py）

负责数据预处理：

- **DataPreprocessor**：数据清洗、特征转换、数据集划分
- **preprocess()**：处理原始数据，生成 instruction-input-output 格式
- **split_train_test()**：划分训练集和测试集
- **shrink()**：从大数据集中采样小样本

### 4. 模型模块（model/model_manager.py）

管理模型的下载、加载和保存：

- **ModelManager**：模型管理类
- **load_model()**：下载或加载模型
- **save_model()**：保存模型

### 5. 训练模块（training/trainer.py）

实现 LoRA 微调逻辑：

- **ModelTrainer**：模型训练类
- **from_pretrained()**：从预训练模型初始化
- **train()**：执行微调训练
- **tokenize_function()**：分词和 label masking
- **get_training_report()**：生成**微调报告**（包含秩、学习率、训练轮次等配置参数）

训练完成后，微调报告保存在 `lora_reports/` 目录。

### 6. 评估模块（evaluation/evaluator.py）

负责模型推理和性能评估：

- **ModelEvaluator**：模型评估类
- **predict()**：批量预测测试数据
- **get_metrics_report()**：计算评估指标（accuracy、precision、recall、f1-score）
- **execute()**：执行完整评估流程

评估完成后，测试报告保存在 `test_reports/` 目录。

### 7. 工具模块（utils/logger.py）

提供统一的日志工具：

- **get_logger()**：获取配置好的日志记录器
- 支持同时输出到控制台和文件
- 日志文件自动保存到 `logs/` 目录

---

## 配置说明

### 修改配置参数

所有配置参数都在 `config.py` 文件中：

```python
# 修改模型配置
MODEL_CONFIG.model_name = "Qwen/Qwen2.5-7B-Instruct"  # 使用更大的模型

# 修改 LoRA 配置
LORA_CONFIG.r = 32          # 增大秩
LORA_CONFIG.lora_alpha = 64 # 增大 alpha

# 修改训练配置
TRAINING_CONFIG.num_train_epochs = 5  # 增加训练轮数
TRAINING_CONFIG.per_device_train_batch_size = 8  # 增大批次大小

# 修改数据路径
DATA_CONFIG.raw_datasets_dir = "custom_datasets"  # 自定义数据集路径

# 修改生成配置
GENERATION_CONFIG.temperature = 0.7  # 调整温度系数
GENERATION_CONFIG.max_new_tokens = 32  # 调整最大生成长度
```

---

## 代码修改指南

### 1. 修改提示词

编辑 `prompts.py` 文件：

```python
# 修改基础指令
BASE_INSTRUCTION = """你是一个专业的网络安全专家..."""

# 添加新的提示词模板
CUSTOM_INSTRUCTION = """你的新指令内容..."""
```

### 2. 修改特征转换逻辑

编辑 `data/preprocessor.py` 文件中的 `format_input_description()` 函数：

```python
def format_input_description(row):
    """自定义特征描述格式"""
    description = f"""流量持续时间: {row['Duration']}秒
源IP: {row['Source IP']}
目的IP: {row['Destination IP']}
"""
    return description
```

### 3. 修改 LoRA 配置

编辑 `config.py` 文件中的 `LoraConfig`：

```python
LORA_CONFIG = LoraConfig(
    r=16,                      # 秩，越大表达能力越强
    lora_alpha=32,             # alpha，通常是 r 的 2 倍
    lora_dropout=0.1,          # dropout 率
    bias="none",               # bias 类型
    task_type="CAUSAL_LM",     # 任务类型
    target_modules=[           # 目标模块
        "q_proj", "k_proj", 
        "v_proj", "o_proj"
    ]
)
```

### 4. 修改训练参数

编辑 `config.py` 文件中的 `TrainingConfig`：

```python
TRAINING_CONFIG = TrainingConfig(
    num_train_epochs=3,               # 训练轮数
    per_device_train_batch_size=4,    # 训练批次大小
    per_device_eval_batch_size=4,     # 验证批次大小
    learning_rate=2e-4,               # 学习率
    weight_decay=0.01,                # 权重衰减
    logging_steps=10,                 # 日志记录间隔
    evaluation_strategy="epoch",      # 评估策略
    save_strategy="epoch",            # 保存策略
    load_best_model_at_end=True,      # 加载最佳模型
    metric_for_best_model="eval_loss" # 最优模型指标
)
```

### 5. 修改评估指标

编辑 `evaluation/evaluator.py` 文件中的 `get_metrics_report()` 方法：

```python
def get_metrics_report(self):
    """自定义评估指标"""
    # 添加新的指标计算
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(self.result['label'], self.result['response'])
    
    metrics_report = pd.Series(
        index=[..., "auc"],  # 添加新指标
        data=[..., auc]      # 添加指标值
    )
    return metrics_report
```

### 6. 修改日志配置

编辑 `utils/logger.py` 文件：

```python
def get_logger(name, log_file=None, level=logging.INFO):
    """自定义日志配置"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 修改日志格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # 修改日志级别
    logger.setLevel(logging.DEBUG)  # 改为 DEBUG 级别
    ...
```

---

## 常见问题

### Q1：CUDA 显存不足怎么办？

**解决方案**：
1. 减小 `per_device_train_batch_size`（如改为 2 或 1）
2. 使用更小的模型（如 Qwen2.5-1.5B 而非 7B）
3. 启用梯度检查点（代码中已默认启用）
4. 减小 `max_length` 参数

### Q2：训练过程中出现 NaN loss？

**解决方案**：
1. 减小学习率（如从 2e-4 改为 1e-4）
2. 检查数据集中是否有异常值
3. 确保标签值只有 "正常流量" 和 "恶意流量" 两种

### Q3：微调后的模型准确率反而下降？

**解决方案**：
1. 增加训练数据量
2. 调整提示词，引入思维链
3. 增加训练轮数
4. 调整 LoRA 参数（增大 r 值）

### Q4：如何使用其他数据集？

**步骤**：
1. 将新数据集放在 `raw_datasets/` 目录
2. 在 `data/preprocessor.py` 中修改特征转换逻辑
3. 修改 `config.py` 中的标签列名和正常流量标签值
4. 重新运行预处理和训练流程

---