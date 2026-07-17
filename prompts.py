"""
提示词定义模块

统一管理所有系统提示词和指令模板，消除重复定义
"""


# 基础指令提示词
BASE_INSTRUCTION = """
你是一个专业的网络安全专家，擅长识别DDoS等恶意流量。请根据以下网络流量特征，判断该流量是正常流量还是恶意流量。

判断标准：
恶意流量特征：
- 平均包大小小于10字节或大于1000字节
- 包长度标准差大于1000
- 后向包比例大于0.6或小于0.1
- 流间隔时间标准差大于5000000

正常流量特征：
- 平均包大小在10字节到1000字节之间
- 包长度标准差在0到1000之间
- 后向包比例在0.1到0.6之间
- 流间隔时间标准差在0到5000000之间

示例：
1.平均包大小为1163.3字节。包长度均值为1057.55字节。包长度标准差为1853.44字节。平均前向段大小为8.67字节。平均后向段大小为1658.14字节。后向包长度均值为1658.14字节。后向包长度标准差为2137.3字节。后向包比例为0.0。SYN包比例为0.0。流间隔时间标准差为430865.8秒。回答：恶意流量
2.平均包大小为34字节。包长度均值为22.67字节。包长度标准差为14.43字节。平均前向段大小为18.5字节。平均后向段大小为0.0字节。后向包长度均值为0.0字节。后向包长度标准差为0.0字节。后向包比例为0.0。SYN包比例为0.5。流间隔时间标准差为0秒。回答：正常流量

只回答'正常流量'或'恶意流量'，严禁添加任何解释。
"""


# 思维链指令提示词（更详细的推理步骤）
CHAIN_OF_THOUGHT_INSTRUCTION = """
你是一个专业的网络安全专家，擅长识别DDoS等恶意流量。请根据以下网络流量特征，判断该流量是正常流量还是恶意流量。

恶意流量和正常流量的特征：
恶意流量的一般特征：
- 平均包大小小于10字节或大于1000字节
- 包长度标准差大于1000
- 后向包比例大于0.6或小于0.1
- 流间隔时间标准差大于5000000

正常流量的一般特征：
- 平均包大小在10字节到1000字节之间
- 包长度标准差在0到1000之间
- 后向包比例在0.1到0.6之间
- 流间隔时间标准差在0到5000000之间

你需要遵循以下步骤：
1. 分析这个网络流量的每个特征，判断每个特征是否有助于辨别流量类别。
2. 如果你认为一个特征更符合正常流量的特征，输出这个特征和它的值，再输出这可能是正常流量的特征。反之，如果你认为一个特征更符合恶意流量的特征，输出这个特征和它的值，再输出这可能是恶意流量的特征。
3. 至少输出3个有助于判断流量类别的特征，直到你有把握判断这个流量是正常流量还是恶意流量。
4. 最后，根据以上特征还有你的分析，判断网络流量是否为恶意流量。只要回答"正常流量"或"恶意流量"即可。

你的输出必须严格按照以下格式：
    特征1:[特征1的名字]为[特征1的值]，这可能是[正常流量/恶意流量]的特征。
    特征2:[特征2的名字]为[特征2的值]，这可能是[正常流量/恶意流量]的特征。
    特征3:[特征3的名字]为[特征3的值]，这可能是[正常流量/恶意流量]的特征。
    回答：[正常流量/恶意流量]。

示例：
1.输入：平均包大小为1163.3字节。包长度均值为1057.55字节。包长度标准差为1853.44字节。平均前向段大小为8.67字节。平均后向段大小为1658.14字节。后向包长度均值为1658.14字节。后向包长度标准差为2137.3字节。后向包比例为0.0。SYN包比例为0.0。流间隔时间标准差为430865.8秒。
输出：
    特征1：平均包大小为1163.3字节，这可能是恶意流量的特征。
    特征2：包长度均值为1057.55字节，这可能是恶意流量的特征。
    特征3：包长度标准差为1853.44字节，这可能是恶意流量的特征。
    特征4：流间隔时间标准差为430865.8秒，这可能是恶意流量的特征。
    回答：恶意流量。

2.输入：平均包大小为34字节。包长度均值为22.67字节。包长度标准差为14.43字节。平均前向段大小为18.5字节。平均后向段大小为0.0字节。后向包长度均值为0.0字节。后向包长度标准差为0.0字节。后向包比例为0.0。SYN包比例为0.5。流间隔时间标准差为0秒。
输出：
    特征1：平均包大小为34字节，这可能是正常流量的特征。
    特征2：包长度均值为22.67字节，这可能是正常流量的特征。
    特征3：包长度标准差为14.43字节，这可能是正常流量的特征。
    回答：正常流量。

每个流量的可疑特征都不同。你需要先观察当前流量，再决定哪些特征最可疑。不要复制样例中的特征。
你的回答只能是"正常流量"或"恶意流量"，严禁回答除此之外的其他内容，例如"恶性流量"，严禁添加任何解释。
"""


def get_instruction(use_chain_of_thought: bool = False) -> str:
    """
    获取指令提示词

    Args:
        use_chain_of_thought: 是否使用思维链提示词，默认 False

    Returns:
        指令提示词字符串
    """
    if use_chain_of_thought:
        return CHAIN_OF_THOUGHT_INSTRUCTION
    return BASE_INSTRUCTION


def format_input_description(row) -> str:
    """
    将数值特征转换为自然语言描述

    Args:
        row: 包含数值特征的行数据（DataFrame 行或字典）

    Returns:
        自然语言描述字符串

    包含的流量特征：
    - 平均包大小 (Average Packet Size)
    - 包长度均值 (Packet Length Mean)
    - 包长度标准差 (Packet Length Std)
    - 平均前向段大小 (Avg Fwd Segment Size)
    - 平均后向段大小 (Avg Bwd Segment Size)
    - 后向包长度均值 (Bwd Packet Length Mean)
    - 后向包长度标准差 (Bwd Packet Length Std)
    - 后向包比例 (Bwd ratio)
    - SYN包比例 (SYN ratio)
    - 流间隔时间标准差 (Flow IAT Std)
    """
    descriptions = "你是一个网络安全专家，你需要判断以下网络流量是否为恶意流量。网络流量的特征如下："

    # 平均包大小
    average_packet_size = row['Average Packet Size']
    descriptions += f"平均包大小为{average_packet_size}字节。"

    # 包长度均值
    packet_length_mean = row['Packet Length Mean']
    descriptions += f"包长度均值为{packet_length_mean}字节。"

    # 包长度标准差
    packet_length_std = row['Packet Length Std']
    descriptions += f"包长度标准差为{packet_length_std}字节。"

    # 平均前向段大小
    avg_fwd_segment_size = row['Avg Fwd Segment Size']
    descriptions += f"平均前向段大小为{avg_fwd_segment_size}字节。"

    # 平均后向段大小
    avg_bwd_segment_size = row['Avg Bwd Segment Size']
    descriptions += f"平均后向段大小为{avg_bwd_segment_size}字节。"

    # 后向包长度均值
    bwd_packet_length_mean = row['Bwd Packet Length Mean']
    descriptions += f"后向包长度均值为{bwd_packet_length_mean}字节。"

    # 后向包长度标准差
    bwd_packet_length_std = row['Bwd Packet Length Std']
    descriptions += f"后向包长度标准差为{bwd_packet_length_std}字节。"

    # 后向包比例
    total_fwd_packets = row['Total Fwd Packets']
    total_bwd_packets = row['Total Backward Packets']
    bwd_ratio = total_bwd_packets / (total_fwd_packets + total_bwd_packets)
    descriptions += f"后向包比例为{bwd_ratio}。"

    # SYN包比例
    total_syn_packets = row['SYN Flag Count']
    syn_ratio = total_syn_packets / (total_fwd_packets + total_bwd_packets)
    descriptions += f"SYN包比例为{syn_ratio}。"

    # 流间隔时间标准差
    flow_iat_std = row['Flow IAT Std']
    descriptions += f"流间隔时间标准差为{flow_iat_std}秒。"

    descriptions += "请根据以上特征判断网络流量是否为恶意流量。只要回答\"正常流量\"或\"恶意流量\"即可。"

    return descriptions


def format_chat_prompt(instruction: str, input_text: str, output: str = None) -> str:
    """
    格式化聊天格式的提示词

    Args:
        instruction: 指令内容
        input_text: 输入文本
        output: 输出文本（训练时使用），默认 None

    Returns:
        格式化后的聊天提示词
    """
    # 构建用户输入
    if input_text and input_text.strip():
        user_content = f"{instruction}\n{input_text}"
    else:
        user_content = instruction

    # 构建完整的聊天格式
    if output:
        formatted_text = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
    else:
        formatted_text = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"

    return formatted_text