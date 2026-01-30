# Multi-Token Prediction (MTP) 功能文档

## 概述

本仓库已成功实现了**串行Multi-Token Prediction (MTP)**功能。MTP是一种训练技术,允许模型在每个位置同时预测多个未来token,从而提升训练效率和模型性能。

根据Meta的研究,MTP可以带来:
- 在HumanEval上提升12%的性能
- 在MBPP上提升17%的性能
- 推理速度提升最多3倍(使用推测解码时)
- 更好的训练样本效率

## 架构说明

### 串行 vs 并行 MTP

本实现采用**串行(Sequential) MTP**架构,与Meta论文中的并行独立头方案不同:

**并行MTP** (Meta论文):
- 所有头从相同的hidden state独立预测
- Head_k直接预测t+k位置的token

**串行MTP** (本实现):
- 每个头的输入是: 上一个头的hidden state + 上一个预测token的embedding
- 形成级联结构: Head_1 → Embed → Head_2 → Embed → Head_3 ...
- 训练时使用ground truth token的embedding,推理时使用预测token的embedding

### 数据流程

```
Input Tokens → Transformer → Hidden State h0
                                    ↓
                              MTP Head 1 → Logits for t+1
                                    ↓
                         Embed(t+1) + h0 → h1
                                    ↓
                              MTP Head 2 → Logits for t+2
                                    ↓
                         Embed(t+2) + h1 → h2
                                    ↓
                              MTP Head N → Logits for t+n
```

## 配置选项

在`ModelConfig`中添加了以下MTP相关配置:

### `mtp_n_predictions` (int, 默认=1)
- MTP预测的数量
- `1`: 标准NTP模式(关闭MTP)
- `>1`: 启用串行MTP,预测n个未来token

### `mtp_loss_weights` (Optional[List[float]], 默认=None)
- 每个MTP预测头的损失权重
- `None`: 使用等权重
- 示例: `[1.0, 0.5, 0.25]` 表示衰减权重

### `mtp_hidden_size` (Optional[int], 默认=None)
- MTP中间层的hidden size
- `None`: 使用`d_model`
- 仅在`mtp_use_intermediate_layer=True`时使用

### `mtp_use_intermediate_layer` (bool, 默认=False)
- 是否在MTP步骤间使用中间处理层
- `True`: 使用小型MLP(2层,带GELU激活)将`2*d_model`投影回`d_model`
- `False`: 使用简单线性投影将`2*d_model`投影回`d_model`

注意：无论此选项如何设置,都会有线性投影层,区别只在于是否使用MLP。

## 使用示例

### 1. 标准NTP模式(默认)

```python
from olmo.config import ModelConfig

# 默认配置 - 标准next-token prediction
config = ModelConfig(
    mtp_n_predictions=1,  # 默认值
)
```

### 2. 启用MTP (4个预测头,等权重)

```python
config = ModelConfig(
    mtp_n_predictions=4,
    # mtp_loss_weights=None  # 使用等权重 [1.0, 1.0, 1.0, 1.0]
)
```

### 3. 启用MTP (自定义权重)

```python
config = ModelConfig(
    mtp_n_predictions=4,
    mtp_loss_weights=[1.0, 0.5, 0.25, 0.125],  # 衰减权重
)
```

### 4. 启用MTP (使用中间层)

```python
config = ModelConfig(
    mtp_n_predictions=3,
    mtp_use_intermediate_layer=True,
    mtp_hidden_size=512,  # 可选,默认使用d_model
)
```

### 5. 训练配置示例

```yaml
# configs/my_mtp_config.yaml
model:
  d_model: 768
  n_heads: 12
  n_layers: 12
  
  # MTP配置
  mtp_n_predictions: 4
  mtp_loss_weights: [1.0, 0.5, 0.25, 0.125]
  mtp_use_intermediate_layer: false
```

## 训练

MTP已完全集成到训练循环中。使用标准训练命令即可:

```bash
torchrun --nproc_per_node=8 scripts/train.py configs/my_mtp_config.yaml
```

训练时:
- 模型会自动使用MTP损失函数
- 每个预测头的损失会按配置的权重加权求和
- 训练过程中使用ground truth tokens作为下一步的输入

## 推理

### 标准推理(使用第一个头)

```python
from olmo import OLMo

model = OLMo.from_pretrained("path/to/checkpoint")
model.eval()

# 标准generate方法会使用第一个MTP头
output = model.generate(
    input_ids=input_ids,
    max_steps=100,
)
```

### MTP推测解码(实验性)

```python
# 使用MTP推测解码加速推理
output_ids = model.mtp_speculative_decode(
    input_ids=input_ids,
    max_new_tokens=100,
)
```

注意: 推测解码是一个简化实现,生产环境中可能需要更复杂的验证策略。

## 输出维度

串行MTP通过padding保持所有头的序列长度一致:

对于输入序列长度为`seq_len`,`mtp_n_predictions=n`:
- Head 0: `[batch, seq_len, vocab_size]`
- Head 1: `[batch, seq_len, vocab_size]` (末尾padding)
- Head 2: `[batch, seq_len, vocab_size]` (末尾padding)
- ...
- Head n-1: `[batch, seq_len, vocab_size]` (末尾padding)

**拼接方式**:
- 在hidden_size维度上拼接: `[hidden_state, token_embedding]` → `[batch, seq_len, 2*d_model]`
- 通过线性投影层投影回: `[batch, seq_len, d_model]`
- Padding位置的损失通过`ignore_index=-100`自动忽略

## 测试

提供了两个测试脚本:

### 1. 维度测试

```bash
python test_mtp_dimensions.py
```

测试不同MTP配置下的输出维度正确性。

### 2. 配置测试

```bash
python test_mtp_config.py
```

测试MTP配置的创建、验证和序列化。

## 代码修改总结

### 1. 配置 (`olmo/config.py`)
- 添加了4个MTP配置字段到`ModelConfig`

### 2. 模型 (`olmo/model.py`)
- 修改`OLMoOutput`添加`mtp_logits`字段
- 在`OLMo.__init__`中创建MTP输出头和中间层
- 修改`forward`方法实现串行MTP预测流程
- 更新`reset_parameters`初始化MTP参数
- 添加`mtp_speculative_decode`方法用于推测解码
- 添加MTP配置验证逻辑

### 3. 训练 (`olmo/train.py`)
- 添加`mtp_loss`函数计算多头损失
- 修改`model_forward`方法支持MTP损失计算
- 自动检测MTP模式并使用相应的损失函数

## 性能考虑

### 内存使用
- MTP会增加模型参数(额外的输出头)
- 参数增加量: `n_predictions * d_model * vocab_size`
- 对于4个头,vocab_size=50K,d_model=768: 约150M额外参数

### 训练速度
- 根据Meta论文,MTP训练时间无明显增加
- 串行预测可能比并行稍慢,但差异不大
- 可以通过调整`mtp_n_predictions`平衡性能和开销

### 推理速度
- 标准推理: 仅使用第一个头,无额外开销
- 推测解码: 可以显著加速(理论上最多n倍)

## 向后兼容性

- 默认配置(`mtp_n_predictions=1`)完全保持原有NTP行为
- 现有检查点可以正常加载(MTP头会被随机初始化)
- 所有现有训练脚本无需修改即可使用

## 已知限制

1. **推测解码**: 当前实现是简化版本,生产环境可能需要更复杂的验证逻辑
2. **序列长度**: 串行MTP会消耗序列长度,需要确保输入序列足够长
3. **内存**: 大n值会显著增加内存使用

## 未来改进方向

1. 实现完整的推测解码验证机制
2. 支持并行MTP架构作为可选项
3. 添加动态n值调整(训练过程中逐渐增加)
4. 优化内存使用(例如共享部分参数)
5. 添加更多评估指标(每个头的准确率等)

## 参考文献

- [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) (Meta AI, 2024)
- [Pre-Training Curriculum for Multi-Token Prediction in Language Models](https://arxiv.org/abs/2505.22757) (2025)

## 联系方式

如有问题或建议,请提交issue或pull request。
