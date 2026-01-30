# MTP实现修改详情

## 修改总结

根据用户要求,实现了**串行Multi-Token Prediction (MTP)**,采用在**hidden_size维度拼接**并通过**padding对齐**的方案。

## 关键修改点

### 1. 拼接方式

**原方案** (错误):
- 在序列长度维度裁剪: `current_hidden[:, :-1, :]`
- 导致序列长度递减

**新方案** (正确):
- 在hidden_size维度拼接: `torch.cat([current_hidden, next_token_emb], dim=-1)`
- 输出: `[batch, seq_len, 2*d_model]`
- 通过线性投影层投影回: `[batch, seq_len, d_model]`
- 使用padding对齐序列长度

### 2. Padding策略

**Token Embedding Padding**:
```python
# next_token_ids: [batch, seq_len-(i+1)]
next_token_emb = wte(next_token_ids)  # [batch, seq_len-(i+1), d_model]

# Padding到seq_len
if emb_seq_len < seq_len:
    padding = torch.zeros(batch, seq_len - emb_seq_len, d_model)
    next_token_emb = torch.cat([next_token_emb, padding], dim=1)
# 结果: [batch, seq_len, d_model]
```

**Label Padding**:
```python
# labels_i: [batch, seq_len-(i+1)]
if labels_seq_len < seq_len:
    padding = torch.full((batch, seq_len - labels_seq_len), ignore_index)
    labels_i = torch.cat([labels_i, padding], dim=1)
# 结果: [batch, seq_len], padding位置用-100填充,损失自动忽略
```

### 3. 投影层架构

所有MTP配置都需要投影层(从`2*d_model`到`d_model`):

**简单模式** (`mtp_use_intermediate_layer=False`):
```python
nn.Linear(d_model * 2, d_model)
```

**中间层模式** (`mtp_use_intermediate_layer=True`):
```python
nn.Sequential(
    nn.Linear(d_model * 2, mtp_hidden_size),
    nn.GELU(),
    nn.Linear(mtp_hidden_size, d_model)
)
```

## 代码变更详情

### `olmo/config.py`

添加了4个配置字段:
```python
mtp_n_predictions: int = 1
mtp_loss_weights: Optional[List[float]] = None
mtp_hidden_size: Optional[int] = None
mtp_use_intermediate_layer: bool = False
```

### `olmo/model.py`

#### 1. OLMoOutput (第1128行)
添加了`mtp_logits`字段:
```python
mtp_logits: Optional[List[torch.FloatTensor]] = None
```

#### 2. OLMo.__init__ (第1316-1368行)
创建MTP模块:
```python
if config.mtp_n_predictions > 1:
    # MTP prediction heads
    if not config.weight_tying:
        self.transformer.mtp_heads = nn.ModuleList([...])
    
    # Combine/projection layers (always needed)
    self.transformer.mtp_combine_layers = nn.ModuleList([...])
```

#### 3. OLMo.forward (第1721-1774行)
实现串行MTP预测:
```python
for i in range(mtp_n_predictions):
    # 预测logits
    logits_i = mtp_heads[i](current_hidden)
    
    # 获取next token embedding (ground truth或predicted)
    next_token_emb = wte(next_token_ids)
    
    # Padding对齐
    next_token_emb = pad_to_length(next_token_emb, seq_len)
    
    # 在hidden维度拼接
    combined = torch.cat([current_hidden, next_token_emb], dim=-1)
    
    # 投影回d_model
    current_hidden = mtp_combine_layers[i](combined)
```

#### 4. OLMo.reset_parameters (第1464-1499行)
初始化MTP参数:
```python
# Initialize mtp_heads
for mtp_head in self.transformer.mtp_heads:
    init_normal(mtp_head, ...)

# Initialize mtp_combine_layers
for layer in self.transformer.mtp_combine_layers:
    # Initialize linear layers or Sequential modules
```

#### 5. OLMo.mtp_speculative_decode (第1895-1960行)
添加推测解码方法(简化实现)

#### 6. 配置验证 (第1251-1263行)
验证MTP配置合法性

#### 7. FSDP wrap policy (第1808-1814行)
添加MTP heads到FSDP包装

### `olmo/train.py`

#### 1. mtp_loss函数 (第168-236行)
```python
def mtp_loss(mtp_logits_list, input_ids, loss_weights, ...):
    for i, logits_i in enumerate(mtp_logits_list):
        # 获取shifted labels
        labels_i = input_ids[:, i+1:]
        
        # Padding labels到seq_len
        labels_i = pad_labels(labels_i, seq_len, ignore_index=-100)
        
        # 计算loss (padding位置自动忽略)
        loss_i = cross_entropy(logits_i, labels_i, ignore_index=-100)
        
        # 加权累加
        total_loss += weight * loss_i
```

#### 2. model_forward修改 (第819-857行)
检测MTP并使用相应的损失函数:
```python
if output.mtp_logits is not None and mtp_n_predictions > 1:
    ce_loss, z_loss = mtp_loss(...)
else:
    ce_loss, z_loss = standard_loss(...)
```

## 维度变化总结

### 修改前(错误)
- Head 0: `[batch, seq_len, vocab_size]`
- Head 1: `[batch, seq_len-1, vocab_size]`
- Head 2: `[batch, seq_len-2, vocab_size]`

### 修改后(正确)
- Head 0: `[batch, seq_len, vocab_size]`
- Head 1: `[batch, seq_len, vocab_size]` (末尾padding)
- Head 2: `[batch, seq_len, vocab_size]` (末尾padding)

## 测试更新

更新了`test_mtp_dimensions.py`:
- 修改期望维度: 所有头`seq_len`保持一致
- 添加padding说明

## 优势

新方案的优势:
1. ✅ 在hidden维度拼接更符合用户需求
2. ✅ 通过投影层充分融合信息
3. ✅ Padding保持维度一致,简化后续处理
4. ✅ 支持灵活的融合策略(简单线性或MLP)

## 使用示例

```python
# 训练配置
config = ModelConfig(
    d_model=768,
    mtp_n_predictions=4,
    mtp_use_intermediate_layer=True,  # 使用MLP投影
    mtp_hidden_size=1024,  # MLP中间层大小
)

# 前向传播
output = model(input_ids)
# output.mtp_logits[0]: [batch, seq_len, vocab_size]
# output.mtp_logits[1]: [batch, seq_len, vocab_size]  
# output.mtp_logits[2]: [batch, seq_len, vocab_size]
# output.mtp_logits[3]: [batch, seq_len, vocab_size]
```

## 验证清单

- [x] 在hidden维度拼接(而非序列维度)
- [x] 使用padding对齐序列长度
- [x] 添加投影层(2*d_model → d_model)
- [x] 支持简单投影和MLP投影
- [x] 更新损失函数处理padding
- [x] 更新测试脚本
- [x] 更新文档

所有修改已完成!
