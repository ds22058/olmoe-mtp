# MTP串行架构详解

## 架构图示

### 完整流程 (mtp_n_predictions=3)

```
输入序列: [t0, t1, t2, t3, t4, t5, ...]  (seq_len=16)

Transformer输出:
  hidden_0: [batch, 16, d_model]

┌─────────────────────────────────────────────────────────┐
│ MTP Head 0                                              │
├─────────────────────────────────────────────────────────┤
│ Input:  hidden_0 [batch, 16, d_model]                   │
│ Output: logits_0 [batch, 16, vocab_size]                │
│ 预测目标: [t1, t2, t3, ..., t16]                        │
└─────────────────────────────────────────────────────────┘
                      ↓
         获取t1的embedding (训练时用真实token)
              embed_1: [batch, 15, d_model]
              + padding: [batch, 1, d_model] (零填充)
              = [batch, 16, d_model]
                      ↓
         在hidden维度拼接: [hidden_0, embed_1]
              combined_1: [batch, 16, 2*d_model]
                      ↓
         线性投影回d_model
              hidden_1: [batch, 16, d_model]

┌─────────────────────────────────────────────────────────┐
│ MTP Head 1                                              │
├─────────────────────────────────────────────────────────┤
│ Input:  hidden_1 [batch, 16, d_model]                   │
│ Output: logits_1 [batch, 16, vocab_size]                │
│ 预测目标: [t2, t3, t4, ..., t16, pad]                   │
│          (最后1个位置用ignore_index填充)                 │
└─────────────────────────────────────────────────────────┘
                      ↓
         获取t2的embedding
              embed_2: [batch, 14, d_model]
              + padding: [batch, 2, d_model]
              = [batch, 16, d_model]
                      ↓
         拼接并投影
              combined_2: [batch, 16, 2*d_model]
              hidden_2: [batch, 16, d_model]

┌─────────────────────────────────────────────────────────┐
│ MTP Head 2                                              │
├─────────────────────────────────────────────────────────┤
│ Input:  hidden_2 [batch, 16, d_model]                   │
│ Output: logits_2 [batch, 16, vocab_size]                │
│ 预测目标: [t3, t4, t5, ..., t16, pad, pad]              │
│          (最后2个位置用ignore_index填充)                 │
└─────────────────────────────────────────────────────────┘

最终输出:
  mtp_logits = [logits_0, logits_1, logits_2]
  所有维度: [batch, 16, vocab_size]
```

## 维度详解

### 输入
- `input_ids`: `[batch=4, seq_len=16]`
- `hidden_states` (from transformer): `[4, 16, 768]`

### MTP Head 0
- **输入**: `hidden_0 = [4, 16, 768]`
- **输出**: `logits_0 = [4, 16, 50257]`
- **预测目标**: `input_ids[:, 1:]` = `[4, 15]` → padding到 `[4, 16]`

### MTP Head 1
- **获取token**: `input_ids[:, 2:]` = `[4, 14]`
- **Embedding**: `[4, 14, 768]`
- **Padding**: `[4, 14, 768]` + `[4, 2, 768]`(zeros) = `[4, 16, 768]`
- **拼接**: `[hidden_0, embed_1]` = `[4, 16, 1536]`
- **投影**: `Linear(1536, 768)` → `hidden_1 = [4, 16, 768]`
- **输出**: `logits_1 = [4, 16, 50257]`
- **预测目标**: `input_ids[:, 2:]` = `[4, 14]` → padding到 `[4, 16]`

### MTP Head 2
- **获取token**: `input_ids[:, 3:]` = `[4, 13]`
- **Embedding**: `[4, 13, 768]`
- **Padding**: `[4, 13, 768]` + `[4, 3, 768]`(zeros) = `[4, 16, 768]`
- **拼接**: `[hidden_1, embed_2]` = `[4, 16, 1536]`
- **投影**: `Linear(1536, 768)` → `hidden_2 = [4, 16, 768]`
- **输出**: `logits_2 = [4, 16, 50257]`
- **预测目标**: `input_ids[:, 3:]` = `[4, 13]` → padding到 `[4, 16]`

## 损失计算示例

```python
# 假设 mtp_n_predictions=3, seq_len=16
# mtp_logits_list = [logits_0, logits_1, logits_2]
# 所有 logits shape: [batch, 16, vocab_size]

# Head 0: 预测 [t1, t2, ..., t16]
labels_0 = input_ids[:, 1:]  # [batch, 15]
labels_0 = pad(labels_0, 16, -100)  # [batch, 16], 最后1位=-100
loss_0 = CE(logits_0, labels_0)  # padding位置自动忽略

# Head 1: 预测 [t2, t3, ..., t16, ?]
labels_1 = input_ids[:, 2:]  # [batch, 14]
labels_1 = pad(labels_1, 16, -100)  # [batch, 16], 最后2位=-100
loss_1 = CE(logits_1, labels_1)

# Head 2: 预测 [t3, t4, ..., t16, ?, ?]
labels_2 = input_ids[:, 3:]  # [batch, 13]
labels_2 = pad(labels_2, 16, -100)  # [batch, 16], 最后3位=-100
loss_2 = CE(logits_2, labels_2)

# 总损失
total_loss = (w0*loss_0 + w1*loss_1 + w2*loss_2) / (w0+w1+w2)
```

## 训练vs推理的区别

### 训练时
```python
# 使用ground truth tokens
next_token_ids = input_ids[:, i+1:]  # 从真实序列获取
next_token_emb = wte(next_token_ids)
```

### 推理时
```python
# 使用预测的tokens
pred_token_ids = logits_i.argmax(dim=-1)  # 从上一个头的预测获取
next_token_emb = wte(pred_token_ids)
```

## 投影层详解

### 为什么需要投影层?

因为我们在hidden维度上拼接:
- `current_hidden`: `[batch, seq_len, d_model]`
- `next_token_emb`: `[batch, seq_len, d_model]`
- `combined`: `[batch, seq_len, 2*d_model]`

必须投影回`d_model`才能继续下一个MTP步骤。

### 两种投影方式

**简单线性投影** (更快,参数更少):
```python
proj = nn.Linear(2*d_model, d_model)
hidden_next = proj(combined)
```

**MLP投影** (更强大,参数更多):
```python
proj = nn.Sequential(
    nn.Linear(2*d_model, mtp_hidden_size),
    nn.GELU(),
    nn.Linear(mtp_hidden_size, d_model)
)
hidden_next = proj(combined)
```

## 参数量分析

假设: `d_model=768`, `vocab_size=50257`, `mtp_n_predictions=4`

### NTP (baseline)
- 输出层: `768 * 50257 = 38.6M` (如果weight_tying则为0)

### MTP额外参数

**输出头** (如果不使用weight_tying):
- 4个头: `4 * 768 * 50257 = 154.4M`

**投影层** (简单模式):
- 3个投影层: `3 * (2*768) * 768 = 3.5M`

**投影层** (MLP模式, hidden=1024):
- 3个MLP: `3 * [(1536*1024) + (1024*768)] = 7.0M`

**总额外参数**: 
- 简单模式: `154.4M + 3.5M = 157.9M`
- MLP模式: `154.4M + 7.0M = 161.4M`

## 常见问题

### Q: 为什么所有头的seq_len相同?
A: 通过padding对齐。虽然每个头预测的有效token数递减,但通过padding保持维度一致,简化实现。

### Q: Padding会影响训练吗?
A: 不会。Padding位置的labels设为`-100`,PyTorch的CrossEntropyLoss会自动忽略这些位置。

### Q: 为什么在hidden维度拼接?
A: 这样可以通过线性层充分融合hidden state和token embedding的信息,比简单相加更灵活。

### Q: 中间层有必要吗?
A: 不一定。简单线性投影通常就足够了。MLP可能提供更好的表达能力,但也增加了参数和计算。

### Q: 如何选择mtp_n_predictions?
A: 根据Meta论文,n=4是一个不错的起点。更大的n会增加内存但可能提升性能。

## 调试技巧

### 打印维度
```python
output = model(input_ids)
print(f"Main logits: {output.logits.shape}")
if output.mtp_logits:
    for i, logits_i in enumerate(output.mtp_logits):
        print(f"MTP Head {i}: {logits_i.shape}")
```

### 验证padding
```python
# 检查labels的padding
for i in range(mtp_n_predictions):
    labels_i = input_ids[:, i+1:]
    print(f"Head {i} valid tokens: {labels_i.shape[1]}")
    print(f"Head {i} padding: {seq_len - labels_i.shape[1]}")
```

### 监控损失
```python
# 在训练时分别记录每个头的损失
for i, logits_i in enumerate(mtp_logits_list):
    loss_i = compute_loss(logits_i, labels_i)
    wandb.log({f"mtp_head_{i}_loss": loss_i})
```
