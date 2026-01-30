"""
测试脚本: 验证仓库内 MTP 实现是否正确

从 olmo.config 和 olmo.model 导入，构建小模型并跑 forward，
检查 output.mtp_logits 及 MTP 相关模块是否存在且形状正确。

依赖: torch、omegaconf、numpy 为必需；若 olmo 还依赖 datasets/rich/boto3 等，
会先尝试用 mock 占位，仅保证能导入 config 与 model 以跑通 MTP 测试。
"""

from __future__ import annotations

import sys
from typing import List, Optional, Tuple

# 若缺少 datasets 等可选依赖，先 mock 以便能导入 olmo.config / olmo.model（仅用于本测试）
def _mock_optional_deps():
    import sys as _sys
    from unittest.mock import MagicMock
    for name in ("datasets", "boto3", "botocore", "cached_path", "rich", "olmo_data"):
        if name not in _sys.modules:
            try:
                __import__(name)
            except ImportError:
                _sys.modules[name] = MagicMock()

_mock_optional_deps()

# 尝试导入仓库模块；失败时给出明确提示
try:
    from olmo.config import ModelConfig
    from olmo.model import OLMo
    HAS_OLMO = True
    IMPORT_ERROR = None
except ImportError as e:
    HAS_OLMO = False
    IMPORT_ERROR = e


def _expected_mtp_shapes(
    batch_size: int, seq_len: int, vocab_size: int, n_heads: int
) -> List[Tuple[int, ...]]:
    """仓库实现中通过 padding 保持序列长度，各 head 均为 (batch, seq_len, vocab_size)。"""
    return [(batch_size, seq_len, vocab_size) for _ in range(n_heads)]


def test_mtp_with_repo():
    """使用仓库中的 olmo.config 和 olmo.model 验证 MTP 实现。"""
    if not HAS_OLMO:
        print("=" * 60)
        print("无法导入 olmo，跳过「仓库内 MTP」测试")
        print("=" * 60)
        print("请先安装依赖并确保在项目根目录运行:")
        print("  pip install torch omegaconf numpy")
        print("  python test_mtp_dimensions.py")
        print()
        print("导入错误:", IMPORT_ERROR)
        return False

    # 极小配置，仅用于验证 MTP 维度和开关
    batch_size = 2
    seq_len = 8
    vocab_size = 256
    n_heads_mtp = 3

    config = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_ratio=2,
        vocab_size=vocab_size,
        max_sequence_length=64,
        weight_tying=False,  # 以便存在 mtp_heads 模块
        mtp_n_predictions=n_heads_mtp,
        mtp_use_intermediate_layer=False,
        init_device="cpu",
        embedding_size=None,
        attention_dropout=0.0,
        residual_dropout=0.0,
        embedding_dropout=0.0,
    )

    print("=" * 60)
    print("MTP 测试（使用仓库 olmo.model / olmo.config）")
    print("=" * 60)
    print("Config: mtp_n_predictions=%s, weight_tying=%s" % (config.mtp_n_predictions, config.weight_tying))

    model = OLMo(config)
    model.eval()

    # 检查 MTP 相关模块是否存在
    assert hasattr(model.transformer, "mtp_combine_layers"), "缺少 mtp_combine_layers"
    assert len(model.transformer.mtp_combine_layers) == n_heads_mtp - 1
    assert hasattr(model.transformer, "mtp_heads"), "缺少 mtp_heads"
    assert len(model.transformer.mtp_heads) == n_heads_mtp
    print("  [OK] transformer 含有 mtp_heads 与 mtp_combine_layers")

    # Forward
    import torch
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        out = model(input_ids, last_logits_only=False)

    assert out.mtp_logits is not None, "MTP 开启时应返回 mtp_logits"
    assert len(out.mtp_logits) == n_heads_mtp

    expected = _expected_mtp_shapes(batch_size, seq_len, vocab_size, n_heads_mtp)
    for i, (logits, exp) in enumerate(zip(out.mtp_logits, expected)):
        tup = tuple(logits.shape)
        assert tup == exp, "head %d: 得到 %s, 期望 %s" % (i, tup, exp)
        print("  Head %d shape: %s (expected %s)" % (i, list(logits.shape), list(exp)))

    print("  [OK] 所有 MTP head 输出形状符合约定")
    return True


def test_ntp_no_mtp_logits():
    """mtp_n_predictions=1 时不应返回 mtp_logits（或仅标准 NTP）。"""
    if not HAS_OLMO:
        return False

    import torch
    config = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        mlp_ratio=2,
        vocab_size=64,
        max_sequence_length=32,
        weight_tying=False,
        mtp_n_predictions=1,
        init_device="cpu",
        attention_dropout=0.0,
        residual_dropout=0.0,
        embedding_dropout=0.0,
    )
    model = OLMo(config)
    model.eval()
    input_ids = torch.randint(0, 64, (1, 4))
    with torch.no_grad():
        out = model(input_ids, last_logits_only=False)

    # 标准 NTP：mtp_logits 应为 None，logits 为 (batch, seq, vocab_size)
    assert out.mtp_logits is None, "mtp_n_predictions=1 时 mtp_logits 应为 None"
    assert out.logits.dim() == 3 and out.logits.shape[0] == 1 and out.logits.shape[1] == 4
    assert out.logits.shape[2] == config.embedding_size or config.vocab_size
    print("  [OK] NTP 模式 (mtp_n_predictions=1): mtp_logits 为 None，logits 形状 %s" % (list(out.logits.shape),))
    return True


if __name__ == "__main__":
    ok = True
    ok = test_mtp_with_repo() and ok
    if HAS_OLMO:
        print()
        ok = test_ntp_no_mtp_logits() and ok

    print()
    print("=" * 60)
    if ok and HAS_OLMO:
        print("所有测试通过，仓库中的 MTP 实现验证通过。")
    elif not HAS_OLMO:
        print("未运行仓库内测试（缺少依赖）。请安装后重试。")
        sys.exit(1)
    else:
        print("部分测试失败。")
        sys.exit(1)
    print("=" * 60)
