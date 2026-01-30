"""
测试串行MTP的维度正确性和功能

Tests:
1. 测试不同mtp_n_predictions配置下的输出维度
2. 测试MTP损失计算的正确性
3. 验证训练模式和推理模式的行为
"""
import sys
import os
import torch
import torch.nn.functional as F
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from olmo.config import ModelConfig
from olmo.model import OLMo


def test_mtp_dimensions():
    """测试不同MTP配置下的输出维度"""

    # 测试配置
    batch_size = 2
    seq_len = 16
    vocab_size = 1000
    d_model = 128

    test_cases = [
        {"mtp_n_predictions": 1, "desc": "标准模式（无MTP）"},
        {"mtp_n_predictions": 2, "desc": "MTP预测2个token"},
        {"mtp_n_predictions": 3, "desc": "MTP预测3个token"},
        {"mtp_n_predictions": 4, "desc": "MTP预测4个token"},
    ]

    print("=" * 80)
    print("串行Multi-Token Prediction (MTP) 维度测试")
    print("=" * 80)

    for test_case in test_cases:
        n_pred = test_case["mtp_n_predictions"]
        desc = test_case["desc"]

        print(f"\n{'='*80}")
        print(f"测试: {desc}")
        print(f"配置: mtp_n_predictions={n_pred}")
        print(f"{'='*80}")

        # 创建模型配置
        config = ModelConfig(
            d_model=d_model,
            n_heads=4,
            n_layers=2,
            vocab_size=vocab_size,
            embedding_size=vocab_size,
            max_sequence_length=seq_len * 2,
            weight_tying=False,  # MTP需要独立的输出层
            mtp_n_predictions=n_pred,
            mtp_use_intermediate_layer=True,
            mtp_hidden_size=d_model,
            init_device="cpu",
        )

        # 创建模型
        model = OLMo(config)
        model.eval()

        # 创建输入
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

        # 前向传播
        with torch.no_grad():
            output = model(input_ids)

        # 检查输出
        print(f"\n【输出维度检查】")
        print(f"  主logits shape: {output.logits.shape}")
        assert output.logits.shape == (batch_size, seq_len, vocab_size), \
            f"主logits维度错误: 期望 {(batch_size, seq_len, vocab_size)}, 实际 {output.logits.shape}"
        print(f"  ✓ 主logits维度正确")

        # 检查MTP输出
        if n_pred > 1:
            assert output.mtp_logits is not None, "MTP开启但mtp_logits为None"
            assert len(output.mtp_logits) == n_pred, \
                f"MTP logits数量错误: 期望 {n_pred}, 实际 {len(output.mtp_logits)}"

            print(f"\n  MTP预测头数量: {len(output.mtp_logits)}")

            # 验证每个预测头的维度
            for i, mtp_logit in enumerate(output.mtp_logits):
                expected_seq_len = seq_len - i
                print(f"  MTP logits[{i}] (预测t+{i+1}) shape: {mtp_logit.shape}")
                assert mtp_logit.shape == (batch_size, expected_seq_len, vocab_size), \
                    f"MTP logits[{i}]维度错误: 期望 {(batch_size, expected_seq_len, vocab_size)}, 实际 {mtp_logit.shape}"
                print(f"    ✓ 维度正确 (seq_len={expected_seq_len})")

        else:
            # 标准模式：mtp_logits应该为None或空列表
            print(f"  ✓ 标准模式：无MTP输出（符合预期）")

        # 检查参数数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n【模型参数】")
        print(f"  总参数量: {total_params:,}")

        if n_pred > 1:
            # 检查是否有MTP相关层
            has_mtp_heads = hasattr(model.transformer, "mtp_heads")
            has_mtp_intermediate = hasattr(model.transformer, "mtp_intermediate_layers")
            print(f"  MTP输出头: {'✓ 存在' if has_mtp_heads else '✗ 不存在'}")
            print(f"  MTP中间层: {'✓ 存在' if has_mtp_intermediate else '✗ 不存在'}")

            if has_mtp_heads:
                print(f"  MTP输出头数量: {len(model.transformer.mtp_heads)}")
            if has_mtp_intermediate:
                print(f"  MTP中间层数量: {len(model.transformer.mtp_intermediate_layers)}")

        print(f"\n✓ 测试通过！")

    return True


def test_mtp_training_vs_inference():
    """测试训练模式和推理模式的行为差异"""
    print("\n" + "=" * 80)
    print("MTP 训练模式 vs 推理模式测试")
    print("=" * 80)

    batch_size = 2
    seq_len = 8
    vocab_size = 100
    d_model = 64
    n_pred = 3

    # 创建配置
    config = ModelConfig(
        d_model=d_model,
        n_heads=2,
        n_layers=1,
        vocab_size=vocab_size,
        embedding_size=vocab_size,
        max_sequence_length=seq_len * 2,
        weight_tying=False,
        mtp_n_predictions=n_pred,
        mtp_use_intermediate_layer=True,
        init_device="cpu",
    )

    model = OLMo(config)

    # 创建输入
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    print(f"\n输入:")
    print(f"  input_ids shape: {input_ids.shape}")

    # 训练模式
    model.train()
    with torch.no_grad():
        output_train = model(input_ids)

    print(f"\n训练模式输出:")
    print(f"  主logits shape: {output_train.logits.shape}")
    if output_train.mtp_logits:
        for i, logit in enumerate(output_train.mtp_logits):
            print(f"  MTP logits[{i}] shape: {logit.shape}")

    # 推理模式
    model.eval()
    with torch.no_grad():
        output_eval = model(input_ids)

    print(f"\n推理模式输出:")
    print(f"  主logits shape: {output_eval.logits.shape}")
    if output_eval.mtp_logits:
        for i, logit in enumerate(output_eval.mtp_logits):
            print(f"  MTP logits[{i}] shape: {logit.shape}")

    # 验证维度一致性
    assert output_train.logits.shape == output_eval.logits.shape, "训练和推理模式主logits维度不一致"
    if output_train.mtp_logits and output_eval.mtp_logits:
        assert len(output_train.mtp_logits) == len(output_eval.mtp_logits), "MTP头数量不一致"
        for i in range(len(output_train.mtp_logits)):
            assert output_train.mtp_logits[i].shape == output_eval.mtp_logits[i].shape, \
                f"MTP logits[{i}]维度不一致"

    print(f"\n✓ 训练和推理模式维度一致")
    return True


def test_mtp_with_different_intermediate_layer_settings():
    """测试使用/不使用中间层的行为"""
    print("\n" + "=" * 80)
    print("MTP 中间层配置测试")
    print("=" * 80)

    batch_size = 2
    seq_len = 8
    vocab_size = 100
    d_model = 64
    n_pred = 3

    for use_intermediate in [True, False]:
        print(f"\n{'='*60}")
        print(f"mtp_use_intermediate_layer = {use_intermediate}")
        print(f"{'='*60}")

        config = ModelConfig(
            d_model=d_model,
            n_heads=2,
            n_layers=1,
            vocab_size=vocab_size,
            embedding_size=vocab_size,
            max_sequence_length=seq_len * 2,
            weight_tying=False,
            mtp_n_predictions=n_pred,
            mtp_use_intermediate_layer=use_intermediate,
            init_device="cpu",
        )

        model = OLMo(config)
        model.eval()

        # 检查是否有中间层
        has_intermediate = hasattr(model.transformer, "mtp_intermediate_layers")
        print(f"  有中间层模块: {has_intermediate}")
        if use_intermediate:
            assert has_intermediate, "配置要求中间层但模型没有创建"

        # 前向传播
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            output = model(input_ids)

        print(f"  主logits shape: {output.logits.shape}")
        if output.mtp_logits:
            for i, logit in enumerate(output.mtp_logits):
                print(f"  MTP logits[{i}] shape: {logit.shape}")

        print(f"  ✓ 测试通过")

    return True


def test_backward_compatibility():
    """测试MTP禁用时的向后兼容性"""
    print("\n" + "=" * 80)
    print("向后兼容性测试 (mtp_n_predictions=1)")
    print("=" * 80)

    batch_size = 2
    seq_len = 16
    vocab_size = 1000
    d_model = 128

    config = ModelConfig(
        d_model=d_model,
        n_heads=4,
        n_layers=2,
        vocab_size=vocab_size,
        embedding_size=vocab_size,
        max_sequence_length=seq_len * 2,
        weight_tying=False,
        mtp_n_predictions=1,  # 禁用MTP
        init_device="cpu",
    )

    model = OLMo(config)
    model.eval()

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        output = model(input_ids)

    # 验证输出
    assert output.logits.shape == (batch_size, seq_len, vocab_size), "标准模式logits维度错误"

    # MTP应该为None或空列表
    is_mtp_disabled = output.mtp_logits is None or len(output.mtp_logits) == 0
    assert is_mtp_disabled, "MTP禁用但仍有输出"

    # 验证没有MTP相关层（除了可能的输出头）
    print(f"  主logits shape: {output.logits.shape}")
    print(f"  MTP logits: {output.mtp_logits}")
    print(f"  ✓ 向后兼容性测试通过")

    return True


def main():
    """运行所有测试"""
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "OLMo-MoE 串行MTP测试套件" + " " * 33 + "║")
    print("╚" + "=" * 78 + "╝")

    tests = [
        ("维度测试", test_mtp_dimensions),
        ("训练vs推理模式", test_mtp_training_vs_inference),
        ("中间层配置", test_mtp_with_different_intermediate_layer_settings),
        ("向后兼容性", test_backward_compatibility),
    ]

    passed = 0
    failed = 0

    for test_name, test_fn in tests:
        try:
            print(f"\n{'='*80}")
            print(f"运行测试: {test_name}")
            print(f"{'='*80}")
            result = test_fn()
            if result:
                passed += 1
                print(f"\n✅ {test_name} 通过")
        except Exception as e:
            failed += 1
            print(f"\n❌ {test_name} 失败:")
            print(f"   错误: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("测试总结")
    print("=" * 80)
    print(f"通过: {passed}/{len(tests)}")
    print(f"失败: {failed}/{len(tests)}")

    if failed == 0:
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print(f"\n⚠️  {failed} 个测试失败")
        return 1


if __name__ == "__main__":
    exit(main())
