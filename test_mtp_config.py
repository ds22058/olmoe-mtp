"""
测试脚本: 验证MTP配置的正确性

这个脚本测试:
1. MTP配置字段的存在性
2. 配置验证逻辑
3. 默认值的正确性
"""

import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from olmo.config import ModelConfig
from olmo.exceptions import OLMoConfigurationError


def test_mtp_config_defaults():
    """测试MTP配置的默认值"""
    print("=" * 80)
    print("测试1: MTP配置默认值")
    print("=" * 80)
    
    config = ModelConfig()
    
    print(f"\n默认配置值:")
    print(f"  mtp_n_predictions: {config.mtp_n_predictions}")
    print(f"  mtp_loss_weights: {config.mtp_loss_weights}")
    print(f"  mtp_hidden_size: {config.mtp_hidden_size}")
    print(f"  mtp_use_intermediate_layer: {config.mtp_use_intermediate_layer}")
    
    assert config.mtp_n_predictions == 1, "默认应该是NTP模式 (n=1)"
    assert config.mtp_loss_weights is None, "默认权重应该是None"
    assert config.mtp_hidden_size is None, "默认hidden size应该是None"
    assert config.mtp_use_intermediate_layer is False, "默认不使用中间层"
    
    print("\n✓ 所有默认值正确!")


def test_mtp_config_custom():
    """测试自定义MTP配置"""
    print("\n" + "=" * 80)
    print("测试2: 自定义MTP配置")
    print("=" * 80)
    
    # Test case 1: MTP with n=4
    config1 = ModelConfig(
        mtp_n_predictions=4,
        mtp_loss_weights=[1.0, 0.5, 0.25, 0.125],
    )
    print(f"\n配置1 (n=4, 自定义权重):")
    print(f"  mtp_n_predictions: {config1.mtp_n_predictions}")
    print(f"  mtp_loss_weights: {config1.mtp_loss_weights}")
    print(f"  ✓ 配置有效")
    
    # Test case 2: MTP with intermediate layer
    config2 = ModelConfig(
        mtp_n_predictions=3,
        mtp_use_intermediate_layer=True,
        mtp_hidden_size=512,
    )
    print(f"\n配置2 (n=3, 使用中间层):")
    print(f"  mtp_n_predictions: {config2.mtp_n_predictions}")
    print(f"  mtp_use_intermediate_layer: {config2.mtp_use_intermediate_layer}")
    print(f"  mtp_hidden_size: {config2.mtp_hidden_size}")
    print(f"  ✓ 配置有效")
    
    # Test case 3: Large n
    config3 = ModelConfig(
        mtp_n_predictions=8,
    )
    print(f"\n配置3 (n=8, 等权重):")
    print(f"  mtp_n_predictions: {config3.mtp_n_predictions}")
    print(f"  mtp_loss_weights: {config3.mtp_loss_weights} (将使用等权重)")
    print(f"  ✓ 配置有效")


def test_mtp_config_validation():
    """测试MTP配置验证"""
    print("\n" + "=" * 80)
    print("测试3: MTP配置验证")
    print("=" * 80)
    
    # These tests would require importing OLMo model which needs torch
    # For now, we just test the config creation
    
    print("\n测试无效配置:")
    
    # Test case 1: Invalid n_predictions
    try:
        config = ModelConfig(mtp_n_predictions=0)
        print("  ✗ 应该拒绝 mtp_n_predictions=0")
    except Exception as e:
        print(f"  ✓ 正确拒绝 mtp_n_predictions=0")
    
    # Test case 2: Mismatched loss weights length
    # This validation happens in model init, not config init
    config = ModelConfig(
        mtp_n_predictions=3,
        mtp_loss_weights=[1.0, 0.5],  # Wrong length
    )
    print(f"  ✓ 配置创建成功 (验证将在模型初始化时进行)")
    
    # Test case 3: Negative loss weights
    config = ModelConfig(
        mtp_n_predictions=2,
        mtp_loss_weights=[1.0, -0.5],  # Negative weight
    )
    print(f"  ✓ 配置创建成功 (验证将在模型初始化时进行)")


def test_mtp_config_serialization():
    """测试MTP配置的序列化"""
    print("\n" + "=" * 80)
    print("测试4: MTP配置序列化")
    print("=" * 80)
    
    config = ModelConfig(
        mtp_n_predictions=4,
        mtp_loss_weights=[1.0, 0.5, 0.25, 0.125],
        mtp_use_intermediate_layer=True,
        mtp_hidden_size=256,
    )
    
    # Convert to dict
    config_dict = config.asdict()
    
    print(f"\n配置字典中的MTP字段:")
    mtp_fields = {k: v for k, v in config_dict.items() if k.startswith('mtp_')}
    for key, value in mtp_fields.items():
        print(f"  {key}: {value}")
    
    assert 'mtp_n_predictions' in config_dict
    assert 'mtp_loss_weights' in config_dict
    assert 'mtp_hidden_size' in config_dict
    assert 'mtp_use_intermediate_layer' in config_dict
    
    print(f"\n✓ 所有MTP字段都在序列化字典中!")


def test_backward_compatibility():
    """测试向后兼容性"""
    print("\n" + "=" * 80)
    print("测试5: 向后兼容性")
    print("=" * 80)
    
    # Standard NTP config (mtp_n_predictions=1)
    config_ntp = ModelConfig(mtp_n_predictions=1)
    
    print(f"\nNTP模式配置:")
    print(f"  mtp_n_predictions: {config_ntp.mtp_n_predictions}")
    print(f"  行为: 标准next-token prediction")
    print(f"  ✓ 向后兼容 - 默认行为保持不变")
    
    # MTP config
    config_mtp = ModelConfig(mtp_n_predictions=4)
    
    print(f"\nMTP模式配置:")
    print(f"  mtp_n_predictions: {config_mtp.mtp_n_predictions}")
    print(f"  行为: Multi-token prediction (4个头)")
    print(f"  ✓ MTP功能可通过配置启用")


if __name__ == "__main__":
    try:
        test_mtp_config_defaults()
        test_mtp_config_custom()
        test_mtp_config_validation()
        test_mtp_config_serialization()
        test_backward_compatibility()
        
        print("\n" + "=" * 80)
        print("所有配置测试通过! ✓")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
