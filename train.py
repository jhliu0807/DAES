"""
CTR预估模型训练主脚本

使用方法:
    # 使用配置文件中的随机种子和onehot特征
    python train.py --dataset automl --model dnn --num-emb field

    # 使用命令行指定的随机种子（会覆盖配置文件）
    python train.py --dataset automl --model dnn --num-emb field --seed 42

    # 使用命令行指定的onehot特征（会覆盖配置文件）
    python train.py --dataset automl --model dnn --num-emb field --onehot-features C13 C16 C25

    # 同时指定随机种子和onehot特征
    python train.py --dataset automl --model dnn --num-emb field --seed 42 --onehot-features C9 C17 C20
"""

import os
import sys
import argparse
import torch
import numpy as np

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import load_layered_config
from src.utils.model_factory import create_model, get_device
from src.utils.trainer import Trainer
from src.data.dataset import create_data_loaders


def set_random_seed(seed):
    """设置随机种子以保证可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def print_model_info(model):
    """打印模型信息"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")


def main(model_name, num_emb_name, dataset_name='criteo', seed=None, onehot_features=None):
    """
    主训练流程

    参数:
        model_name: 模型名称
        num_emb_name: 数值embedding名称
        dataset_name: 数据集名称（默认为'criteo'）
        seed: 随机种子（可选，命令行指定时会覆盖配置文件）
        onehot_features: one-hot编码的类别特征列表（可选，命令行指定时会覆盖配置文件）
    """

    print("=" * 80)
    print("CTR预估模型训练")
    print("=" * 80)

    # 1. 加载分层配置
    # 构建覆盖字典
    overrides = {}

    # 如果命令行指定了seed，则覆盖配置文件中的值
    if seed is not None:
        overrides['system'] = {'seed': seed}
        print(f"\n使用命令行指定的随机种子: {seed}")

    # 如果命令行指定了onehot_features，则覆盖配置文件中的值
    if onehot_features is not None:
        # 验证特征名格式（应该是C开头后跟数字）
        for feat in onehot_features:
            if not feat.startswith('C') or not feat[1:].isdigit():
                raise ValueError(f"无效的特征名: {feat}，特征名应该是C开头后跟数字，如: C1, C13, C26")

        overrides['data'] = {'onehot_categorical_features': onehot_features}
        if len(onehot_features) == 0:
            print("\n使用命令行指定的One-Hot特征: [] (不使用任何One-Hot特征)")
        else:
            print(f"\n使用命令行指定的One-Hot特征: {onehot_features}")

    # 如果没有任何覆盖，传递None
    config = load_layered_config(model_name, num_emb_name, dataset_name,
                                  overrides=overrides if overrides else None)

    # 2. 设置随机种子
    set_random_seed(config.system.seed)

    # 3. 获取设备
    device = get_device(config)
    print(f"\n设备: {device}")
    print(f"批次大小: {config.training.batch_size}")
    print(f"学习率: {config.training.learning_rate}")
    print(f"训练轮数: {config.training.num_epochs}")
    print(f"实际随机种子: {config.system.seed}")
    print(f"实际One-Hot特征: {config.data.onehot_categorical_features}")

    # 4. 加载数据
    print("\n" + "=" * 80)
    print("数据加载")
    print("=" * 80)
    train_loader, val_loader, test_loader, stats = create_data_loaders(config)

    # 提取每个类别特征的词表大小
    # +1 是为了包含ID 0（用于空值或未见过的值）
    vocab_sizes = [
        stats['categorical_features'][f'C{i}']['vocabulary_size'] + 1
        for i in range(1, config.data.cat_features + 1)
    ]
    print(f"\n类别特征词表大小（包含ID 0）: {vocab_sizes}")

    # 5. 创建模型
    print("\n" + "=" * 80)
    print("模型构建")
    print("=" * 80)
    print(f"模型类型: {config.model.type}")
    print(f"数值Embedding类型: {config.numerical_embedding.type}")

    model = create_model(config, vocab_sizes, device)
    print_model_info(model)

    # 6. 创建训练器
    trainer = Trainer(model, config, device)

    # 7. 训练模型
    history = trainer.train(train_loader, val_loader)

    # 8. 评估并保存结果
    results = trainer.evaluate_and_save_results(val_loader, test_loader)

    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CTR预估模型训练')

    # 分层配置参数
    parser.add_argument('--dataset', type=str, default='criteo',
                        help='数据集名称，如: criteo, automl（默认: criteo）')
    parser.add_argument('--model', type=str, required=True,
                        help='模型名称，如: dnn, deepfm, dcn_v2, ipnn, wide_deep')
    parser.add_argument('--num-emb', type=str, required=True,
                        help='数值embedding名称，如: field, autodis, binned等')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子，用于保证实验可复现（默认: 使用配置文件中的值）')
    parser.add_argument('--onehot-features', type=str, nargs='*', default=None,
                        help='One-Hot编码的类别特征列表，如: C13 C16 C25（默认: 使用配置文件中的值）')

    args = parser.parse_args()

    # 执行训练
    main(model_name=args.model,
         num_emb_name=args.num_emb,
         dataset_name=args.dataset,
         seed=args.seed,
         onehot_features=args.onehot_features)
