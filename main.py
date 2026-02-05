#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主实验框架 - main.py

执行顺序: 第5步（核心实验入口）
依赖文件: power_data_generator.py, models.py, secfedsa_core.py
被调用: run_experiments.py, run_all_experiments.py

功能说明:
  1. 运行单个或多个实验（支持命令行参数）
  2. 三种训练模式: Local, Global_FL, SecFedSA
  3. 支持演示模式 (--demo) 快速验证
  4. 严格按照论文表III配置超参数
  5. 自动保存实验结果为JSON格式

支持的命令:
  python main.py --demo                      # 演示模式（5轮）
  python main.py --case 1 --model MLP        # 单个实验
  python main.py --case 1,2,3 --model all    # 批量实验

参数说明:
  --case: 案例编号 (1,2,3 或 all)
  --model: 模型类型 (MLP, LSTM, CNN 或 all)
  --method: 训练方法 (Local, Global_FL, SecFedSA)
  --demo: 演示模式标志

输出文件:
  - experiment_results_full.json: 完整实验结果
  - 控制台: 实时训练进度和评估指标

作者: SecFedSA项目组
更新: 2026年2月5日
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from power_data_generator import generate_power_data, get_client_data, get_test_loader
from models import MLP, CNN, LSTMModel
from secfedsa_core import SecFedSAClient, SecFedSAServer, evaluate
import numpy as np
import copy
import json
import os
import time

# 创建别名以保持兼容性
generate_data = generate_power_data

def run_experiment(case_id, model_type, mode, args):
    """
    运行单个实验，参数完全按照表 III 配置
    
    表 III 超参数设置:
    - 总通信轮次 T: Case1=300, Case2=300, Case3=300
    - 本地训练轮次: Case1=50, Case2=50, Case3=100
    - 学习率 η: Case1=0.0005, Case2=0.0005, Case3=0.001
    - 客户端数 N: Case1=10, Case2=5, Case3=5
    - 差分隐私预算 ε: Case1=100, Case2=10, Case3=100
    - 差分隐私预算 δn: Case1,2,3=0.01
    """
    print(f"\n{'='*80}")
    print(f"运行实验: Case {case_id} | Model {model_type} | Mode {mode}")
    print(f"{'='*80}")
    
    # 1. 数据生成
    X_train, X_test, y_train, y_test = generate_data(case_id)
    
    # 表 III 中的完整实验参数 - 严格按照论文配置
    hyperparams = {
        1: {
            'n_clients': 10,
            'rounds': 300,           # 表 III: 总通信轮次 T = 300
            'local_epochs': 50,      # 表 III: 本地训练轮次 = 50
            'lr': 0.0005,            # 表 III: 学习率 η = 0.0005
            'epsilon': 100,          # 表 III: 差分隐私预算 ε = 100
            'delta': 0.01,           # 表 III: 差分隐私预算 δn = 0.01
            'input_dim': 228
        },
        2: {
            'n_clients': 5,          # 表 III: 客户端数 N = 5
            'rounds': 300,
            'local_epochs': 50,
            'lr': 0.0005,
            'epsilon': 10,           # 表 III: 更低的 ε 以获得更强隐私
            'delta': 0.01,
            'input_dim': 228
        },
        3: {
            'n_clients': 5,
            'rounds': 300,
            'local_epochs': 100,     # 表 III: Case 3 更多本地轮次
            'lr': 0.001,             # 表 III: 更高的学习率
            'epsilon': 100,
            'delta': 0.01,
            'input_dim': 1204
        }
    }
    
    if case_id not in hyperparams:
        raise ValueError(f"无效的 Case ID: {case_id}")
    
    params = hyperparams[case_id]
    n_clients = params['n_clients']
    rounds = params['rounds']
    local_epochs = params['local_epochs']
    lr = params['lr']
    epsilon = params['epsilon']
    delta = params['delta']
    input_dim = params['input_dim']
    
    # 演示模式下减少参数以加速测试
    if args.demo:
        rounds = 5
        local_epochs = 2
        print("⚠️  DEMO 模式: 减少轮数/Epochs 以便快速验证")

    print(f"\n参数配置:")
    print(f"  - 客户端数: {n_clients}")
    print(f"  - 通信轮次: {rounds}")
    print(f"  - 本地训练轮次: {local_epochs}")
    print(f"  - 学习率: {lr}")
    print(f"  - 差分隐私预算 (ε, δ): ({epsilon}, {delta})")

    # 客户端数据分配
    print(f"\n数据分配到 {n_clients} 个客户端:")
    client_datasets = get_client_data(X_train, y_train, n_clients)
    test_loader = get_test_loader(X_test, y_test)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 3. 模型初始化
    if model_type == 'MLP':
        global_model = MLP(input_dim)
    elif model_type == 'CNN':
        global_model = CNN(input_dim)
    elif model_type == 'LSTM':
        global_model = LSTMModel(input_dim)
    else:
        raise ValueError(f"无效的模型类型: {model_type}")
    
    print(f"模型架构: {model_type}")
    
    # 4. 设置客户端和服务器
    client_args = {
        'lr': lr,
        'local_epochs': local_epochs,
        'rounds': rounds,
        'epsilon': epsilon,
        'delta': delta
    }
    
    clients = [SecFedSAClient(i, ds, device, client_args) for i, ds in enumerate(client_datasets)]
    server = SecFedSAServer(global_model, device)
    
    # 5. 训练循环
    start_time = time.time()
    
    if mode == 'Local':
        # 本地基于机器学习的稳定性评估方法
        # 每个客户端独立训练，然后计算平均性能
        print(f"\n开始本地训练...")
        accuracies = []
        precisions = []
        specificities = []
        f1_scores = []
        
        for client_idx, client in enumerate(clients):
            local_model = copy.deepcopy(global_model).to(device)
            optimizer = optim.SGD(local_model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()
            client_loader = client.dataloader
            
            # 本地训练轮次 (表 III 配置)
            local_model.train()
            for epoch in range(local_epochs):
                for X, y in client_loader:
                    X, y = X.to(device), y.to(device)
                    optimizer.zero_grad()
                    output = local_model(X)
                    loss = criterion(output, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=1.0)
                    optimizer.step()
            
            acc, _, prec, spec, f1 = evaluate(local_model, test_loader, device)
            accuracies.append(acc)
            precisions.append(prec)
            specificities.append(spec)
            f1_scores.append(f1)
            
            if (client_idx + 1) % max(1, n_clients // 2) == 0:
                print(f"  客户端 {client_idx + 1}/{n_clients} 完成 - 准确率: {acc:.4f}")
        
        final_acc = np.mean(accuracies)
        final_prec = np.mean(precisions)
        final_spec = np.mean(specificities)
        final_f1 = np.mean(f1_scores)
        
        elapsed_time = time.time() - start_time
        
        print(f"\n本地训练结果 (平均值):")
        print(f"  - 准确率 (Accuracy): {final_acc:.4f}")
        print(f"  - 精确率 (Precision): {final_prec:.4f}")
        print(f"  - 特异性 (Specificity): {final_spec:.4f}")
        print(f"  - F1 分数: {final_f1:.4f}")
        print(f"  - 耗时: {elapsed_time:.2f}s")
        
        return {
            'mode': mode,
            'accuracy': final_acc,
            'precision': final_prec,
            'specificity': final_spec,
            'f1': final_f1,
            'time': elapsed_time
        }

    else:
        # Global_FL 或 SecFedSA 模式
        train_accs = []
        test_accs = []
        train_losses = []
        test_losses = []
        
        print(f"\n开始联邦学习训练 ({mode} 模式)...")
        print(f"总共 {rounds} 轮通信\n")
        
        for r in range(rounds):
            client_submissions = []
            
            # 客户端本地训练
            for client in clients:
                # 根据模式决定是否添加 DP 噪声
                if mode == 'Global_FL':
                    # Global_FL: 无差分隐私，使用极大的 epsilon
                    client.args['epsilon'] = 1e10
                # SecFedSA: 使用表 III 中的 epsilon 值
                
                w, n = client.train(server.global_model)
                client_submissions.append((w, n))
            
            # 服务器聚合
            server.aggregate(client_submissions)
            
            # 定期记录指标
            if (r + 1) % 10 == 0 or r == 0:
                test_acc, test_loss, test_prec, test_spec, test_f1 = evaluate(server.global_model, test_loader, device)
                
                # 计算训练集精度
                train_loader = get_test_loader(X_train, y_train)
                train_acc, train_loss, _, _, _ = evaluate(server.global_model, train_loader, device)
                
                train_accs.append(train_acc)
                test_accs.append(test_acc)
                train_losses.append(train_loss)
                test_losses.append(test_loss)
                
                print(f"Round {r+1:3d}/{rounds} - Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Test Loss: {test_loss:.4f}")
        
        elapsed_time = time.time() - start_time
        
        final_acc, final_loss, final_prec, final_spec, final_f1 = evaluate(server.global_model, test_loader, device)
        
        print(f"\n{mode} 训练完成:")
        print(f"  - 最终测试准确率: {final_acc:.4f}")
        print(f"  - 最终精确率: {final_prec:.4f}")
        print(f"  - 最终特异性: {final_spec:.4f}")
        print(f"  - 最终 F1 分数: {final_f1:.4f}")
        print(f"  - 耗时: {elapsed_time:.2f}s")
        
        return {
            'mode': mode,
            'accuracy': final_acc,
            'precision': final_prec,
            'specificity': final_spec,
            'f1': final_f1,
            'time': elapsed_time,
            'curves': {
                'train_acc': train_accs,
                'test_acc': test_accs,
                'train_loss': train_losses,
                'test_loss': test_losses
            }
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SecFedSA 实验复现")
    parser.add_argument('--demo', action='store_true', help='演示模式（快速）')
    parser.add_argument('--cases', type=int, nargs='+', default=[1, 2, 3], help='Case IDs')
    parser.add_argument('--models', type=str, nargs='+', default=['MLP', 'LSTM', 'CNN'], help='模型类型')
    parser.add_argument('--modes', type=str, nargs='+', default=['Local', 'Global_FL', 'SecFedSA'], help='训练模式')
    
    args = parser.parse_args()
    
    results = {}
    
    # 定义实验范围
    cases = args.cases if not args.demo else [1]
    models = args.models if not args.demo else ['MLP']
    modes = args.modes if not args.demo else ['SecFedSA']
    
    total_experiments = len(cases) * len(models) * len(modes)
    current_experiment = 0
    
    print(f"\n{'='*80}")
    print(f"SecFedSA 实验复现")
    print(f"总实验数: {total_experiments}")
    print(f"{'='*80}\n")
    
    for c in cases:
        results[c] = {}
        for m in models:
            results[c][m] = {}
            for mode in modes:
                current_experiment += 1
                print(f"\n[{current_experiment}/{total_experiments}]")
                
                result = run_experiment(c, m, mode, args)
                results[c][m][mode] = result
    
    # 保存所有结果
    output_file = 'experiment_results_full.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*80}")
    print(f"✓ 所有实验完成!")
    print(f"结果已保存至: {output_file}")
    print(f"{'='*80}\n")
