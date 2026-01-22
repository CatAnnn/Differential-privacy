import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from data_generator import generate_data, get_client_data, get_test_loader
from models import MLP, CNN, LSTMModel
from secfedsa_core import SecFedSAClient, SecFedSAServer, evaluate
import numpy as np
import copy
import json
import os

def run_experiment(case_id, model_type, mode, args):
    print(f"\n--- 运行实验: Case {case_id} | Model {model_type} | Mode {mode} ---")
    
    # 1. 数据生成
    X_train, X_test, y_train, y_test = generate_data(case_id)
    
    # Table III 中的实验参数
    if case_id == 1:
        n_clients = 10
        rounds = 300
        local_epochs = 50
        lr = 0.0005
        epsilon = 100
        delta = 0.01
        input_dim = 228
    elif case_id == 2:
        n_clients = 5 # Table III: "Case 2 = 5"
        rounds = 300
        local_epochs = 50
        lr = 0.0005
        epsilon = 10
        delta = 0.01
        input_dim = 228
    elif case_id == 3:
        n_clients = 5
        rounds = 300
        local_epochs = 100
        lr = 0.001
        epsilon = 100
        delta = 0.01
        input_dim = 1204
    else:
        raise ValueError(f"无效的 Case ID: {case_id}")
        
    # 演示/加速模式覆盖
    if args.demo:
        rounds = 2
        local_epochs = 1
        print("!! DEMO 模式: 减少轮数/Epochs 以便快速测试 !!")

    # 客户端数据
    client_datasets = get_client_data(X_train, y_train, n_clients)
    test_loader = get_test_loader(X_test, y_test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. 模型初始化
    if model_type == 'MLP':
        global_model = MLP(input_dim)
    elif model_type == 'CNN':
        global_model = CNN(input_dim)
    elif model_type == 'LSTM':
        global_model = LSTMModel(input_dim)
    else:
        raise ValueError(f"无效的模型类型: {model_type}")
        
    # 3. 设置客户端和服务器
    client_args = {
        'lr': lr,
        'local_epochs': local_epochs,
        'rounds': rounds,
        'epsilon': epsilon,
        'delta': delta
    }
    
    clients = [SecFedSAClient(i, ds, device, client_args) for i, ds in enumerate(client_datasets)]
    server = SecFedSAServer(global_model, device)
    
    # 4. 训练循环
    if mode == 'Local':
        # 独立训练每个客户端，平均性能
        accuracies = []
        for client in clients:
            # 对于 Local 模式，我们模拟完全本地训练
            # 为了与 FL 公平比较，我们使用相似的更新量或直到收敛
            
            local_model = copy.deepcopy(global_model).to(device)
            # Hack: 创建一个具有总 epoch 的临时参数
            client_args_local = client_args.copy()
            client_args_local['local_epochs'] = local_epochs # Per round
            
            # 简单的本地训练循环
            optimizer = optim.SGD(local_model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()
            client_loader = client.dataloader
            
            total_local_epochs = 5 if args.demo else 50 # 简化本地训练
            
            local_model.train()
            for _ in range(total_local_epochs):
                for X, y in client_loader:
                    X, y = X.to(device), y.to(device)
                    optimizer.zero_grad()
                    output = local_model(X)
                    loss = criterion(output, y)
                    loss.backward()
                    optimizer.step()
            
            acc, _, _, _ = evaluate(local_model, test_loader, device)
            accuracies.append(acc)
            
        final_acc = np.mean(accuracies)
        print(f"平均本地准确率 (Average Local Accuracy): {final_acc:.4f}")
        return final_acc

    else:
        # Global_FL 或 SecFedSA
        for r in range(rounds):
            client_submissions = []
            
            for client in clients:
                # 在 Global_FL (无 DP) 模式中，我们需要跳过噪声添加逻辑
                # SecFedSAClient 默认添加噪声。
                # 通过设置极大的 epsilon (如 1e9) 使 sigma 接近 0 来模拟无 DP
                
                if mode == 'Global_FL':
                    client.args['epsilon'] = 1e9 
                
                w, n = client.train(server.global_model)
                client_submissions.append((w, n))
            
            server.aggregate(client_submissions)
            
            if (r + 1) % 10 == 0 or r == 0:
                acc, loss, prec, f1 = evaluate(server.global_model, test_loader, device)
                print(f"Round {r+1}/{rounds} - Acc: {acc:.4f}, Loss: {loss:.4f}")
                
        final_acc, _, _, _ = evaluate(server.global_model, test_loader, device)
        return final_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='以演示模式运行(快速)')
    args = parser.parse_args()
    
    results = {}
    
    # 定义场景
    cases = [1, 2, 3]
    models = ['MLP', 'LSTM', 'CNN']
    modes = ['Local', 'Global_FL', 'SecFedSA']
    
    if args.demo:
        # 运行子集进行验证
        cases = [1]
        models = ['MLP']
        modes = ['SecFedSA']
    
    for c in cases:
        results[c] = {}
        for m in models:
            results[c][m] = {}
            for mode in modes:
                acc = run_experiment(c, m, mode, args)
                results[c][m][mode] = acc
                
    # 保存结果
    with open('experiment_results.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("实验完成。结果已保存至 experiment_results.json")
