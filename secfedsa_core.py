#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SecFedSA核心算法模块 - secfedsa_core.py

执行顺序: 第4步(在模型定义之后)
依赖文件: models.py(间接依赖)
被调用: main.py, run_experiments.py

功能说明:
  1. SecFedSAClient - 客户端训练与差分隐私噪声添加
  2. SecFedSAServer - 服务器端加权联邦平均聚合
  3. evaluate() - 模型评估函数(准确率、精确率、F1等)
  4. 实现论文中的差分隐私机制和联邦学习流程

核心算法:
  - 差分隐私: σ = sqrt(8·T·η²·ln(1/δ)) / (ε²·|Dn|²)
  - 联邦聚合: θ_G = Σ(|Dn|/|D|)·θn
  - 仅对浮点参数添加噪声和聚合(已修复)

关键参数(论文表III):
  - epsilon (ε): 隐私预算 (10, 100)
  - delta (δ): 失败概率 (0.01)
  - rounds (T): 通信轮次 (300)
  - local_epochs: 本地训练轮次 (50, 100)

使用方式:
  from secfedsa_core import SecFedSAClient, SecFedSAServer, evaluate
  client = SecFedSAClient(data, epsilon, delta, ...)
  server = SecFedSAServer(model, device)
  acc, prec, spec, f1 = evaluate(model, test_loader, device)


"""

import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

class SecFedSAClient:
    """
    SecFedSA 客户端实现
    基于论文 Algorithm 1 实现，包含局部训练和差分隐私机制
    """
    
    def __init__(self, client_id, dataset, device, args):
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.args = args
        
        # 计算最优批大小（论文中建议32-256）
        dataset_size = len(dataset)
        batch_size = min(64, max(32, dataset_size // 4))
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.data_size = len(dataset)
        
    def train(self, global_model):
        """
        客户端本地训练，遵循论文算法 1 的步骤 1-2
        
        输入: 全局模型 theta_G, 本地数据集 Dn, 参数配置
        输出: 带有差分隐私噪声的模型权重
        """
        # Step 1: 初始化本地模型为全局模型的副本
        model = copy.deepcopy(global_model).to(self.device)
        model.train()
        
        # 使用 SGD 优化器（论文配置），设置学习率
        optimizer = optim.SGD(model.parameters(), lr=self.args['lr'], momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        
        # 本地训练（表 III 配置的 local_epochs 轮）
        for epoch in range(self.args['local_epochs']):
            epoch_loss = 0.0
            epoch_samples = 0
            
            for X, y in self.dataloader:
                X, y = X.to(self.device), y.to(self.device)
                
                optimizer.zero_grad()
                output = model(X)
                loss = criterion(output, y)
                
                loss.backward()
                
                # 梯度裁剪（clip norm = 1.0）以准备差分隐私
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_loss += loss.item() * X.size(0)
                epoch_samples += X.size(0)
        
        # Step 2: 添加差分隐私噪声（基于论文公式）
        # 论文中的差分隐私预算参数：
        # - T: 总通信轮次（表 III）
        # - η: 学习率（表 III）
        # - ε: 差分隐私预算（表 III）
        # - δ: 概率（通常 0.01）
        # - |Dn|: 客户端 n 的本地数据大小
        
        sigma = self._compute_noise_scale()
        noised_state_dict = copy.deepcopy(model.state_dict())
        
        for key in noised_state_dict:
            # 只对浮点类型的参数添加噪声，跳过整数类型（如 num_batches_tracked）
            if noised_state_dict[key].dtype in [torch.float32, torch.float64, torch.float16]:
                noise = torch.randn_like(noised_state_dict[key]) * sigma
                noised_state_dict[key] = noised_state_dict[key] + noise.to(self.device)
        
        return noised_state_dict, self.data_size
    
    def _compute_noise_scale(self):
        """
        计算差分隐私噪声的标准差
        
        基于论文中的公式（接近论文中的差分隐私机制）：
        sigma = sqrt(8 * T * η² * ln(1/δ)) / (ε * |Dn|)
        
        其中：
        - T: 总通信轮次
        - η: 学习率
        - ε: 隐私预算
        - δ: 失败概率
        - |Dn|: 样本数
        """
        T = self.args['rounds']
        eta = self.args['lr']
        epsilon = self.args['epsilon']
        delta = self.args['delta']
        Dn = self.data_size
        
        # 避免数值问题
        if epsilon <= 0 or Dn <= 0:
            return 0.0
        
        # 计算噪声尺度
        numerator = 8 * T * (eta**2) * np.log(1.0 / delta)
        denominator = (epsilon**2) * (Dn**2)
        sigma = np.sqrt(numerator / denominator)
        
        return sigma

class SecFedSAServer:
    """
    SecFedSA 服务器实现
    负责聚合来自多个客户端的更新
    """
    
    def __init__(self, global_model, device):
        self.global_model = global_model.to(device)
        self.device = device
        self.aggregation_round = 0
        
    def aggregate(self, client_submissions):
        """
        使用加权联邦平均聚合客户端更新
        
        论文中的聚合公式（Eq. 9）：
        θ_G = Σ (|Dn| / |D|) * θ_n
        
        其中：
        - |Dn|: 客户端 n 的数据大小
        - |D|: 总数据大小
        - θ_n: 客户端 n 的模型权重
        """
        self.aggregation_round += 1
        
        # 计算加权系数
        total_samples = sum([submission[1] for submission in client_submissions])
        
        new_state_dict = {}
        
        # 初始化聚合权重
        for key in self.global_model.state_dict().keys():
            new_state_dict[key] = torch.zeros_like(
                self.global_model.state_dict()[key],
                device=self.device
            )
        
        # 加权聚合每个客户端的模型
        for client_state_dict, n_samples in client_submissions:
            weight = n_samples / total_samples
            
            for key in new_state_dict:
                if key in client_state_dict:
                    # 确保张量在相同设备上
                    client_param = client_state_dict[key]
                    if isinstance(client_param, torch.Tensor):
                        client_param = client_param.to(self.device)
                        # 只对浮点类型参数进行聚合，跳过整数类型（如 num_batches_tracked）
                        if new_state_dict[key].dtype in [torch.float32, torch.float64, torch.float16]:
                            new_state_dict[key] += client_param * weight
                        else:
                            # 对于整数类型，直接使用第一个客户端的值（通常是统计计数器）
                            if weight > 0:
                                new_state_dict[key] = client_param
        
        # 更新全局模型
        self.global_model.load_state_dict(new_state_dict)
        
        return self.global_model

def evaluate(model, test_loader, device):
    """
    评估模型性能
    
    论文表 IV 中的指标：
    - 准确率 (Accuracy): (TP + TN) / (TP + TN + FP + FN)
    - 精确率 (Precision): TP / (TP + FP) 
    - 特异性 (Specificity): TN / (TN + FP)
    - F1 分数: 2 * (Precision * Recall) / (Precision + Recall)
    """
    model.eval()
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = criterion(outputs, y)
            
            total_loss += loss.item() * X.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    # 计算评估指标
    # 论文中类别 0: 安全 (Negative), 类别 1: 不安全 (Positive)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    # 精确率：加权平均
    precision = precision_score(all_targets, all_preds, average='weighted', zero_division=0)
    
    # 特异性：计算混淆矩阵，然后 TN / (TN + FP)
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        specificity = 0.0
    
    # F1 分数：加权平均
    f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)
    
    return accuracy, avg_loss, precision, specificity, f1

