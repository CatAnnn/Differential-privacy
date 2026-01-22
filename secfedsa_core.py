import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
from torch.utils.data import DataLoader

class SecFedSAClient:
    def __init__(self, client_id, dataset, device, args):
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.args = args
        # 使用较小的批次以提高训练效率和收敛速度
        batch_size = min(128, len(dataset)) if len(dataset) > 128 else len(dataset)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.data_size = len(dataset)
        
    def train(self, global_model):
        model = copy.deepcopy(global_model).to(self.device)
        model.train()
        # 使用Adam优化器以获得更好的收敛性能
        optimizer = optim.Adam(model.parameters(), lr=self.args['lr'])
        
        criterion = nn.CrossEntropyLoss()
        
        # 本地训练
        for epoch in range(self.args['local_epochs']):
            epoch_loss = 0.0
            for X, y in self.dataloader:
                X, y = X.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                output = model(X)
                loss = criterion(output, y)
                loss.backward()
                # 添加梯度裁剪以提高训练稳定性
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
                
        # 添加 DP 噪声 (Algorithm 1 的 Step 2)
        # 根据 Eq 19 计算 sigma
        # sigma^2 = (8 * T * eta^2 * ln(1/delta)) / (epsilon^2 * |Dn|^2)
        T = self.args['rounds']
        eta = self.args['lr']
        delta = self.args['delta']
        epsilon = self.args['epsilon']
        Dn = self.data_size
        
        numerator = 8 * T * (eta**2) * np.log(1/delta)
        denominator = (epsilon**2) * (Dn**2)
        sigma_sq = numerator / denominator
        sigma = np.sqrt(sigma_sq)
        
        noised_state_dict = model.state_dict()
        
        for key in noised_state_dict:
            # 添加高斯噪声 N(0, sigma^2 I)
            noise = torch.randn_like(noised_state_dict[key]) * sigma
            noised_state_dict[key] += noise.to(self.device)
            
        return noised_state_dict, self.data_size

class SecFedSAServer:
    def __init__(self, global_model, device):
        self.global_model = global_model.to(device)
        self.device = device
        
    def aggregate(self, client_submissions):
        # 联邦平均 (Eq 9)
        # theta_G = sum(p_n * theta_n)
        # p_n = |Dn| / |D|
        
        total_samples = sum([s[1] for s in client_submissions])
        new_state_dict = copy.deepcopy(self.global_model.state_dict())
        
        # 初始化为零
        for key in new_state_dict:
            new_state_dict[key] = torch.zeros_like(new_state_dict[key])
            
        for client_state_dict, n_samples in client_submissions:
            weight = n_samples / total_samples
            for key in client_state_dict:
                new_state_dict[key] += client_state_dict[key] * weight
                
        self.global_model.load_state_dict(new_state_dict)
        return self.global_model

def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    
    # 指标: TP, TN, FP, FN 用于计算 F1, Precision, Specificity
    # 类别 1: 不安全 (Insecure/Positive), 类别 0: 安全 (Secure/Negative)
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
    
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    
    # 计算指标
    # 注意: 论文中提到的 "False Positive cases" 指的是不安全误判为安全。
    # 这意味着在这个上下文中，"Positive" 可能是指 "Secure"。
    # 但通常我们将主要关注的类别设为 Positive。
    # 这里我们使用 macro 平均或标准计算。
    
    precision = precision_score(all_targets, all_preds, average='macro')
    f1 = f1_score(all_targets, all_preds, average='macro')
    # 特异性 (Specificity) 需要混淆矩阵计算: TN / (TN + FP)
    
    return accuracy, avg_loss, precision, f1
