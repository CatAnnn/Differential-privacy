import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader

def generate_data(case_id):
    """
    基于论文 Table I 生成合成数据。
    """
    if case_id == 1:
        n_features = 228
        n_secure = 25224
        n_insecure = 15120
        n_samples = n_secure + n_insecure
        weights = [n_secure / n_samples, n_insecure / n_samples] # [0.625, 0.375]
    elif case_id == 2:
        n_features = 228
        n_secure = 75917
        n_insecure = 29083
        n_samples = n_secure + n_insecure
        weights = [n_secure / n_samples, n_insecure / n_samples]
    elif case_id == 3:
        n_features = 1204
        n_secure = 92996
        n_insecure = 33046
        n_samples = n_secure + n_insecure
        weights = [n_secure / n_samples, n_insecure / n_samples]
    else:
        raise ValueError("无效的 Case ID")

    print(f"正在为 Case {case_id} 生成合成数据: {n_samples} 样本, {n_features} 特征...")
    
    # 生成合成的分类数据
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.2), # 假设20%是信息特征
        n_redundant=int(n_features * 0.1),
        n_classes=2,
        weights=weights,
        random_state=42
    )

    # 分割训练集和测试集 (论文中说明 70% 训练, 30% 测试)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    return X_train, X_test, y_train, y_test

def get_client_data(X_train, y_train, num_clients):
    """
    将数据分配给客户端 (为了简化假设为独立同分布 IID，因为论文暗示参与者拥有本地数据).
    """
    samples_per_client = len(X_train) // num_clients
    client_data = []
    
    for i in range(num_clients):
        start_idx = i * samples_per_client
        end_idx = (i + 1) * samples_per_client
        
        X_c = torch.tensor(X_train[start_idx:end_idx], dtype=torch.float32)
        y_c = torch.tensor(y_train[start_idx:end_idx], dtype=torch.long)
        
        dataset = TensorDataset(X_c, y_c)
        client_data.append(dataset)
        
    return client_data

def get_test_loader(X_test, y_test):
    X_t = torch.tensor(X_test, dtype=torch.float32)
    y_t = torch.tensor(y_test, dtype=torch.long)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=1024, shuffle=False)
