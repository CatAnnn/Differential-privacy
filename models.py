"""
神经网络模型模块 - models.py

执行顺序: 第3步（数据生成之后）
依赖文件: 无（PyTorch标准模块）
被调用: main.py, run_experiments.py, secfedsa_core.py

功能说明:
  1. MLP（多层感知器）- 512→256→128→64→32→2
  2. CNN（卷积神经网络）- 3个卷积层 + 全连接层
  3. LSTM（长短期记忆网络）- 2层，hidden_dim=256
  4. 所有模型包含BatchNorm和Dropout正则化
  5. 适配不同特征维度（228或1204）

模型架构（论文配置）:
  - MLP: 深层全连接网络，适用于结构化数据
  - CNN: 卷积层提取局部特征，适用于时序数据
  - LSTM: 循环网络捕捉时间依赖，适用于动态系统

使用方式:
  from models import MLP, CNN, LSTMModel
  model = MLP(input_dim=228)
  model = CNN(input_dim=228)
  model = LSTMModel(input_dim=228)

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    """
    多层感知器（MLP）实现
    论文中用于电网稳定性评估的三个模型之一
    """
    
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        
        # 分层设计：输入层 -> 多个隐藏层 -> 输出层
        # 设计参考：深层网络以捕捉非线性关系
        self.fc1 = nn.Linear(input_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        
        self.fc4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        
        self.fc5 = nn.Linear(64, 32)
        self.dropout = nn.Dropout(0.3)
        
        self.output = nn.Linear(32, 2)  # 二分类：安全/不安全
        
        self._init_weights()

    def _init_weights(self):
        """权重初始化，使用 He 初始化提高收敛速度"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        
        x = F.relu(self.bn4(self.fc4(x)))
        x = self.dropout(x)
        
        x = F.relu(self.fc5(x))
        x = self.output(x)
        
        return x


class CNN(nn.Module):
    """
    卷积神经网络（CNN）实现
    用于捕捉电网数据的局部特征
    """
    
    def __init__(self, input_dim):
        super(CNN, self).__init__()
        
        # 卷积层序列：逐步增加特征深度
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        
        # 计算池化后的大小：input_dim -> input_dim/2 -> input_dim/4 -> input_dim/8
        flatten_size = 256 * (input_dim // 8)
        
        # 全连接层
        self.fc1 = nn.Linear(flatten_size, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        
        self.fc3 = nn.Linear(128, 64)
        self.output = nn.Linear(64, 2)
        
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        # 输入形状: (batch, input_dim) -> (batch, 1, input_dim)
        x = x.unsqueeze(1)
        
        # 卷积块 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout(x)
        
        # 卷积块 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout(x)
        
        # 卷积块 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        
        x = F.relu(self.fc3(x))
        x = self.output(x)
        
        return x


class LSTMModel(nn.Module):
    """
    长短期记忆网络（LSTM）实现
    用于捕捉电网数据的时序依赖性
    """
    
    def __init__(self, input_dim):
        super(LSTMModel, self).__init__()
        
        # LSTM 参数
        self.hidden_dim = 256      # 隐藏状态维度
        self.num_layers = 2        # LSTM 层数
        
        # LSTM 层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.3 if self.num_layers > 1 else 0,
            bidirectional=False
        )
        
        # 全连接层
        self.fc1 = nn.Linear(self.hidden_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        
        self.output = nn.Linear(64, 2)
        
        self.dropout = nn.Dropout(0.3)
        
        self._init_weights()

    def _init_weights(self):
        """LSTM 权重初始化"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)
        
        for module in [self.fc1, self.fc2, self.output]:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        # 输入形状: (batch, input_dim) -> (batch, 1, input_dim)
        x = x.unsqueeze(1)
        
        # LSTM 前向传播
        # out: (batch, seq_len, hidden_dim)
        # hidden: (num_layers, batch, hidden_dim)
        out, (hidden, cell) = self.lstm(x)
        
        # 取最后一个时间步的输出
        out = out[:, -1, :]
        
        # 全连接层
        out = F.relu(self.bn1(self.fc1(out)))
        out = self.dropout(out)
        
        out = F.relu(self.bn2(self.fc2(out)))
        out = self.dropout(out)
        
        out = self.output(out)
        
        return out

