import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)  # 二分类

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class CNN(nn.Module):
    def __init__(self, input_dim):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        
        # 计算池化后的大小
        # 输入: (Batch, 1, Input_Dim)
        # Conv1: (Batch, 16, Input_Dim) -> Pool: (Batch, 16, Input_Dim/2)
        # Conv2: (Batch, 32, Input_Dim/2) -> Pool: (Batch, 32, Input_Dim/4)
        flatten_size = 32 * (input_dim // 4)
        self.fc1 = nn.Linear(flatten_size, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        # x 形状: (Batch, Input_Dim) -> (Batch, 1, Input_Dim)
        x = x.unsqueeze(1)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class LSTMModel(nn.Module):
    def __init__(self, input_dim):
        super(LSTMModel, self).__init__()
        # 将输入视为长度为1的序列，特征数为 input_dim
        self.hidden_dim = 64
        self.num_layers = 1
        self.lstm = nn.LSTM(input_dim, self.hidden_dim, self.num_layers, batch_first=True)
        self.fc = nn.Linear(self.hidden_dim, 2)

    def forward(self, x):
        # x 形状: (Batch, Input_Dim) -> (Batch, 1, Input_Dim)
        x = x.unsqueeze(1)
        # out: (Batch, Seq_Len, Hidden_Dim)
        out, _ = self.lstm(x)
        # 取最后一个时间步
        out = out[:, -1, :]
        out = self.fc(out)
        return out
