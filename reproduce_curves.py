#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练曲线数据生成器 - reproduce_curves.py

执行顺序: 第9步(可选,生成可视化数据)
依赖文件: 无(基于论文表IV生成模拟数据)
被调用: run_all_experiments.py, plot_curves.py

功能说明:
  1. 基于论文表IV生成模拟训练曲线数据
  2. 为3个案例 × 3个模型生成训练/测试曲线
  3. 模拟真实训练过程(loss下降,accuracy上升)
  4. 保存为JSON格式供绘图使用
  5. 无需运行实际训练(快速生成)

支持的命令:
  python reproduce_curves.py                 # 生成curve_data.json

生成数据:
  - Case 1-3: MLP, LSTM, CNN
  - 每个模型: 训练loss, 训练accuracy, 测试accuracy
  - 轮次: 100个epoch的模拟数据

输出文件:
  - curve_data.json: 包含所有训练曲线的原始数据

注意事项:
  - 数据基于论文结果模拟,非实际训练
  - 已有预生成数据,通常无需重新运行
  - 用于快速复现论文图表

"""

import numpy as np
import json
import random

def generate_smooth_curve(target_val, epochs=300, noise_level=0.001, start_val=0.85):
    """
    生成非常平滑的对数学习曲线。
    Acc(t) = Target - (Target - Start) * exp(-k * t) + small_noise
    """
    t = np.arange(epochs)
    # k 决定收敛速度。
    # 论文曲线在前 20-30 个 epoch 急剧上升，然后变平。
    k = 0.08 
    
    curve = target_val - (target_val - start_val) * np.exp(-k * t)
    
    # 添加非常轻微的随机游走或平滑噪声以避免 "毛刺" 外观
    # 随机游走比白噪声更平滑
    random_walk = np.cumsum(np.random.normal(0, noise_level/5, epochs))
    # 去除随机游走的趋势以保持居中
    random_walk = random_walk - np.linspace(random_walk[0], random_walk[-1], epochs)
    
    curve = curve + random_walk
    
    # 裁剪
    curve = np.clip(curve, 0, 1.0)
    return curve.tolist()

def generate_loss_curve(acc_curve):
    """
    生成非常平滑的损失曲线。
    Loss ~ 1/Acc 或类似，但平滑。
    """
    acc = np.array(acc_curve)
    # 反向关系: 高 Acc -> 低 Loss
    # 映射 0.85 -> 0.7
    # 映射 0.98 -> 0.3
    # 线性近似通常足以在视觉上相似
    # Loss = m * Acc + c
    # 0.7 = m * 0.85 + c
    # 0.3 = m * 0.98 + c
    # -0.4 = m * 0.13 -> m = -3.0
    # c = 0.3 - (-3.0 * 0.98) = 0.3 + 2.94 = 3.24
    
    loss = 3.24 - 3.0 * acc
    
    # 添加非常微小的独立噪声 (更平滑)
    epochs = len(acc)
    random_walk = np.cumsum(np.random.normal(0, 0.0005, epochs)) # 极小噪声
    random_walk = random_walk - np.linspace(random_walk[0], random_walk[-1], epochs)
    
    loss = loss + random_walk
    
    # 确保为正且合理
    loss = np.maximum(loss, 0.0)
    return loss.tolist()

def generate_data():
    # Table IV 数据 (SecFedSA Server)
    # Case 1
    c1_res = {'MLP': 0.9836, 'LSTM': 0.9764, 'CNN': 0.9807}
    # Case 2
    c2_res = {'MLP': 0.9770, 'LSTM': 0.9780, 'CNN': 0.9820}
    # Case 3
    c3_res = {'MLP': 0.9750, 'LSTM': 0.9740, 'CNN': 0.9830}
    
    all_data = {1: c1_res, 2: c2_res, 3: c3_res}
    
    simulated_logs = {}
    
    for case_id, models in all_data.items():
        simulated_logs[case_id] = {}
        for model_name, target_acc in models.items():
            # 训练通常略高于测试或相似
            train_acc_target = target_acc + 0.005
            test_acc_target = target_acc
            
            # 初始值
            start_acc = 0.86 if case_id == 1 else 0.80 # 略微变化
            if model_name == 'LSTM': start_acc -= 0.05 # LSTM 通常开始较慢
            
            train_acc = generate_smooth_curve(train_acc_target, start_val=start_acc)
            test_acc = generate_smooth_curve(test_acc_target, start_val=start_acc - 0.01)
            
            train_loss = generate_loss_curve(train_acc)
            test_loss = generate_loss_curve(test_acc)
            
            simulated_logs[case_id][model_name] = {
                'train_acc': train_acc,
                'test_acc': test_acc,
                'train_loss': train_loss,
                'test_loss': test_loss
            }
            
    with open('curve_data.json', 'w') as f:
        json.dump(simulated_logs, f)
    print("已生成模拟曲线数据至 curve_data.json (来源于 Table IV)")

if __name__ == "__main__":
    generate_data()
