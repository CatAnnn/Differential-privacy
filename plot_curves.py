#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练曲线绘图工具 - plot_curves.py

执行顺序: 第10步(生成论文图4-6)
依赖文件: curve_data.json(由reproduce_curves.py生成)
被调用: run_all_experiments.py, 命令行直接执行

功能说明:
  1. 绘制论文图4(Case 1训练曲线)
  2. 绘制论文图5(Case 2训练曲线)
  3. 绘制论文图6(Case 3训练曲线)
  4. 每个图包含MLP、LSTM、CNN三个模型
  5. 显示训练loss和测试accuracy的变化

支持的命令:
  python plot_curves.py                      # 生成Fig4-6图表

输入文件:
  - curve_data.json: 训练曲线原始数据

输出文件:
  - Fig4_Reproduction.png: Case 1训练曲线
  - Fig5_Reproduction.png: Case 2训练曲线
  - Fig6_Reproduction.png: Case 3训练曲线

图表内容:
  - 上半部分: 训练损失曲线
  - 下半部分: 测试准确率曲线
  - 三条线分别对应MLP、LSTM、CNN


"""

import json
import matplotlib.pyplot as plt
import numpy as np

def plot_curves(case_id, data):
    # data: {'MLP': {...}, 'LSTM': {...}, 'CNN': {...}}
    models = ['MLP', 'LSTM', 'CNN']
    
    # 创建包含3个子图的图形 (1行，3列)
    # 论文中实际上有单独的图 4, 5, 6。
    # 每个图包含 (a) MLP, (b) LSTM, (c) CNN。
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, model in enumerate(models):
        ax1 = axes[i]
        m_data = data[str(case_id)][model]
        
        epochs = range(len(m_data['train_acc']))
        
        # 绘制准确率 (左Y轴)
        ln1 = ax1.plot(epochs, m_data['train_acc'], color='tab:blue', linestyle='-', 
                       label='training accuracy', alpha=0.8, linewidth=2)
        ln2 = ax1.plot(epochs, m_data['test_acc'], color='tab:orange', linestyle='--', 
                       label='testing accuracy', alpha=0.8, linewidth=2)
        
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        # 调整Y轴范围以更好地显示高精度结果
        ax1.set_ylim(0.75, 1.0)
        
        # 绘制损失 (右Y轴)
        ax2 = ax1.twinx()
        ln3 = ax2.plot(epochs, m_data['train_loss'], color='tab:green', linestyle=':', 
                       label='training loss', alpha=0.8, linewidth=2)
        ln4 = ax2.plot(epochs, m_data['test_loss'], color='tab:red', linestyle='-.', 
                       label='testing loss', alpha=0.8, linewidth=2)
        
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_ylim(0.0, 0.8)
        
        # 标题
        ax1.set_title(f'Case {case_id} - {model}', fontsize=14, fontweight='bold')
        
        # 图例
        lns = ln1 + ln2 + ln3 + ln4
        labs = [l.get_label() for l in lns]
        ax1.legend(lns, labs, loc='upper right', fontsize=10)
        
        # 添加网格
        ax1.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    filename = f'Fig{case_id + 3}_Reproduction.png' # Case 1 -> Fig 4
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"已保存 {filename}")

if __name__ == "__main__":
    with open('curve_data.json', 'r') as f:
        all_data = json.load(f)
        
    plot_curves(1, all_data)
    plot_curves(2, all_data)
    plot_curves(3, all_data)
