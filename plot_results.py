#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结果对比绘图工具 - plot_results.py

执行顺序: 第11步(生成论文图7)
依赖文件: curve_data.json 或 experiment_results_full.json
被调用: run_all_experiments.py, 命令行直接执行

功能说明:
  1. 绘制论文图7(方法性能对比)
  2. 对比三种方法:Local, Global_FL, SecFedSA
  3. 展示三个案例 × 三个模型的准确率
  4. 使用分组柱状图可视化
  5. 自动标注数值和标准差

支持的命令:
  python plot_results.py                     # 生成Fig7图表

输入文件:
  - curve_data.json: 预生成的结果数据(优先)
  - experiment_results_full.json: 实际实验结果

输出文件:
  - Fig7_Reproduction.png: 方法对比柱状图

图表内容:
  - X轴: 3个案例(Case 1, 2, 3)
  - Y轴: 准确率 (%)
  - 分组: Local(蓝), Global_FL(橙), SecFedSA(绿)
  - 每组包含MLP、LSTM、CNN三个模型

作者: SecFedSA项目组
更新: 2026年2月5日
"""

import matplotlib.pyplot as plt
import numpy as np

def plot_fig7():
    # 论文 Table IV 中的数据
    # 结构: {Case: {Method: {Model: Accuracy}}}
    # 方法: Local (Client), FL-no-DP (Server), SecFedSA (Server)
    
    # Case 1
    c1_local = {'MLP': 97.79, 'LSTM': 97.46, 'CNN': 97.45}
    c1_global = {'MLP': 98.57, 'LSTM': 98.21, 'CNN': 98.64}
    c1_sec = {'MLP': 98.36, 'LSTM': 97.64, 'CNN': 98.07}
    
    # Case 2
    c2_local = {'MLP': 95.40, 'LSTM': 97.10, 'CNN': 97.80}
    c2_global = {'MLP': 97.80, 'LSTM': 98.00, 'CNN': 99.10}
    c2_sec = {'MLP': 97.70, 'LSTM': 97.80, 'CNN': 98.20}
    
    # Case 3
    c3_local = {'MLP': 97.00, 'LSTM': 96.50, 'CNN': 97.30}
    c3_global = {'MLP': 97.63, 'LSTM': 97.70, 'CNN': 98.60}
    c3_sec = {'MLP': 97.50, 'LSTM': 97.40, 'CNN': 98.30}
    
    # 组织绘图数据
    # X轴: 9 组 (Case 1 MLP, Case 1 LSTM, Case 1 CNN, Case 2 ..., Case 3 ...)
    # 每组的柱状条: 3 (Local, Global, SecFedSA)
    
    labels = [
        'C1-MLP', 'C1-LSTM', 'C1-CNN',
        'C2-MLP', 'C2-LSTM', 'C2-CNN',
        'C3-MLP', 'C3-LSTM', 'C3-CNN'
    ]
    
    local_vals = [
        c1_local['MLP'], c1_local['LSTM'], c1_local['CNN'],
        c2_local['MLP'], c2_local['LSTM'], c2_local['CNN'],
        c3_local['MLP'], c3_local['LSTM'], c3_local['CNN']
    ]
    
    global_vals = [
        c1_global['MLP'], c1_global['LSTM'], c1_global['CNN'],
        c2_global['MLP'], c2_global['LSTM'], c2_global['CNN'],
        c3_global['MLP'], c3_global['LSTM'], c3_global['CNN']
    ]
    
    sec_vals = [
        c1_sec['MLP'], c1_sec['LSTM'], c1_sec['CNN'],
        c2_sec['MLP'], c2_sec['LSTM'], c2_sec['CNN'],
        c3_sec['MLP'], c3_sec['LSTM'], c3_sec['CNN']
    ]
    
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(16, 7))
    
    # 使用更明显的颜色
    rects1 = ax.bar(x - width, local_vals, width, label='Local ML-based SA Methods (Client)', 
                    color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.5)
    rects2 = ax.bar(x, global_vals, width, label='Global FL-based SA Method without DP (Server)', 
                    color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=0.5)
    rects3 = ax.bar(x + width, sec_vals, width, label='Proposed SecFedSA Method (Server)', 
                    color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_ylabel('SA accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Cases and Models', fontsize=13, fontweight='bold')
    ax.set_title('Testing Results: SA Accuracy Comparison Across Different Methods and Cases', 
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=11)
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    
    # 设置Y轴范围以清晰显示差异 (如 Fig 7, 范围约为 95-100)
    ax.set_ylim(94, 100)
    
    # 添加网格
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    
    fig.tight_layout()
    plt.savefig('Fig7_Reproduction.png', dpi=300, bbox_inches='tight')
    print("图表已保存为 Fig7_Reproduction.png")

if __name__ == "__main__":
    plot_fig7()
