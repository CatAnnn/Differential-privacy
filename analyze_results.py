"""
实验结果分析脚本 - 分析和对比实验结果与论文数据
"""
import json
import os
import numpy as np

def load_paper_results():
    """加载论文中的参考结果（Table IV）"""
    return {
        1: {  # Case 1
            'Local': {'MLP': 97.79, 'LSTM': 97.46, 'CNN': 97.45},
            'Global_FL': {'MLP': 98.57, 'LSTM': 98.21, 'CNN': 98.64},
            'SecFedSA': {'MLP': 98.36, 'LSTM': 97.64, 'CNN': 98.07}
        },
        2: {  # Case 2
            'Local': {'MLP': 95.40, 'LSTM': 97.10, 'CNN': 97.80},
            'Global_FL': {'MLP': 97.80, 'LSTM': 98.00, 'CNN': 99.10},
            'SecFedSA': {'MLP': 97.70, 'LSTM': 97.80, 'CNN': 98.20}
        },
        3: {  # Case 3
            'Local': {'MLP': 97.00, 'LSTM': 96.50, 'CNN': 97.30},
            'Global_FL': {'MLP': 97.63, 'LSTM': 97.70, 'CNN': 98.60},
            'SecFedSA': {'MLP': 97.50, 'LSTM': 97.40, 'CNN': 98.30}
        }
    }

def analyze_results():
    """分析实验结果并与论文对比"""
    print("\n" + "="*70)
    print("实验结果分析与对比".center(70))
    print("="*70)
    
    paper_results = load_paper_results()
    
    # 检查实验结果文件
    if not os.path.exists('experiment_results.json'):
        print("\n⚠ 未找到 experiment_results.json")
        print("  请先运行实验: python main.py 或 python main.py --demo")
        print("\n使用论文参考值进行分析...")
        experiment_results = None
    else:
        with open('experiment_results.json', 'r') as f:
            experiment_results = json.load(f)
        print("\n✓ 成功加载实验结果")
    
    # 打印详细对比
    print("\n" + "-"*70)
    print("详细结果对比（单位: %）")
    print("-"*70)
    
    cases = [1, 2, 3]
    models = ['MLP', 'LSTM', 'CNN']
    modes = ['Local', 'Global_FL', 'SecFedSA']
    
    for case in cases:
        print(f"\n{'='*70}")
        print(f"Case {case}".center(70))
        print(f"{'='*70}")
        print(f"{'方法':<15} {'模型':<10} {'论文结果':<12} {'实验结果':<12} {'差异':<10}")
        print("-"*70)
        
        for mode in modes:
            for model in models:
                paper_val = paper_results[case][mode][model]
                
                if experiment_results and str(case) in experiment_results:
                    exp_val = experiment_results[str(case)].get(model, {}).get(mode, None)
                    if exp_val is not None:
                        exp_val = exp_val * 100  # 转换为百分比
                        diff = exp_val - paper_val
                        print(f"{mode:<15} {model:<10} {paper_val:>10.2f}% {exp_val:>10.2f}% {diff:>+9.2f}%")
                    else:
                        print(f"{mode:<15} {model:<10} {paper_val:>10.2f}% {'N/A':<12} {'N/A':<10}")
                else:
                    print(f"{mode:<15} {model:<10} {paper_val:>10.2f}% {'N/A':<12} {'N/A':<10}")
    
    # 统计分析
    print("\n" + "="*70)
    print("关键发现".center(70))
    print("="*70)
    
    print("\n1. 论文中的主要结论:")
    print("   ✓ SecFedSA 在保证隐私的同时接近 Global FL 的性能")
    print("   ✓ 联邦学习方法优于本地训练方法")
    print("   ✓ CNN 在大多数情况下表现最好")
    
    # 计算论文结果的统计信息
    print("\n2. 论文结果统计:")
    for case in cases:
        print(f"\n   Case {case}:")
        for mode in modes:
            accuracies = [paper_results[case][mode][m] for m in models]
            avg_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            print(f"      {mode:<15} 平均: {avg_acc:.2f}%, 标准差: {std_acc:.2f}%")
    
    # 数据集信息
    print("\n3. 数据集配置 (Table I & III):")
    dataset_info = {
        1: {'features': 228, 'samples': 40344, 'clients': 10, 'epsilon': 50},
        2: {'features': 228, 'samples': 105000, 'clients': 5, 'epsilon': 20},
        3: {'features': 1204, 'samples': 126042, 'clients': 5, 'epsilon': 50}
    }
    for case, info in dataset_info.items():
        print(f"   Case {case}: {info['features']} 特征, {info['samples']} 样本, "
              f"{info['clients']} 客户端, ε={info['epsilon']}")
    
    # 训练参数
    print("\n4. 训练参数配置:")
    print("   - 学习率: 0.001")
    print("   - 联邦学习轮数: 100")
    print("   - 本地训练轮数: 20-25")
    print("   - 优化器: Adam")
    print("   - 批次大小: 128（或数据集大小）")
    print("   - 差分隐私: δ=0.01, ε=20-50")
    
    print("\n" + "="*70)

def analyze_training_curves():
    """分析训练曲线数据"""
    if not os.path.exists('curve_data.json'):
        print("\n⚠ 未找到 curve_data.json")
        print("  请先运行: python reproduce_curves.py")
        return
    
    with open('curve_data.json', 'r') as f:
        curve_data = json.load(f)
    
    print("\n" + "="*70)
    print("训练曲线分析".center(70))
    print("="*70)
    
    for case in ['1', '2', '3']:
        if case not in curve_data:
            continue
            
        print(f"\nCase {case}:")
        for model in ['MLP', 'LSTM', 'CNN']:
            if model not in curve_data[case]:
                continue
                
            data = curve_data[case][model]
            train_acc = data.get('train_acc', [])
            test_acc = data.get('test_acc', [])
            
            if train_acc and test_acc:
                final_train = train_acc[-1] * 100 if train_acc[-1] < 10 else train_acc[-1]
                final_test = test_acc[-1] * 100 if test_acc[-1] < 10 else test_acc[-1]
                epochs = len(train_acc)
                
                print(f"  {model:<8} - {epochs} epochs, "
                      f"最终训练准确率: {final_train:.2f}%, "
                      f"最终测试准确率: {final_test:.2f}%")

def main():
    print("""
╔════════════════════════════════════════════════════════════════════╗
║                  SecFedSA 实验结果分析工具                         ║
╚════════════════════════════════════════════════════════════════════╝
    """)
    
    analyze_results()
    analyze_training_curves()
    
    print("\n" + "="*70)
    print("分析完成".center(70))
    print("="*70)
    print("\n提示:")
    print("  - 查看生成的图表文件以可视化结果")
    print("  - 运行 'python run_all_experiments.py' 生成所有图表")
    print("  - 运行 'python main.py' 执行完整实验（需要较长时间）")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
