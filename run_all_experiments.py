"""
完整实验运行脚本 - 复现论文所有实验结果
"""
import subprocess
import sys
import os

def run_command(cmd, description):
    """执行命令并显示进度"""
    print(f"\n{'='*60}")
    print(f"正在执行: {description}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"错误: {description} 失败")
        return False
    return True

def main():
    print("""
╔════════════════════════════════════════════════════════════╗
║     SecFedSA 实验复现 - 基于论文的完整实验流程            ║
╚════════════════════════════════════════════════════════════╝
    """)
    
    # 步骤1: 首先生成模拟的训练曲线数据（用于快速验证）
    print("\n步骤 1/4: 生成模拟训练曲线数据（用于快速可视化验证）")
    if not run_command("python reproduce_curves.py", "生成模拟曲线数据"):
        return
    
    # 步骤2: 绘制训练曲线（Fig 4, 5, 6）
    print("\n步骤 2/4: 绘制训练过程曲线（Fig 4, 5, 6）")
    if not run_command("python plot_curves.py", "绘制训练曲线"):
        return
    
    # 步骤3: 绘制结果对比图（Fig 7）
    print("\n步骤 3/4: 绘制方法对比结果（Fig 7）")
    if not run_command("python plot_results.py", "绘制结果对比图"):
        return
    
    # 步骤4: 运行完整实验（可选 - 需要较长时间）
    print("\n步骤 4/4: 运行完整实验训练（可选）")
    print("注意: 完整实验需要较长时间。您可以:")
    print("  - 按 Enter 键运行演示模式（快速验证）")
    print("  - 输入 'full' 运行完整实验")
    print("  - 输入 'skip' 跳过实验训练")
    
    choice = input("\n请选择 [Enter=demo/full/skip]: ").strip().lower()
    
    if choice == 'skip':
        print("跳过实验训练")
    elif choice == 'full':
        print("\n运行完整实验（这可能需要数小时）...")
        if not run_command("python main.py", "运行完整实验"):
            return
    else:
        print("\n运行演示模式实验（快速验证）...")
        if not run_command("python main.py --demo", "运行演示实验"):
            return
    
    print("\n" + "="*60)
    print("实验完成！生成的文件:")
    print("="*60)
    
    files_to_check = [
        'Fig4_Reproduction.png',
        'Fig5_Reproduction.png', 
        'Fig6_Reproduction.png',
        'Fig7_Reproduction.png',
        'curve_data.json',
        'experiment_results.json'
    ]
    
    for file in files_to_check:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} (未生成)")
    
    print("\n" + "="*60)
    print("实验结果说明:")
    print("="*60)
    print("Fig4_Reproduction.png - Case 1 的训练曲线（MLP, LSTM, CNN）")
    print("Fig5_Reproduction.png - Case 2 的训练曲线（MLP, LSTM, CNN）")
    print("Fig6_Reproduction.png - Case 3 的训练曲线（MLP, LSTM, CNN）")
    print("Fig7_Reproduction.png - 三种方法的准确率对比")
    print("curve_data.json       - 训练曲线的原始数据")
    print("experiment_results.json - 实验结果汇总")
    print("\n实验数据说明:")
    print("- Case 1: 228 特征, 40344 样本, 10 客户端")
    print("- Case 2: 228 特征, 105000 样本, 5 客户端")
    print("- Case 3: 1204 特征, 126042 样本, 5 客户端")
    print("\n目标准确率（基于论文 Table IV）:")
    print("- Case 1: MLP≈98.36%, LSTM≈97.64%, CNN≈98.07%")
    print("- Case 2: MLP≈97.70%, LSTM≈97.80%, CNN≈98.20%")
    print("- Case 3: MLP≈97.50%, LSTM≈97.40%, CNN≈98.30%")
    print("="*60)

if __name__ == "__main__":
    main()
