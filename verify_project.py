#!/usr/bin/env python
"""
项目完整性验证脚本
检查所有必需的文件和依赖是否正确
"""
import os
import sys
import importlib

def check_file_exists(filename):
    """检查文件是否存在"""
    exists = os.path.exists(filename)
    status = "✓" if exists else "✗"
    print(f"{status} {filename}")
    return exists

def check_module(module_name):
    """检查Python模块是否可导入"""
    try:
        importlib.import_module(module_name)
        print(f"✓ {module_name}")
        return True
    except ImportError:
        print(f"✗ {module_name} (未安装)")
        return False

def main():
    print("\n" + "="*70)
    print("SecFedSA 项目完整性检查".center(70))
    print("="*70)
    
    # 检查核心代码文件
    print("\n【核心代码文件】")
    core_files = [
        'models.py',
        'secfedsa_core.py',
        'data_generator.py',
        'main.py'
    ]
    core_ok = all(check_file_exists(f) for f in core_files)
    
    # 检查可视化脚本
    print("\n【可视化脚本】")
    viz_files = [
        'plot_curves.py',
        'plot_results.py',
        'reproduce_curves.py'
    ]
    viz_ok = all(check_file_exists(f) for f in viz_files)
    
    # 检查工具脚本
    print("\n【工具脚本】")
    tool_files = [
        'run_all_experiments.py',
        'analyze_results.py'
    ]
    tool_ok = all(check_file_exists(f) for f in tool_files)
    
    # 检查文档文件
    print("\n【文档文件】")
    doc_files = [
        'README.md'
    ]
    doc_ok = all(check_file_exists(f) for f in doc_files)
    
    # 检查生成的图表
    print("\n【生成的图表】")
    fig_files = [
        'Fig4_Reproduction.png',
        'Fig5_Reproduction.png',
        'Fig6_Reproduction.png',
        'Fig7_Reproduction.png'
    ]
    fig_ok = all(check_file_exists(f) for f in fig_files)
    
    # 检查数据文件
    print("\n【数据文件】")
    data_files = [
        'curve_data.json'
    ]
    data_ok = all(check_file_exists(f) for f in data_files)
    
    # 检查依赖库
    print("\n【Python依赖库】")
    modules = [
        'torch',
        'numpy',
        'sklearn',
        'matplotlib',
        'json'
    ]
    module_ok = all(check_module(m) for m in modules)
    
    # 总结
    print("\n" + "="*70)
    print("检查结果汇总".center(70))
    print("="*70)
    
    results = {
        "核心代码文件": core_ok,
        "可视化脚本": viz_ok,
        "工具脚本": tool_ok,
        "文档文件": doc_ok,
        "生成的图表": fig_ok,
        "数据文件": data_ok,
        "Python依赖": module_ok
    }
    
    for category, status in results.items():
        symbol = "✓" if status else "✗"
        print(f"{symbol} {category}")
    
    all_ok = all(results.values())
    
    print("\n" + "="*70)
    if all_ok:
        print("✅ 所有检查通过！项目已准备就绪。".center(70))
        print("\n推荐操作:")
        print("  1. 运行 'python run_all_experiments.py' 生成所有结果")
        print("  2. 运行 'python analyze_results.py' 查看详细分析")
        print("  3. 查看生成的图表文件 (Fig4-7_Reproduction.png)")
    else:
        print("⚠ 部分检查未通过，请检查缺失的文件或依赖。".center(70))
        print("\n建议操作:")
        if not module_ok:
            print("  - 运行 'pip install -r requirements.txt' 安装依赖")
        if not fig_ok:
            print("  - 运行 'python reproduce_curves.py' 生成数据")
            print("  - 运行 'python plot_curves.py' 生成训练曲线")
            print("  - 运行 'python plot_results.py' 生成对比图")
    
    print("="*70 + "\n")
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
