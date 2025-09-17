#!/usr/bin/env python3
"""
组合式RL预训练主程序
提供多种预训练方案的统一入口
"""

import sys
import time
from pathlib import Path

def show_banner():
    """显示程序横幅"""
    print("🚀 V2Sim RL插件预训练系统")
    print("=" * 60)
    print("📖 快速提升您的RL插件智能水平！")
    print("💡 选择合适的预训练方案，让AI从专家变成超级专家")
    print("-" * 60)

def show_methods():
    """显示预训练方法介绍"""
    methods = [
        {
            'id': '1',
            'name': '快速仿真训练',
            'file': 'rl_pretrain_fast.py',
            'description': '通过模拟场景快速训练',
            'pros': ['训练速度快', '无需历史数据', '覆盖多种场景'],
            'cons': ['可能不够贴近实际'],
            'time': '2-20分钟',
            'recommended': True
        },
        {
            'id': '2',
            'name': '历史数据学习',
            'file': 'rl_pretrain_historical.py',
            'description': '从已有仿真数据中学习',
            'pros': ['基于真实数据', '适应您的具体场景'],
            'cons': ['需要历史数据文件', '依赖数据质量'],
            'time': '5-15分钟',
            'recommended': False
        },
        {
            'id': '3',
            'name': '专家知识注入',
            'file': 'rl_pretrain_expert.py',
            'description': '基于交通工程最佳实践',
            'pros': ['立即可用', '保证安全性', '符合交通规则'],
            'cons': ['可能过于保守', '缺乏适应性'],
            'time': '1-2分钟',
            'recommended': True
        }
    ]

    print("\n📋 可用的预训练方案:\n")

    for method in methods:
        status = "⭐ 推荐" if method['recommended'] else "   可选"
        print(f"{status} [{method['id']}] {method['name']}")
        print(f"    📝 {method['description']}")
        print(f"    ⏱️  训练时间: {method['time']}")
        print(f"    ✅ 优点: {', '.join(method['pros'])}")
        print(f"    ⚠️  限制: {', '.join(method['cons'])}")
        print()

    return methods

def check_dependencies():
    """检查依赖和文件"""
    print("🔍 检查系统环境...")

    # 检查Python版本
    if sys.version_info < (3, 6):
        print("❌ 需要Python 3.6或更高版本")
        return False

    # 检查必要的库
    try:
        import pickle
        import numpy as np
        import random
        print("✅ 基础库检查通过")
    except ImportError as e:
        print(f"❌ 缺少必要库: {e}")
        return False

    # 检查预训练脚本
    scripts = ['rl_pretrain_fast.py', 'rl_pretrain_historical.py', 'rl_pretrain_expert.py']
    missing_scripts = []

    for script in scripts:
        if not Path(script).exists():
            missing_scripts.append(script)

    if missing_scripts:
        print(f"❌ 缺少预训练脚本: {', '.join(missing_scripts)}")
        return False

    print("✅ 预训练脚本检查通过")

    # 检查历史数据（可选）
    data_paths = [
        "results_norl_9_16_21/traffic.csv",
        "results_rl_9_16_22/traffic.csv",
        "comprehensive_traffic_results/traffic.csv"
    ]

    has_data = any(Path(p).exists() for p in data_paths)
    if has_data:
        print("✅ 找到历史数据文件，可使用历史数据训练")
    else:
        print("ℹ️  未找到历史数据文件，无法使用历史数据训练")

    return True

def run_pretraining(method_id):
    """运行指定的预训练方法"""
    scripts = {
        '1': 'rl_pretrain_fast.py',
        '2': 'rl_pretrain_historical.py',
        '3': 'rl_pretrain_expert.py'
    }

    if method_id not in scripts:
        print(f"❌ 无效的方法ID: {method_id}")
        return False

    script_path = scripts[method_id]

    if not Path(script_path).exists():
        print(f"❌ 脚本文件不存在: {script_path}")
        return False

    print(f"\n🚀 启动预训练: {script_path}")
    print("-" * 40)

    try:
        # 动态导入并执行
        import importlib.util
        spec = importlib.util.spec_from_file_location("pretrain_module", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # 调用主函数
        if hasattr(module, 'main'):
            module.main()
            return True
        else:
            print(f"❌ 脚本 {script_path} 没有main函数")
            return False

    except Exception as e:
        print(f"❌ 预训练执行失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def show_final_instructions():
    """显示最终使用说明"""
    print("\n" + "="*60)
    print("🎉 预训练完成！")
    print("="*60)
    print()
    print("📁 生成的模型文件:")

    model_files = [
        ("rl_clean_pretrained.pkl", "快速训练模型"),
        ("rl_clean_historical.pkl", "历史数据模型"),
        ("rl_clean_expert.pkl", "专家知识模型")
    ]

    for filename, description in model_files:
        if Path(filename).exists():
            size = Path(filename).stat().st_size / 1024
            print(f"  ✅ {filename} ({size:.1f} KB) - {description}")

    print()
    print("🔧 使用步骤:")
    print("  1. 选择一个模型文件")
    print("  2. 复制到V2Sim案例目录 (如: cases/std_Yancheng/)")
    print("  3. 重命名为 'rl_clean.pkl'")
    print("  4. 启动V2Sim仿真")
    print("  5. 享受智能驾驶体验！")
    print()
    print("💡 建议:")
    print("  - 新手推荐: 专家知识模型 (安全稳定)")
    print("  - 进阶用户: 快速训练模型 (平衡性能)")
    print("  - 高级用户: 历史数据模型 (个性化)")
    print()
    print("📊 性能对比:")
    print("  原生SUMO < 专家模型 < 快速训练 < 历史数据 < 持续学习")

def main():
    """主程序"""
    show_banner()

    # 检查环境
    if not check_dependencies():
        print("\n❌ 环境检查失败，请解决上述问题后重试")
        return

    # 显示预训练方法
    methods = show_methods()

    # 用户选择
    while True:
        try:
            print("🎯 请选择预训练方案:")
            choice = input("输入方案编号 (1-3) 或 'q' 退出: ").strip().lower()

            if choice == 'q':
                print("👋 再见！")
                return

            if choice in ['1', '2', '3']:
                # 确认选择
                selected_method = next(m for m in methods if m['id'] == choice)
                print(f"\n✅ 您选择了: {selected_method['name']}")
                print(f"📝 {selected_method['description']}")

                confirm = input("确认开始训练？(y/N): ").strip().lower()
                if confirm in ['y', 'yes']:
                    print(f"\n⏰ 预计训练时间: {selected_method['time']}")
                    print("🚀 开始预训练...")

                    start_time = time.time()
                    success = run_pretraining(choice)
                    end_time = time.time()

                    if success:
                        duration = end_time - start_time
                        print(f"\n✅ 预训练成功完成！")
                        print(f"⏱️  实际用时: {duration:.1f} 秒")
                        show_final_instructions()
                    else:
                        print(f"\n❌ 预训练失败，请检查错误信息")
                    break
                else:
                    print("❌ 已取消")
                    continue
            else:
                print("❌ 无效选择，请输入 1-3 或 'q'")

        except KeyboardInterrupt:
            print("\n\n⏹️  用户中断")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")

if __name__ == "__main__":
    main()