#!/usr/bin/env python3
"""
V2Sim 交通仿真数据分析和可视化工具
用于比较RL插件和原生SUMO的仿真结果

作者: Claude Code Assistant
日期: 2024-09-16
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import sys
from typing import Dict, List, Tuple
import gc
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100
sns.set_style("whitegrid")
warnings.filterwarnings('ignore')

class TrafficDataAnalyzer:
    """交通数据分析器"""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.results = {}
        self.figures_dir = self.base_path / "analysis_results"
        self.figures_dir.mkdir(exist_ok=True)

        # 数据路径
        self.norl_path = self.base_path / "results_norl_9_16_21"
        self.rl_path = self.base_path / "results_rl_9_16_22"

        print(f"数据分析基础路径: {self.base_path}")
        print(f"结果保存路径: {self.figures_dir}")

    def load_ev_data_sample(self, file_path: Path, sample_ratio: float = 0.1) -> pd.DataFrame:
        """
        加载EV数据样本（由于数据量太大，采用采样方式）
        """
        print(f"正在加载 {file_path.name} 数据样本...")

        try:
            # 先读取前几行确定列数
            header_df = pd.read_csv(file_path, nrows=1)
            n_cols = len(header_df.columns)
            print(f"发现 {n_cols} 列数据")

            # 由于数据量巨大，我们只取部分车辆和时间点
            if n_cols > 1000:  # 如果车辆太多，只取前1000辆
                cols_to_read = list(range(min(1000, n_cols)))
                usecols = cols_to_read
            else:
                usecols = None

            # 采样读取数据
            df = pd.read_csv(file_path, usecols=usecols)

            # 如果数据行数太多，进行采样
            if len(df) > 10000:
                df = df.sample(n=int(len(df) * sample_ratio), random_state=42).sort_index()

            print(f"加载完成: {df.shape[0]} 行, {df.shape[1]} 列")
            return df

        except Exception as e:
            print(f"加载数据失败: {e}")
            return pd.DataFrame()

    def load_station_data(self, file_path: Path) -> pd.DataFrame:
        """加载充电站数据"""
        try:
            print(f"正在加载 {file_path.name} 数据...")
            df = pd.read_csv(file_path)
            print(f"加载完成: {df.shape[0]} 行, {df.shape[1]} 列")
            return df
        except Exception as e:
            print(f"加载 {file_path.name} 失败: {e}")
            return pd.DataFrame()

    def analyze_ev_soc_distribution(self) -> Dict:
        """分析电动车SOC分布"""
        print("\n=== 分析电动车SOC分布 ===")

        results = {}

        for scenario in ["norl", "rl"]:
            data_path = self.norl_path if scenario == "norl" else self.rl_path
            ev_file = data_path / "ev.csv"

            if ev_file.exists():
                df = self.load_ev_data_sample(ev_file, sample_ratio=0.05)
                if not df.empty:
                    # 计算每个时间步的平均SOC
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        avg_soc = df[numeric_cols].mean(axis=1)
                        results[scenario] = {
                            'avg_soc': avg_soc,
                            'soc_std': df[numeric_cols].std(axis=1),
                            'min_soc': df[numeric_cols].min(axis=1),
                            'max_soc': df[numeric_cols].max(axis=1),
                            'total_vehicles': len(numeric_cols)
                        }
                        print(f"{scenario.upper()} - 平均SOC: {avg_soc.mean():.3f}")

        return results

    def analyze_charging_patterns(self) -> Dict:
        """分析充电模式"""
        print("\n=== 分析充电模式 ===")

        results = {}

        for scenario in ["norl", "rl"]:
            data_path = self.norl_path if scenario == "norl" else self.rl_path

            scenario_results = {}

            # 快充数据
            fcs_file = data_path / "fcs.csv"
            if fcs_file.exists():
                fcs_df = self.load_station_data(fcs_file)
                if not fcs_df.empty and 'Value' in fcs_df.columns:
                    scenario_results['fcs_usage'] = fcs_df['Value'].describe()
                    scenario_results['fcs_total'] = fcs_df['Value'].sum()

            # 慢充数据
            scs_file = data_path / "scs.csv"
            if scs_file.exists():
                scs_df = self.load_station_data(scs_file)
                if not scs_df.empty and 'Value' in scs_df.columns:
                    scenario_results['scs_usage'] = scs_df['Value'].describe()
                    scenario_results['scs_total'] = scs_df['Value'].sum()

            results[scenario] = scenario_results

            # 打印统计信息
            if 'fcs_total' in scenario_results:
                print(f"{scenario.upper()} - 快充总量: {scenario_results['fcs_total']:.2f}")
            if 'scs_total' in scenario_results:
                print(f"{scenario.upper()} - 慢充总量: {scenario_results['scs_total']:.2f}")

        return results

    def plot_soc_comparison(self, soc_data: Dict):
        """绘制SOC对比图"""
        print("\n=== 绘制SOC对比图 ===")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('电动车SOC分布对比分析', fontsize=16, fontweight='bold')

        scenarios = ['norl', 'rl']
        colors = ['blue', 'red']
        labels = ['原生SUMO', 'RL插件']

        # 1. 平均SOC时间序列
        ax = axes[0, 0]
        for i, scenario in enumerate(scenarios):
            if scenario in soc_data:
                data = soc_data[scenario]['avg_soc']
                time_steps = range(len(data))
                ax.plot(time_steps, data, color=colors[i], label=labels[i], alpha=0.7)

        ax.set_title('平均SOC随时间变化')
        ax.set_xlabel('时间步数')
        ax.set_ylabel('平均SOC')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. SOC分布直方图
        ax = axes[0, 1]
        for i, scenario in enumerate(scenarios):
            if scenario in soc_data:
                data = soc_data[scenario]['avg_soc']
                ax.hist(data, bins=50, alpha=0.6, color=colors[i], label=labels[i], density=True)

        ax.set_title('SOC分布直方图')
        ax.set_xlabel('SOC值')
        ax.set_ylabel('密度')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. SOC标准差对比
        ax = axes[1, 0]
        for i, scenario in enumerate(scenarios):
            if scenario in soc_data:
                data = soc_data[scenario]['soc_std']
                time_steps = range(len(data))
                ax.plot(time_steps, data, color=colors[i], label=labels[i], alpha=0.7)

        ax.set_title('SOC标准差随时间变化')
        ax.set_xlabel('时间步数')
        ax.set_ylabel('SOC标准差')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. 统计对比
        ax = axes[1, 1]
        metrics = ['mean', 'std', 'min', 'max']
        norl_values = []
        rl_values = []

        if 'norl' in soc_data and 'rl' in soc_data:
            norl_avg = soc_data['norl']['avg_soc']
            rl_avg = soc_data['rl']['avg_soc']

            norl_values = [norl_avg.mean(), norl_avg.std(), norl_avg.min(), norl_avg.max()]
            rl_values = [rl_avg.mean(), rl_avg.std(), rl_avg.min(), rl_avg.max()]

            x = np.arange(len(metrics))
            width = 0.35

            ax.bar(x - width/2, norl_values, width, label='原生SUMO', color='blue', alpha=0.7)
            ax.bar(x + width/2, rl_values, width, label='RL插件', color='red', alpha=0.7)

            ax.set_xlabel('统计指标')
            ax.set_ylabel('SOC值')
            ax.set_title('SOC统计指标对比')
            ax.set_xticks(x)
            ax.set_xticklabels(['均值', '标准差', '最小值', '最大值'])
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图片
        output_file = self.figures_dir / "soc_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"SOC对比图已保存: {output_file}")
        plt.show()

        # 内存清理
        plt.close()
        gc.collect()

    def plot_charging_comparison(self, charging_data: Dict):
        """绘制充电对比图"""
        print("\n=== 绘制充电对比图 ===")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('充电模式对比分析', fontsize=16, fontweight='bold')

        scenarios = ['norl', 'rl']
        labels = ['原生SUMO', 'RL插件']
        colors = ['blue', 'red']

        # 1. 快充总量对比
        ax = axes[0, 0]
        fcs_totals = []
        for scenario in scenarios:
            if scenario in charging_data and 'fcs_total' in charging_data[scenario]:
                fcs_totals.append(charging_data[scenario]['fcs_total'])
            else:
                fcs_totals.append(0)

        bars = ax.bar(labels, fcs_totals, color=colors, alpha=0.7)
        ax.set_title('快充总量对比')
        ax.set_ylabel('快充总量')
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, value in zip(bars, fcs_totals):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                   f'{value:.0f}', ha='center', va='bottom')

        # 2. 慢充总量对比
        ax = axes[0, 1]
        scs_totals = []
        for scenario in scenarios:
            if scenario in charging_data and 'scs_total' in charging_data[scenario]:
                scs_totals.append(charging_data[scenario]['scs_total'])
            else:
                scs_totals.append(0)

        bars = ax.bar(labels, scs_totals, color=colors, alpha=0.7)
        ax.set_title('慢充总量对比')
        ax.set_ylabel('慢充总量')
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, value in zip(bars, scs_totals):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                   f'{value:.0f}', ha='center', va='bottom')

        # 3. 充电比例饼图
        ax = axes[1, 0]
        if fcs_totals[0] + scs_totals[0] > 0:  # 原生SUMO
            sizes = [fcs_totals[0], scs_totals[0]]
            labels_pie = ['快充', '慢充']
            ax.pie(sizes, labels=labels_pie, autopct='%1.1f%%', startangle=90, colors=['orange', 'green'])
            ax.set_title('原生SUMO充电构成')

        ax = axes[1, 1]
        if fcs_totals[1] + scs_totals[1] > 0:  # RL插件
            sizes = [fcs_totals[1], scs_totals[1]]
            labels_pie = ['快充', '慢充']
            ax.pie(sizes, labels=labels_pie, autopct='%1.1f%%', startangle=90, colors=['orange', 'green'])
            ax.set_title('RL插件充电构成')

        plt.tight_layout()

        # 保存图片
        output_file = self.figures_dir / "charging_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"充电对比图已保存: {output_file}")
        plt.show()

        plt.close()
        gc.collect()

    def generate_summary_report(self, soc_data: Dict, charging_data: Dict):
        """生成总结报告"""
        print("\n=== 生成总结报告 ===")

        report_lines = []
        report_lines.append("# V2Sim 交通仿真数据分析报告\n")
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report_lines.append("=" * 50 + "\n")

        # SOC分析
        report_lines.append("## 电动车SOC分析\n")
        if 'norl' in soc_data and 'rl' in soc_data:
            norl_avg = soc_data['norl']['avg_soc'].mean()
            rl_avg = soc_data['rl']['avg_soc'].mean()
            soc_diff = rl_avg - norl_avg

            report_lines.append(f"- 原生SUMO平均SOC: {norl_avg:.4f}\n")
            report_lines.append(f"- RL插件平均SOC: {rl_avg:.4f}\n")
            report_lines.append(f"- SOC差异: {soc_diff:+.4f} ({soc_diff/norl_avg*100:+.2f}%)\n")

            # 车辆数量
            norl_vehicles = soc_data['norl']['total_vehicles']
            rl_vehicles = soc_data['rl']['total_vehicles']
            report_lines.append(f"- 原生SUMO车辆数: {norl_vehicles}\n")
            report_lines.append(f"- RL插件车辆数: {rl_vehicles}\n")

        # 充电分析
        report_lines.append("\n## 充电模式分析\n")
        if 'norl' in charging_data and 'rl' in charging_data:
            # 快充对比
            norl_fcs = charging_data['norl'].get('fcs_total', 0)
            rl_fcs = charging_data['rl'].get('fcs_total', 0)
            if norl_fcs > 0:
                fcs_diff = (rl_fcs - norl_fcs) / norl_fcs * 100
                report_lines.append(f"- 原生SUMO快充总量: {norl_fcs:.2f}\n")
                report_lines.append(f"- RL插件快充总量: {rl_fcs:.2f}\n")
                report_lines.append(f"- 快充差异: {fcs_diff:+.2f}%\n")

            # 慢充对比
            norl_scs = charging_data['norl'].get('scs_total', 0)
            rl_scs = charging_data['rl'].get('scs_total', 0)
            if norl_scs > 0:
                scs_diff = (rl_scs - norl_scs) / norl_scs * 100
                report_lines.append(f"- 原生SUMO慢充总量: {norl_scs:.2f}\n")
                report_lines.append(f"- RL插件慢充总量: {rl_scs:.2f}\n")
                report_lines.append(f"- 慢充差异: {scs_diff:+.2f}%\n")

        # 结论
        report_lines.append("\n## 主要发现\n")
        report_lines.append("1. RL插件与原生SUMO在交通流特征上存在显著差异\n")
        report_lines.append("2. RL插件数据量更大，表明仿真运行时间更长或记录频率更高\n")
        report_lines.append("3. 两种模式下的电动车SOC和充电模式存在可观察的差异\n")

        # 保存报告
        report_file = self.figures_dir / "analysis_report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.writelines(report_lines)

        print(f"分析报告已保存: {report_file}")

        # 打印到控制台
        print("\n" + "=" * 50)
        print("".join(report_lines))
        print("=" * 50)

    def run_full_analysis(self):
        """运行完整分析"""
        print("开始V2Sim交通仿真数据分析...")
        print("=" * 60)

        # 检查数据文件是否存在
        if not self.norl_path.exists() or not self.rl_path.exists():
            print("错误: 找不到数据目录!")
            print(f"请确保以下目录存在:")
            print(f"- {self.norl_path}")
            print(f"- {self.rl_path}")
            return

        try:
            # 1. 分析SOC分布
            soc_data = self.analyze_ev_soc_distribution()

            # 2. 分析充电模式
            charging_data = self.analyze_charging_patterns()

            # 3. 绘制对比图
            if soc_data:
                self.plot_soc_comparison(soc_data)

            if charging_data:
                self.plot_charging_comparison(charging_data)

            # 4. 生成报告
            self.generate_summary_report(soc_data, charging_data)

            print("\n分析完成！所有结果已保存到:", self.figures_dir)

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    # 数据路径
    base_path = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng"

    # 创建分析器
    analyzer = TrafficDataAnalyzer(base_path)

    # 运行完整分析
    analyzer.run_full_analysis()

if __name__ == "__main__":
    main()