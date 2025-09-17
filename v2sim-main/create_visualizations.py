#!/usr/bin/env python3
"""
创建V2Sim仿真数据的可视化图表
使用matplotlib生成对比图表

作者: Claude Code Assistant
日期: 2024-09-16
"""

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

import csv
from pathlib import Path
import random
import statistics
from collections import defaultdict

class TrafficVisualizer:
    """交通数据可视化器"""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.output_dir = self.base_path / "analysis_results"
        self.output_dir.mkdir(exist_ok=True)

        # 数据路径
        self.norl_path = self.base_path / "results_norl_9_16_21"
        self.rl_path = self.base_path / "results_rl_9_16_22"

        print(f"可视化工具初始化完成")
        print(f"数据路径: {self.base_path}")
        print(f"图表保存路径: {self.output_dir}")

    def get_file_stats(self):
        """获取文件统计信息"""
        stats = {}

        for scenario, data_path in [("原生SUMO", self.norl_path), ("RL插件", self.rl_path)]:
            scenario_stats = {}

            for file_name in ["ev.csv", "fcs.csv", "scs.csv", "bus.csv"]:
                file_path = data_path / file_name
                if file_path.exists():
                    size_mb = file_path.stat().st_size / (1024 * 1024)

                    # 计算行数
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        line_count = sum(1 for line in f) - 1  # 减去表头

                    scenario_stats[file_name] = {
                        'size_mb': size_mb,
                        'lines': line_count
                    }

            stats[scenario] = scenario_stats

        return stats

    def sample_ev_soc_data(self, file_path: Path, sample_size: int = 500):
        """采样EV SOC数据"""
        print(f"正在采样 {file_path.name} 的SOC数据...")

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                # 读取表头
                header = next(f).strip().split(',')

                # 查找SOC列
                soc_columns = []
                for i, col in enumerate(header):
                    if '#soc' in col.lower():
                        soc_columns.append(i)
                        if len(soc_columns) >= 50:  # 只分析前50个车辆
                            break

                if not soc_columns:
                    print("未找到SOC数据")
                    return []

                print(f"找到 {len(soc_columns)} 个SOC数据列")

                # 读取所有行并采样
                all_lines = list(f)
                if len(all_lines) > sample_size:
                    sampled_lines = random.sample(all_lines, sample_size)
                else:
                    sampled_lines = all_lines

                # 提取SOC数据
                soc_time_series = []
                for line_num, line in enumerate(sampled_lines):
                    try:
                        values = line.strip().split(',')

                        # 计算该时间步的平均SOC
                        valid_socs = []
                        for col_idx in soc_columns:
                            if col_idx < len(values):
                                try:
                                    soc_val = float(values[col_idx])
                                    if 0 <= soc_val <= 1:
                                        valid_socs.append(soc_val)
                                except ValueError:
                                    continue

                        if valid_socs:
                            avg_soc = statistics.mean(valid_socs)
                            soc_time_series.append(avg_soc)

                    except Exception:
                        continue

                print(f"成功提取 {len(soc_time_series)} 个时间点的SOC数据")
                return soc_time_series

        except Exception as e:
            print(f"采样失败: {e}")
            return []

    def sample_charging_data(self, file_path: Path):
        """采样充电站数据"""
        print(f"正在采样 {file_path.name} 的充电数据...")

        try:
            charging_values = []

            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                reader = csv.DictReader(f)

                for row in reader:
                    if 'Value' in row:
                        try:
                            val = float(row['Value'])
                            if val > 0:
                                charging_values.append(val)
                        except ValueError:
                            continue

            print(f"提取了 {len(charging_values)} 个充电数据点")
            return charging_values

        except Exception as e:
            print(f"采样失败: {e}")
            return []

    def create_comparison_charts(self):
        """创建对比图表"""
        if not HAS_MATPLOTLIB:
            print("错误: 未安装matplotlib，无法生成图表")
            print("请运行: pip install matplotlib")
            return

        print("\n=== 创建对比图表 ===")

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False

        # 1. 文件统计对比图
        self.create_file_stats_chart()

        # 2. SOC对比图
        self.create_soc_comparison_chart()

        # 3. 充电数据对比图
        self.create_charging_comparison_chart()

        print("所有图表生成完成!")

    def create_file_stats_chart(self):
        """创建文件统计对比图"""
        print("正在创建文件统计对比图...")

        stats = self.get_file_stats()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('V2Sim仿真数据统计对比', fontsize=16, fontweight='bold')

        files = ['ev.csv', 'fcs.csv', 'scs.csv', 'bus.csv']
        file_labels = ['车辆数据', '快充站', '慢充站', '公交数据']

        # 文件大小对比
        norl_sizes = [stats['原生SUMO'][f]['size_mb'] for f in files if f in stats['原生SUMO']]
        rl_sizes = [stats['RL插件'][f]['size_mb'] for f in files if f in stats['RL插件']]

        x_pos = range(len(file_labels))
        width = 0.35

        ax1.bar([x - width/2 for x in x_pos], norl_sizes, width, label='原生SUMO', color='blue', alpha=0.7)
        ax1.bar([x + width/2 for x in x_pos], rl_sizes, width, label='RL插件', color='red', alpha=0.7)

        ax1.set_xlabel('数据文件')
        ax1.set_ylabel('文件大小 (MB)')
        ax1.set_title('文件大小对比')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(file_labels)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 数据行数对比
        norl_lines = [stats['原生SUMO'][f]['lines']/1000 for f in files if f in stats['原生SUMO']]  # 转换为千行
        rl_lines = [stats['RL插件'][f]['lines']/1000 for f in files if f in stats['RL插件']]

        ax2.bar([x - width/2 for x in x_pos], norl_lines, width, label='原生SUMO', color='blue', alpha=0.7)
        ax2.bar([x + width/2 for x in x_pos], rl_lines, width, label='RL插件', color='red', alpha=0.7)

        ax2.set_xlabel('数据文件')
        ax2.set_ylabel('数据行数 (千行)')
        ax2.set_title('数据量对比')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(file_labels)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.output_dir / "file_stats_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"文件统计图已保存: {output_file}")
        plt.close()

    def create_soc_comparison_chart(self):
        """创建SOC对比图"""
        print("正在创建SOC对比图...")

        # 采样SOC数据
        norl_soc = self.sample_ev_soc_data(self.norl_path / "ev.csv", 300)
        rl_soc = self.sample_ev_soc_data(self.rl_path / "ev.csv", 300)

        if not norl_soc or not rl_soc:
            print("警告: 无法提取SOC数据，跳过SOC图表生成")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('电动车SOC对比分析', fontsize=16, fontweight='bold')

        # 1. SOC时间序列
        ax1.plot(range(len(norl_soc)), norl_soc, color='blue', alpha=0.7, label='原生SUMO', linewidth=1)
        ax1.plot(range(len(rl_soc)), rl_soc, color='red', alpha=0.7, label='RL插件', linewidth=1)
        ax1.set_xlabel('时间步')
        ax1.set_ylabel('平均SOC')
        ax1.set_title('SOC随时间变化')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. SOC分布直方图
        ax2.hist(norl_soc, bins=30, alpha=0.6, color='blue', label='原生SUMO', density=True)
        ax2.hist(rl_soc, bins=30, alpha=0.6, color='red', label='RL插件', density=True)
        ax2.set_xlabel('SOC值')
        ax2.set_ylabel('密度')
        ax2.set_title('SOC分布直方图')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 统计对比柱状图
        norl_stats = [statistics.mean(norl_soc), statistics.median(norl_soc),
                      statistics.stdev(norl_soc), min(norl_soc), max(norl_soc)]
        rl_stats = [statistics.mean(rl_soc), statistics.median(rl_soc),
                    statistics.stdev(rl_soc), min(rl_soc), max(rl_soc)]

        stat_labels = ['平均值', '中位数', '标准差', '最小值', '最大值']
        x_pos = range(len(stat_labels))
        width = 0.35

        ax3.bar([x - width/2 for x in x_pos], norl_stats, width, label='原生SUMO', color='blue', alpha=0.7)
        ax3.bar([x + width/2 for x in x_pos], rl_stats, width, label='RL插件', color='red', alpha=0.7)
        ax3.set_xlabel('统计指标')
        ax3.set_ylabel('SOC值')
        ax3.set_title('SOC统计指标对比')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(stat_labels, rotation=15)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 箱线图
        ax4.boxplot([norl_soc, rl_soc], labels=['原生SUMO', 'RL插件'])
        ax4.set_ylabel('SOC值')
        ax4.set_title('SOC分布箱线图')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.output_dir / "soc_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"SOC对比图已保存: {output_file}")
        plt.close()

    def create_charging_comparison_chart(self):
        """创建充电数据对比图"""
        print("正在创建充电对比图...")

        # 采样充电数据
        charging_data = {}
        for station_type, station_name in [('fcs', '快充站'), ('scs', '慢充站')]:
            charging_data[station_type] = {}

            for scenario, data_path in [('原生SUMO', self.norl_path), ('RL插件', self.rl_path)]:
                file_path = data_path / f"{station_type}.csv"
                if file_path.exists():
                    values = self.sample_charging_data(file_path)
                    if values:
                        charging_data[station_type][scenario] = {
                            'values': values,
                            'total': sum(values),
                            'mean': statistics.mean(values),
                            'count': len(values)
                        }

        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('充电模式对比分析', fontsize=16, fontweight='bold')

        # 1. 快充总量对比
        if 'fcs' in charging_data:
            scenarios = list(charging_data['fcs'].keys())
            totals = [charging_data['fcs'][s]['total'] for s in scenarios]

            ax1.bar(scenarios, totals, color=['blue', 'red'], alpha=0.7)
            ax1.set_ylabel('总充电量')
            ax1.set_title('快充总量对比')
            ax1.grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(totals):
                ax1.text(i, v, f'{v:.0f}', ha='center', va='bottom')

        # 2. 慢充总量对比
        if 'scs' in charging_data:
            scenarios = list(charging_data['scs'].keys())
            totals = [charging_data['scs'][s]['total'] for s in scenarios]

            ax2.bar(scenarios, totals, color=['blue', 'red'], alpha=0.7)
            ax2.set_ylabel('总充电量')
            ax2.set_title('慢充总量对比')
            ax2.grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(totals):
                ax2.text(i, v, f'{v:.0f}', ha='center', va='bottom')

        # 3. 充电次数对比
        if 'fcs' in charging_data and 'scs' in charging_data:
            scenarios = ['原生SUMO', 'RL插件']
            fcs_counts = [charging_data['fcs'].get(s, {}).get('count', 0) for s in scenarios]
            scs_counts = [charging_data['scs'].get(s, {}).get('count', 0) for s in scenarios]

            x_pos = range(len(scenarios))
            width = 0.35

            ax3.bar([x - width/2 for x in x_pos], fcs_counts, width, label='快充', color='orange', alpha=0.7)
            ax3.bar([x + width/2 for x in x_pos], scs_counts, width, label='慢充', color='green', alpha=0.7)
            ax3.set_xlabel('仿真方案')
            ax3.set_ylabel('充电次数')
            ax3.set_title('充电次数对比')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(scenarios)
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 4. 平均充电量对比
        if 'fcs' in charging_data and 'scs' in charging_data:
            fcs_means = [charging_data['fcs'].get(s, {}).get('mean', 0) for s in scenarios]
            scs_means = [charging_data['scs'].get(s, {}).get('mean', 0) for s in scenarios]

            ax4.bar([x - width/2 for x in x_pos], fcs_means, width, label='快充', color='orange', alpha=0.7)
            ax4.bar([x + width/2 for x in x_pos], scs_means, width, label='慢充', color='green', alpha=0.7)
            ax4.set_xlabel('仿真方案')
            ax4.set_ylabel('平均充电量')
            ax4.set_title('平均充电量对比')
            ax4.set_xticks(x_pos)
            ax4.set_xticklabels(scenarios)
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.output_dir / "charging_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"充电对比图已保存: {output_file}")
        plt.close()

def main():
    """主函数"""
    base_path = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng"

    visualizer = TrafficVisualizer(base_path)

    if HAS_MATPLOTLIB:
        visualizer.create_comparison_charts()
    else:
        print("matplotlib未安装，无法生成图表")
        print("要安装matplotlib，请运行: pip install matplotlib")

if __name__ == "__main__":
    main()