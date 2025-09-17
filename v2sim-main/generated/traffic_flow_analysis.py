#!/usr/bin/env python3
"""
V2Sim 交通流数据深度分析工具
分析EV SOC数据、充电行为和交通流特征的实际内容差异

作者: Claude Code Assistant
日期: 2024-09-16
"""

import csv
import random
import statistics
from pathlib import Path
from collections import defaultdict, Counter
import json

try:
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

class TrafficFlowAnalyzer:
    """交通流数据分析器"""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.output_dir = self.base_path / "traffic_flow_results"
        self.output_dir.mkdir(exist_ok=True)

        self.norl_path = self.base_path / "results_norl_9_16_21"
        self.rl_path = self.base_path / "results_rl_9_16_22"

        print(f"交通流分析器初始化完成")
        print(f"结果保存路径: {self.output_dir}")

    def parse_ev_data_structure(self, file_path: Path):
        """解析EV数据结构"""
        print(f"\n分析 {file_path.name} 的数据结构...")

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline().strip()

                # 检查格式类型
                if first_line == 'C':
                    # 第一行是'C'，第二行是列名
                    columns = f.readline().strip()
                    sample_data = f.readline().strip()

                    col_list = columns.split(',')
                    data_list = sample_data.split(',')

                    print(f"数据格式: 宽表格式")
                    print(f"总列数: {len(col_list)}")

                    # 分析SOC列
                    soc_cols = [i for i, col in enumerate(col_list) if '#soc' in col.lower()]
                    print(f"SOC数据列: {len(soc_cols)} 个车辆")

                    return {
                        'format': 'wide',
                        'total_columns': len(col_list),
                        'soc_columns': soc_cols,
                        'vehicle_count': len(soc_cols),
                        'sample_row': data_list[:10]
                    }

                elif 'Time,Item,Value' in first_line:
                    # 长格式数据
                    print(f"数据格式: 长表格式 (Time,Item,Value)")

                    # 采样一些数据
                    items = set()
                    for _ in range(1000):
                        try:
                            line = f.readline()
                            if not line:
                                break
                            parts = line.strip().split(',')
                            if len(parts) >= 2:
                                items.add(parts[1])
                        except:
                            continue

                    return {
                        'format': 'long',
                        'unique_items': len(items),
                        'sample_items': list(items)[:20]
                    }

        except Exception as e:
            print(f"解析失败: {e}")
            return {}

    def extract_soc_time_series(self, file_path: Path, max_vehicles=50, sample_rows=1000):
        """提取SOC时间序列数据"""
        print(f"\n提取 {file_path.name} 的SOC时间序列...")

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline().strip()

                if first_line == 'C':
                    # 宽表格式
                    columns = f.readline().strip().split(',')

                    # 找到SOC列
                    soc_indices = []
                    for i, col in enumerate(columns):
                        if '#soc' in col.lower():
                            soc_indices.append(i)
                            if len(soc_indices) >= max_vehicles:
                                break

                    if not soc_indices:
                        print("未找到SOC列")
                        return {}

                    print(f"分析 {len(soc_indices)} 个车辆的SOC数据")

                    # 读取数据行
                    all_lines = []
                    for line in f:
                        all_lines.append(line.strip())
                        if len(all_lines) >= sample_rows * 2:  # 多读一些以便采样
                            break

                    # 随机采样
                    if len(all_lines) > sample_rows:
                        sampled_lines = random.sample(all_lines, sample_rows)
                    else:
                        sampled_lines = all_lines

                    # 解析SOC数据
                    time_series = []
                    vehicle_socs = {f'v{i}': [] for i in range(len(soc_indices))}

                    for line in sampled_lines:
                        try:
                            values = line.split(',')

                            # 提取SOC值
                            row_socs = []
                            for j, soc_idx in enumerate(soc_indices):
                                if soc_idx < len(values):
                                    try:
                                        soc_val = float(values[soc_idx])
                                        if 0 <= soc_val <= 1:  # 有效SOC范围
                                            row_socs.append(soc_val)
                                            vehicle_socs[f'v{j}'].append(soc_val)
                                    except ValueError:
                                        continue

                            if row_socs:
                                avg_soc = statistics.mean(row_socs)
                                time_series.append({
                                    'avg_soc': avg_soc,
                                    'min_soc': min(row_socs),
                                    'max_soc': max(row_socs),
                                    'soc_range': max(row_socs) - min(row_socs),
                                    'vehicle_count': len(row_socs)
                                })

                        except Exception:
                            continue

                    if time_series:
                        # 计算整体统计
                        avg_socs = [t['avg_soc'] for t in time_series]
                        min_socs = [t['min_soc'] for t in time_series]
                        max_socs = [t['max_soc'] for t in time_series]
                        soc_ranges = [t['soc_range'] for t in time_series]

                        return {
                            'time_series': time_series,
                            'vehicle_socs': vehicle_socs,
                            'summary_stats': {
                                'avg_soc_mean': statistics.mean(avg_socs),
                                'avg_soc_std': statistics.stdev(avg_socs) if len(avg_socs) > 1 else 0,
                                'min_soc_mean': statistics.mean(min_socs),
                                'max_soc_mean': statistics.mean(max_socs),
                                'soc_range_mean': statistics.mean(soc_ranges),
                                'sample_size': len(time_series),
                                'vehicles_analyzed': len(soc_indices)
                            }
                        }

        except Exception as e:
            print(f"SOC提取失败: {e}")

        return {}

    def extract_charging_patterns(self, file_path: Path):
        """提取充电模式数据"""
        print(f"\n分析 {file_path.name} 的充电模式...")

        try:
            charging_events = []
            time_distribution = defaultdict(int)
            value_distribution = []

            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                # 跳过第一行如果是标题
                first_line = f.readline()
                if 'Time' not in first_line:
                    f.seek(0)

                reader = csv.DictReader(f)

                for row in reader:
                    try:
                        time_val = float(row.get('Time', 0))
                        item_val = row.get('Item', '')
                        value_val = float(row.get('Value', 0))

                        if value_val > 0:  # 只考虑正值（实际充电）
                            charging_events.append({
                                'time': time_val,
                                'item': item_val,
                                'value': value_val
                            })

                            # 时间分布（按小时）
                            hour = int(time_val // 3600)
                            time_distribution[hour] += 1

                            value_distribution.append(value_val)

                    except (ValueError, KeyError):
                        continue

            if charging_events:
                return {
                    'total_events': len(charging_events),
                    'total_energy': sum(value_distribution),
                    'avg_charging_power': statistics.mean(value_distribution),
                    'median_charging_power': statistics.median(value_distribution),
                    'max_charging_power': max(value_distribution),
                    'time_distribution': dict(time_distribution),
                    'peak_hour': max(time_distribution.items(), key=lambda x: x[1])[0] if time_distribution else 0,
                    'sample_events': charging_events[:10]
                }

        except Exception as e:
            print(f"充电数据分析失败: {e}")

        return {}

    def create_soc_comparison_plots(self, norl_data, rl_data):
        """创建SOC对比图表"""
        if not HAS_MATPLOTLIB or not norl_data or not rl_data:
            return

        print("\n创建SOC对比图表...")

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('电动车SOC交通流对比分析', fontsize=16, fontweight='bold')

        # 1. 平均SOC时间序列
        if 'time_series' in norl_data and 'time_series' in rl_data:
            norl_socs = [t['avg_soc'] for t in norl_data['time_series']]
            rl_socs = [t['avg_soc'] for t in rl_data['time_series']]

            ax1.plot(range(len(norl_socs)), norl_socs, 'b-', alpha=0.7, label='原生SUMO', linewidth=1)
            ax1.plot(range(len(rl_socs)), rl_socs, 'r-', alpha=0.7, label='RL插件', linewidth=1)
            ax1.set_xlabel('时间步')
            ax1.set_ylabel('平均SOC')
            ax1.set_title('SOC随时间变化对比')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # 2. SOC分布直方图
        if 'time_series' in norl_data and 'time_series' in rl_data:
            norl_socs = [t['avg_soc'] for t in norl_data['time_series']]
            rl_socs = [t['avg_soc'] for t in rl_data['time_series']]

            ax2.hist(norl_socs, bins=30, alpha=0.6, color='blue', label='原生SUMO', density=True)
            ax2.hist(rl_socs, bins=30, alpha=0.6, color='red', label='RL插件', density=True)
            ax2.set_xlabel('SOC值')
            ax2.set_ylabel('密度')
            ax2.set_title('SOC分布对比')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # 3. 统计指标对比
        if 'summary_stats' in norl_data and 'summary_stats' in rl_data:
            metrics = ['avg_soc_mean', 'avg_soc_std', 'min_soc_mean', 'max_soc_mean', 'soc_range_mean']
            metric_labels = ['平均SOC', 'SOC标准差', '最低SOC', '最高SOC', 'SOC变化范围']

            norl_values = [norl_data['summary_stats'][m] for m in metrics]
            rl_values = [rl_data['summary_stats'][m] for m in metrics]

            x = range(len(metrics))
            width = 0.35

            ax3.bar([i - width/2 for i in x], norl_values, width, label='原生SUMO', color='blue', alpha=0.7)
            ax3.bar([i + width/2 for i in x], rl_values, width, label='RL插件', color='red', alpha=0.7)
            ax3.set_xlabel('指标')
            ax3.set_ylabel('SOC值')
            ax3.set_title('SOC统计指标对比')
            ax3.set_xticks(x)
            ax3.set_xticklabels(metric_labels, rotation=15)
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 4. SOC变化范围对比
        if 'time_series' in norl_data and 'time_series' in rl_data:
            norl_ranges = [t['soc_range'] for t in norl_data['time_series']]
            rl_ranges = [t['soc_range'] for t in rl_data['time_series']]

            ax4.plot(range(len(norl_ranges)), norl_ranges, 'b-', alpha=0.7, label='原生SUMO', linewidth=1)
            ax4.plot(range(len(rl_ranges)), rl_ranges, 'r-', alpha=0.7, label='RL插件', linewidth=1)
            ax4.set_xlabel('时间步')
            ax4.set_ylabel('SOC变化范围')
            ax4.set_title('车辆间SOC差异对比')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.output_dir / "soc_traffic_flow_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"SOC交通流对比图已保存: {output_file}")
        plt.close()

    def create_charging_comparison_plots(self, norl_fcs, norl_scs, rl_fcs, rl_scs):
        """创建充电模式对比图表"""
        if not HAS_MATPLOTLIB:
            return

        print("\n创建充电模式对比图表...")

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('充电行为模式对比分析', fontsize=16, fontweight='bold')

        # 1. 总充电量对比
        scenarios = ['原生SUMO', 'RL插件']
        fcs_totals = [
            norl_fcs.get('total_energy', 0),
            rl_fcs.get('total_energy', 0)
        ]
        scs_totals = [
            norl_scs.get('total_energy', 0),
            rl_scs.get('total_energy', 0)
        ]

        x = range(len(scenarios))
        width = 0.35

        ax1.bar([i - width/2 for i in x], fcs_totals, width, label='快充', color='orange', alpha=0.7)
        ax1.bar([i + width/2 for i in x], scs_totals, width, label='慢充', color='green', alpha=0.7)
        ax1.set_xlabel('仿真方案')
        ax1.set_ylabel('总充电量')
        ax1.set_title('充电总量对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(scenarios)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 充电事件次数对比
        fcs_events = [
            norl_fcs.get('total_events', 0),
            rl_fcs.get('total_events', 0)
        ]
        scs_events = [
            norl_scs.get('total_events', 0),
            rl_scs.get('total_events', 0)
        ]

        ax2.bar([i - width/2 for i in x], fcs_events, width, label='快充', color='orange', alpha=0.7)
        ax2.bar([i + width/2 for i in x], scs_events, width, label='慢充', color='green', alpha=0.7)
        ax2.set_xlabel('仿真方案')
        ax2.set_ylabel('充电事件次数')
        ax2.set_title('充电频次对比')
        ax2.set_xticks(x)
        ax2.set_xticklabels(scenarios)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 平均充电功率对比
        fcs_power = [
            norl_fcs.get('avg_charging_power', 0),
            rl_fcs.get('avg_charging_power', 0)
        ]
        scs_power = [
            norl_scs.get('avg_charging_power', 0),
            rl_scs.get('avg_charging_power', 0)
        ]

        ax3.bar([i - width/2 for i in x], fcs_power, width, label='快充', color='orange', alpha=0.7)
        ax3.bar([i + width/2 for i in x], scs_power, width, label='慢充', color='green', alpha=0.7)
        ax3.set_xlabel('仿真方案')
        ax3.set_ylabel('平均充电功率')
        ax3.set_title('充电功率对比')
        ax3.set_xticks(x)
        ax3.set_xticklabels(scenarios)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 时间分布对比（如果有数据）
        if 'time_distribution' in norl_fcs and 'time_distribution' in rl_fcs:
            hours = sorted(set(list(norl_fcs['time_distribution'].keys()) +
                              list(rl_fcs['time_distribution'].keys())))[:24]  # 只显示前24小时

            norl_hourly = [norl_fcs['time_distribution'].get(h, 0) for h in hours]
            rl_hourly = [rl_fcs['time_distribution'].get(h, 0) for h in hours]

            ax4.plot(hours, norl_hourly, 'b-o', label='原生SUMO', alpha=0.7)
            ax4.plot(hours, rl_hourly, 'r-o', label='RL插件', alpha=0.7)
            ax4.set_xlabel('时间（小时）')
            ax4.set_ylabel('充电事件数')
            ax4.set_title('快充站24小时使用分布')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.output_dir / "charging_behavior_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"充电行为对比图已保存: {output_file}")
        plt.close()

    def generate_traffic_flow_report(self, norl_soc, rl_soc, norl_fcs, rl_fcs, norl_scs, rl_scs):
        """生成交通流分析报告"""
        print("\n生成交通流分析报告...")

        report_lines = []
        report_lines.append("# V2Sim 交通流数据深度对比分析报告\n")
        report_lines.append(f"生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report_lines.append("=" * 60 + "\n")

        # SOC分析
        if norl_soc and rl_soc and 'summary_stats' in norl_soc and 'summary_stats' in rl_soc:
            report_lines.append("## 电动车SOC分析\n")

            norl_stats = norl_soc['summary_stats']
            rl_stats = rl_soc['summary_stats']

            # 计算关键差异
            soc_diff = rl_stats['avg_soc_mean'] - norl_stats['avg_soc_mean']
            soc_diff_pct = (soc_diff / norl_stats['avg_soc_mean']) * 100 if norl_stats['avg_soc_mean'] > 0 else 0

            std_diff = rl_stats['avg_soc_std'] - norl_stats['avg_soc_std']
            range_diff = rl_stats['soc_range_mean'] - norl_stats['soc_range_mean']

            report_lines.append(f"### SOC水平对比\n")
            report_lines.append(f"- 原生SUMO平均SOC: {norl_stats['avg_soc_mean']:.4f}\n")
            report_lines.append(f"- RL插件平均SOC: {rl_stats['avg_soc_mean']:.4f}\n")
            report_lines.append(f"- **SOC差异**: {soc_diff:+.4f} ({soc_diff_pct:+.2f}%)\n")
            report_lines.append(f"\n")

            report_lines.append(f"### SOC变化特征\n")
            report_lines.append(f"- 原生SUMO SOC波动: {norl_stats['avg_soc_std']:.4f}\n")
            report_lines.append(f"- RL插件SOC波动: {rl_stats['avg_soc_std']:.4f}\n")
            report_lines.append(f"- **波动差异**: {std_diff:+.4f} ({'更稳定' if std_diff < 0 else '更波动'})\n")
            report_lines.append(f"\n")

            report_lines.append(f"### SOC分布范围\n")
            report_lines.append(f"- 原生SUMO最低SOC: {norl_stats['min_soc_mean']:.4f}\n")
            report_lines.append(f"- RL插件最低SOC: {rl_stats['min_soc_mean']:.4f}\n")
            report_lines.append(f"- 原生SUMO最高SOC: {norl_stats['max_soc_mean']:.4f}\n")
            report_lines.append(f"- RL插件最高SOC: {rl_stats['max_soc_mean']:.4f}\n")
            report_lines.append(f"- **范围差异**: {range_diff:+.4f}\n")
            report_lines.append(f"\n")

            report_lines.append(f"### 分析样本\n")
            report_lines.append(f"- 原生SUMO分析车辆数: {norl_stats['vehicles_analyzed']}\n")
            report_lines.append(f"- RL插件分析车辆数: {rl_stats['vehicles_analyzed']}\n")
            report_lines.append(f"- 原生SUMO时间点数: {norl_stats['sample_size']}\n")
            report_lines.append(f"- RL插件时间点数: {rl_stats['sample_size']}\n")
            report_lines.append(f"\n")

        # 充电行为分析
        report_lines.append("## 充电行为分析\n")

        if norl_fcs and rl_fcs:
            report_lines.append("### 快充站使用对比\n")

            fcs_energy_diff = rl_fcs.get('total_energy', 0) - norl_fcs.get('total_energy', 0)
            fcs_events_diff = rl_fcs.get('total_events', 0) - norl_fcs.get('total_events', 0)
            fcs_power_diff = rl_fcs.get('avg_charging_power', 0) - norl_fcs.get('avg_charging_power', 0)

            report_lines.append(f"- 原生SUMO总充电量: {norl_fcs.get('total_energy', 0):.2f}\n")
            report_lines.append(f"- RL插件总充电量: {rl_fcs.get('total_energy', 0):.2f}\n")
            report_lines.append(f"- **充电量差异**: {fcs_energy_diff:+.2f}\n")
            report_lines.append(f"- 原生SUMO充电次数: {norl_fcs.get('total_events', 0)}\n")
            report_lines.append(f"- RL插件充电次数: {rl_fcs.get('total_events', 0)}\n")
            report_lines.append(f"- **充电次数差异**: {fcs_events_diff:+d}\n")
            report_lines.append(f"- **平均功率差异**: {fcs_power_diff:+.2f}\n")
            report_lines.append(f"\n")

        if norl_scs and rl_scs:
            report_lines.append("### 慢充站使用对比\n")

            scs_energy_diff = rl_scs.get('total_energy', 0) - norl_scs.get('total_energy', 0)
            scs_events_diff = rl_scs.get('total_events', 0) - norl_scs.get('total_events', 0)
            scs_power_diff = rl_scs.get('avg_charging_power', 0) - norl_scs.get('avg_charging_power', 0)

            report_lines.append(f"- 原生SUMO总充电量: {norl_scs.get('total_energy', 0):.2f}\n")
            report_lines.append(f"- RL插件总充电量: {rl_scs.get('total_energy', 0):.2f}\n")
            report_lines.append(f"- **充电量差异**: {scs_energy_diff:+.2f}\n")
            report_lines.append(f"- 原生SUMO充电次数: {norl_scs.get('total_events', 0)}\n")
            report_lines.append(f"- RL插件充电次数: {rl_scs.get('total_events', 0)}\n")
            report_lines.append(f"- **充电次数差异**: {scs_events_diff:+d}\n")
            report_lines.append(f"- **平均功率差异**: {scs_power_diff:+.2f}\n")
            report_lines.append(f"\n")

        # 交通流特征总结
        report_lines.append("## 交通流特征总结\n")

        if norl_soc and rl_soc and 'summary_stats' in norl_soc and 'summary_stats' in rl_soc:
            if abs(soc_diff_pct) > 1:
                report_lines.append(f"* **SOC水平差异显著**: RL插件车辆平均SOC {soc_diff_pct:+.2f}%\n")

            if abs(std_diff) > 0.01:
                stability = "更稳定" if std_diff < 0 else "更波动"
                report_lines.append(f"* **驾驶行为模式**: RL插件车辆SOC变化{stability}\n")

            if abs(range_diff) > 0.01:
                diversity = "更集中" if range_diff < 0 else "更分散"
                report_lines.append(f"* **车辆状态分布**: RL插件车辆SOC分布{diversity}\n")

        # 充电模式差异
        if norl_fcs and rl_fcs:
            if abs(fcs_energy_diff) > 100:
                trend = "增加" if fcs_energy_diff > 0 else "减少"
                report_lines.append(f"* **快充需求变化**: RL插件快充总量{trend} {abs(fcs_energy_diff):.0f}\n")

            if abs(fcs_events_diff) > 10:
                trend = "增加" if fcs_events_diff > 0 else "减少"
                report_lines.append(f"* **充电频次变化**: RL插件快充次数{trend} {abs(fcs_events_diff)}\n")

        # 保存报告
        report_file = self.output_dir / "traffic_flow_analysis_report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.writelines(report_lines)

        print(f"交通流分析报告已保存: {report_file}")

        # 打印关键发现
        print("\n" + "=" * 60)
        print("关键发现")
        print("=" * 60)
        for line in report_lines:
            if "SOC" in line or "充电" in line or "车辆" in line:
                print(line.strip())
        print("=" * 60)

    def run_complete_analysis(self):
        """运行完整的交通流分析"""
        print("开始V2Sim交通流深度分析...")
        print("=" * 60)

        # 检查数据文件
        if not self.norl_path.exists() or not self.rl_path.exists():
            print("错误: 数据目录不存在!")
            return

        try:
            # 1. 分析数据结构
            print("\n=== 数据结构分析 ===")
            norl_structure = self.parse_ev_data_structure(self.norl_path / "ev.csv")
            rl_structure = self.parse_ev_data_structure(self.rl_path / "ev.csv")

            # 2. 提取SOC时间序列
            print("\n=== SOC时间序列分析 ===")
            norl_soc = self.extract_soc_time_series(self.norl_path / "ev.csv")
            rl_soc = self.extract_soc_time_series(self.rl_path / "ev.csv")

            # 3. 分析充电模式
            print("\n=== 充电模式分析 ===")
            norl_fcs = self.extract_charging_patterns(self.norl_path / "fcs.csv")
            rl_fcs = self.extract_charging_patterns(self.rl_path / "fcs.csv")

            norl_scs = self.extract_charging_patterns(self.norl_path / "scs.csv")
            rl_scs = self.extract_charging_patterns(self.rl_path / "scs.csv")

            # 4. 创建可视化
            if HAS_MATPLOTLIB:
                print("\n=== 创建可视化图表 ===")
                if norl_soc and rl_soc:
                    self.create_soc_comparison_plots(norl_soc, rl_soc)

                if any([norl_fcs, rl_fcs, norl_scs, rl_scs]):
                    self.create_charging_comparison_plots(norl_fcs, norl_scs, rl_fcs, rl_scs)

            # 5. 生成详细报告
            self.generate_traffic_flow_report(norl_soc, rl_soc, norl_fcs, rl_fcs, norl_scs, rl_scs)

            print(f"\n交通流分析完成！结果保存在: {self.output_dir}")

        except Exception as e:
            print(f"分析过程出错: {e}")
            import traceback
            traceback.print_exc()

def main():
    base_path = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng"

    analyzer = TrafficFlowAnalyzer(base_path)
    analyzer.run_complete_analysis()

if __name__ == "__main__":
    main()