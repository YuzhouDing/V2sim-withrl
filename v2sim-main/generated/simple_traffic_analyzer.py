#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2Sim 简易交通运行数据分析器
使用Python标准库分析traffic.csv文件，生成基础统计和简单图表

主要功能：
1. 解析traffic.csv文件
2. 统计车辆运行数据
3. 分析SOC分布和充电行为
4. 生成对比报告

作者: Claude Code Assistant
创建时间: 2025-09-16
"""

import csv
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
import re

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib未安装，将只生成文本报告")

class SimpleTrafficAnalyzer:
    """简易交通运行数据分析器"""

    def __init__(self, output_dir: str = None):
        """初始化分析器"""
        self.output_dir = Path(output_dir) if output_dir else Path("simple_traffic_analysis")
        self.output_dir.mkdir(exist_ok=True)

        self.data = {}
        self.stats = {}

    def load_traffic_csv(self, file_path: str, label: str):
        """加载traffic.csv文件"""
        records = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # 解析时间
                    try:
                        time_sec = int(row['时间'])
                        hour = time_sec // 3600
                    except:
                        continue

                    # 解析SOC
                    try:
                        soc_str = row['SoC'].replace('%', '')
                        soc_value = float(soc_str) / 100.0
                    except:
                        soc_value = 0.0

                    # 解析车辆ID
                    vehicle_match = re.search(r'v(\d+)', row['车辆'])
                    vehicle_id = int(vehicle_match.group(1)) if vehicle_match else 0

                    # 解析行程信息
                    origin, destination = None, None
                    if 'trip =' in row['信息']:
                        trip_match = re.search(r'trip = ([^-]+)->([^@]+)@', row['信息'])
                        if trip_match:
                            origin = trip_match.group(1).strip()
                            destination = trip_match.group(2).strip()

                    record = {
                        'time': time_sec,
                        'hour': hour,
                        'type': row['类型'],
                        'vehicle': row['车辆'],
                        'vehicle_id': vehicle_id,
                        'soc': soc_value,
                        'trip_id': int(row['行程']) if row['行程'].isdigit() else 0,
                        'info': row['信息'],
                        'origin': origin,
                        'destination': destination
                    }
                    records.append(record)

            self.data[label] = records
            print(f"加载{label}数据: {len(records)}条记录")
            return records

        except Exception as e:
            print(f"加载文件失败 {file_path}: {e}")
            return []

    def calculate_statistics(self, records: list, label: str):
        """计算基础统计信息"""
        if not records:
            return {}

        # 基础统计
        total_records = len(records)
        unique_vehicles = len(set(r['vehicle'] for r in records))
        time_range = (min(r['time'] for r in records), max(r['time'] for r in records))
        duration_hours = (time_range[1] - time_range[0]) / 3600

        # SOC统计
        soc_values = [r['soc'] for r in records if r['soc'] > 0]
        if soc_values:
            soc_stats = {
                'mean': sum(soc_values) / len(soc_values),
                'min': min(soc_values),
                'max': max(soc_values),
                'count': len(soc_values)
            }
            # 计算标准差
            mean_soc = soc_stats['mean']
            variance = sum((x - mean_soc) ** 2 for x in soc_values) / len(soc_values)
            soc_stats['std'] = variance ** 0.5
        else:
            soc_stats = {'mean': 0, 'min': 0, 'max': 0, 'std': 0, 'count': 0}

        # 事件类型统计
        event_types = Counter(r['type'] for r in records)

        # 每小时事件数
        hourly_events = defaultdict(int)
        for r in records:
            hourly_events[r['hour']] += 1

        # 充电相关统计
        charging_records = [r for r in records if '充' in r['type']]
        charging_vehicles = set(r['vehicle'] for r in charging_records)

        # 车辆活跃度
        vehicle_activity = Counter(r['vehicle'] for r in records)

        stats = {
            'total_records': total_records,
            'unique_vehicles': unique_vehicles,
            'time_range': time_range,
            'duration_hours': duration_hours,
            'soc_stats': soc_stats,
            'event_types': dict(event_types),
            'hourly_events': dict(hourly_events),
            'charging_events': len(charging_records),
            'charging_vehicles': len(charging_vehicles),
            'avg_vehicle_activity': sum(vehicle_activity.values()) / len(vehicle_activity) if vehicle_activity else 0,
            'peak_hour': max(hourly_events.items(), key=lambda x: x[1]) if hourly_events else (0, 0),
            'low_hour': min(hourly_events.items(), key=lambda x: x[1]) if hourly_events else (0, 0)
        }

        self.stats[label] = stats
        return stats

    def create_simple_plots(self):
        """创建简单图表"""
        if not HAS_MATPLOTLIB or len(self.data) < 2:
            print("跳过图表生成")
            return

        labels = list(self.data.keys())

        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('V2Sim 交通运行数据对比分析', fontsize=16, fontweight='bold')

        # 1. 每小时事件数对比
        ax1 = axes[0, 0]
        for label in labels:
            hourly_data = self.stats[label]['hourly_events']
            hours = sorted(hourly_data.keys())
            counts = [hourly_data[h] for h in hours]
            ax1.plot(hours, counts, marker='o', label=f'{label}模式', linewidth=2)

        ax1.set_title('每小时事件数对比')
        ax1.set_xlabel('小时')
        ax1.set_ylabel('事件数')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. SOC分布对比
        ax2 = axes[0, 1]
        soc_metrics = ['mean', 'min', 'max']
        soc_names = ['平均值', '最小值', '最大值']
        x_pos = range(len(soc_names))

        for i, label in enumerate(labels):
            values = [self.stats[label]['soc_stats'][metric] * 100 for metric in soc_metrics]
            ax2.bar([x + i*0.35 for x in x_pos], values, 0.35,
                   label=f'{label}模式', alpha=0.8)

        ax2.set_title('SOC统计对比')
        ax2.set_xlabel('统计指标')
        ax2.set_ylabel('SOC (%)')
        ax2.set_xticks([x + 0.175 for x in x_pos])
        ax2.set_xticklabels(soc_names)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 事件类型对比
        ax3 = axes[1, 0]
        all_event_types = set()
        for stats in self.stats.values():
            all_event_types.update(stats['event_types'].keys())

        all_event_types = sorted(all_event_types)
        x_pos = range(len(all_event_types))

        for i, label in enumerate(labels):
            values = [self.stats[label]['event_types'].get(event, 0) for event in all_event_types]
            ax3.bar([x + i*0.35 for x in x_pos], values, 0.35,
                   label=f'{label}模式', alpha=0.8)

        ax3.set_title('事件类型分布对比')
        ax3.set_xlabel('事件类型')
        ax3.set_ylabel('事件数')
        ax3.set_xticks([x + 0.175 for x in x_pos])
        ax3.set_xticklabels(all_event_types, rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 基础指标对比
        ax4 = axes[1, 1]
        metrics = ['total_records', 'unique_vehicles', 'charging_events']
        metric_names = ['总记录数', '车辆数', '充电事件']
        x_pos = range(len(metric_names))

        for i, label in enumerate(labels):
            values = [self.stats[label][metric] for metric in metrics]
            ax4.bar([x + i*0.35 for x in x_pos], values, 0.35,
                   label=f'{label}模式', alpha=0.8)

        ax4.set_title('基础指标对比')
        ax4.set_xlabel('指标')
        ax4.set_ylabel('数值')
        ax4.set_xticks([x + 0.175 for x in x_pos])
        ax4.set_xticklabels(metric_names)
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'traffic_comparison_charts.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"对比图表已保存: {self.output_dir / 'traffic_comparison_charts.png'}")

    def generate_text_report(self):
        """生成文本分析报告"""
        report_lines = [
            "# V2Sim 交通运行数据分析报告",
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 数据概览",
            ""
        ]

        # 基础统计
        for label, stats in self.stats.items():
            report_lines.extend([
                f"### {label}模式统计",
                f"- 总记录数: {stats['total_records']:,}",
                f"- 涉及车辆数: {stats['unique_vehicles']:,}",
                f"- 仿真时长: {stats['duration_hours']:.1f} 小时",
                f"- 时间范围: {stats['time_range'][0]} - {stats['time_range'][1]} 秒",
                "",
                "#### SOC统计",
                f"- 平均SOC: {stats['soc_stats']['mean']*100:.1f}%",
                f"- SOC范围: {stats['soc_stats']['min']*100:.1f}% - {stats['soc_stats']['max']*100:.1f}%",
                f"- SOC标准差: {stats['soc_stats']['std']*100:.1f}%",
                f"- 有效SOC记录数: {stats['soc_stats']['count']:,}",
                "",
                "#### 充电统计",
                f"- 充电事件数: {stats['charging_events']:,}",
                f"- 充电车辆数: {stats['charging_vehicles']:,}",
                f"- 充电比例: {stats['charging_vehicles']/stats['unique_vehicles']*100:.1f}%",
                "",
                "#### 时间活跃度",
                f"- 高峰时段: {stats['peak_hour'][0]}时 ({stats['peak_hour'][1]}事件)",
                f"- 低谷时段: {stats['low_hour'][0]}时 ({stats['low_hour'][1]}事件)",
                f"- 平均车辆活跃度: {stats['avg_vehicle_activity']:.1f} 事件/车",
                ""
            ])

            # 事件类型分布
            if stats['event_types']:
                report_lines.append("#### 事件类型分布")
                for event_type, count in sorted(stats['event_types'].items(),
                                              key=lambda x: x[1], reverse=True):
                    percentage = count / stats['total_records'] * 100
                    report_lines.append(f"- {event_type}: {count:,} ({percentage:.1f}%)")
                report_lines.append("")

        # 对比分析
        if len(self.stats) >= 2:
            labels = list(self.stats.keys())
            stats1, stats2 = self.stats[labels[0]], self.stats[labels[1]]

            report_lines.extend([
                "## 对比分析结果",
                "",
                "### 数据量差异",
                f"- 记录数变化: {stats2['total_records'] - stats1['total_records']:+,} ({(stats2['total_records']/stats1['total_records']-1)*100:+.1f}%)",
                f"- 车辆数变化: {stats2['unique_vehicles'] - stats1['unique_vehicles']:+,} ({(stats2['unique_vehicles']/stats1['unique_vehicles']-1)*100:+.1f}%)",
                f"- 充电事件变化: {stats2['charging_events'] - stats1['charging_events']:+,} ({(stats2['charging_events']/stats1['charging_events']-1)*100:+.1f}% if stats1['charging_events'] > 0 else 'N/A')",
                "",
                "### SOC差异分析",
                f"- 平均SOC变化: {(stats2['soc_stats']['mean'] - stats1['soc_stats']['mean'])*100:+.2f}%",
                f"- SOC波动变化: {(stats2['soc_stats']['std'] - stats1['soc_stats']['std'])*100:+.2f}%",
                f"- SOC范围变化: [{(stats2['soc_stats']['min'] - stats1['soc_stats']['min'])*100:+.1f}%, {(stats2['soc_stats']['max'] - stats1['soc_stats']['max'])*100:+.1f}%]",
                "",
                "### 时间模式差异",
                f"- 高峰时段变化: {stats1['peak_hour'][0]}时→{stats2['peak_hour'][0]}时",
                f"- 高峰强度变化: {stats2['peak_hour'][1] - stats1['peak_hour'][1]:+,} 事件",
                f"- 车辆活跃度变化: {stats2['avg_vehicle_activity'] - stats1['avg_vehicle_activity']:+.1f} 事件/车",
                ""
            ])

        # 主要发现
        report_lines.extend([
            "## 主要发现",
            "",
            "基于以上分析，得出以下主要发现：",
            ""
        ])

        if len(self.stats) >= 2:
            labels = list(self.stats.keys())
            stats1, stats2 = self.stats[labels[0]], self.stats[labels[1]]

            # 自动生成发现
            findings = []

            if stats2['total_records'] > stats1['total_records']:
                findings.append("* RL插件增加了系统的事件记录频率，表明对车辆行为产生了显著影响")

            soc_diff = stats2['soc_stats']['mean'] - stats1['soc_stats']['mean']
            if abs(soc_diff) > 0.001:
                if soc_diff > 0:
                    findings.append("* RL插件提高了车辆的平均SOC水平，可能改善了能耗管理")
                else:
                    findings.append("* RL插件降低了车辆的平均SOC水平，可能采用了更激进的驾驶策略")

            charging_diff = stats2['charging_events'] - stats1['charging_events']
            if charging_diff != 0:
                if charging_diff > 0:
                    findings.append("* RL插件增加了充电事件数量，可能优化了充电策略")
                else:
                    findings.append("* RL插件减少了充电事件数量，可能提高了能效")

            if findings:
                report_lines.extend(findings)
            else:
                report_lines.append("* 两种模式在主要指标上差异较小，需要更深入的分析")

        report_lines.extend([
            "",
            "## 建议后续分析",
            "",
            "1. 深入分析车辆轨迹和路径选择差异",
            "2. 研究充电策略对整体能耗的影响",
            "3. 评估交通效率和安全性的改善程度",
            "4. 分析不同时段的行为模式变化",
            "5. 量化RL算法的具体优化效果",
        ])

        # 保存报告
        report_content = "\n".join(report_lines)
        with open(self.output_dir / "traffic_analysis_report.md", 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"分析报告已保存: {self.output_dir / 'traffic_analysis_report.md'}")

    def save_detailed_data(self):
        """保存详细分析数据"""
        output_data = {
            'statistics': self.stats,
            'analysis_time': datetime.now().isoformat(),
            'data_summary': {}
        }

        # 添加数据摘要
        for label, records in self.data.items():
            output_data['data_summary'][label] = {
                'record_count': len(records),
                'sample_records': records[:5] if records else []  # 保存前5条记录作为样本
            }

        with open(self.output_dir / "detailed_analysis_data.json", 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"详细数据已保存: {self.output_dir / 'detailed_analysis_data.json'}")

    def run_analysis(self, norl_file: str, rl_file: str):
        """运行完整分析"""
        print("开始V2Sim交通运行数据简易分析...")
        print("=" * 50)

        try:
            # 1. 加载数据
            print("=== 加载数据 ===")
            self.load_traffic_csv(norl_file, "原生SUMO")
            self.load_traffic_csv(rl_file, "RL插件")

            if not self.data:
                print("数据加载失败")
                return

            # 2. 计算统计信息
            print("=== 计算统计信息 ===")
            for label, records in self.data.items():
                self.calculate_statistics(records, label)

            # 3. 生成图表
            print("=== 生成图表 ===")
            self.create_simple_plots()

            # 4. 生成报告
            print("=== 生成报告 ===")
            self.generate_text_report()
            self.save_detailed_data()

            print("\n" + "=" * 50)
            print("分析完成！")
            print(f"结果保存在: {self.output_dir}")
            print("=" * 50)

        except Exception as e:
            print(f"分析过程出错: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    # 文件路径
    norl_file = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_norl_9_16_21\traffic.csv"
    rl_file = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_rl_9_16_22\traffic.csv"

    # 运行分析
    analyzer = SimpleTrafficAnalyzer("traffic_operation_analysis")
    analyzer.run_analysis(norl_file, rl_file)