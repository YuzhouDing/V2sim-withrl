#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2Sim 全面交通CSV数据分析器
读取和分析traffic.csv文件，生成完整的交通运行统计分析

主要功能：
1. SOC统计对比分析
2. 充电策略和频次分析
3. 交通流数据分析
4. 行驶时间统计
5. 生成专业统计图表

作者: Claude Code Assistant
创建时间: 2025-09-17
"""

import csv
import json
import statistics
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, Counter
import re
from typing import Dict, List, Tuple, Any

try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.gridspec import GridSpec
    import numpy as np
    HAS_MATPLOTLIB = True
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib未安装，将只生成文本报告")

class ComprehensiveTrafficAnalyzer:
    """全面交通CSV数据分析器"""

    def __init__(self, output_dir: str = None):
        """初始化分析器"""
        self.output_dir = Path(output_dir) if output_dir else Path("comprehensive_traffic_analysis")
        self.output_dir.mkdir(exist_ok=True)

        self.data = {}  # 存储原始数据
        self.stats = {}  # 存储统计信息
        self.trips = {}  # 存储行程信息
        self.charging_events = {}  # 存储充电事件

    def load_csv_file(self, file_path: str, label: str) -> List[Dict]:
        """
        加载CSV文件并解析数据

        Args:
            file_path: CSV文件路径
            label: 数据标签

        Returns:
            解析后的记录列表
        """
        records = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)

                for row_num, row in enumerate(reader, 1):
                    # 解析基础字段
                    record = self.parse_csv_row(row, row_num)
                    if record:
                        records.append(record)

            self.data[label] = records
            print(f"成功加载 {label}: {len(records)} 条记录")

            # 后处理：提取行程和充电信息
            self.extract_trips(records, label)
            self.extract_charging_events(records, label)

            return records

        except Exception as e:
            print(f"加载文件失败 {file_path}: {e}")
            return []

    def parse_csv_row(self, row: Dict, row_num: int) -> Dict:
        """
        解析CSV行数据

        Args:
            row: CSV行字典
            row_num: 行号

        Returns:
            解析后的记录
        """
        try:
            # 解析时间
            time_sec = int(row.get('时间', 0))
            hour = time_sec // 3600
            minute = (time_sec % 3600) // 60

            # 解析SOC
            soc_str = row.get('SoC', '0%')
            soc_value = float(soc_str.replace('%', '')) / 100.0

            # 解析车辆ID
            vehicle_str = row.get('车辆', '')
            vehicle_match = re.search(r'v(\d+)', vehicle_str)
            vehicle_id = int(vehicle_match.group(1)) if vehicle_match else 0

            # 解析事件类型
            event_type = row.get('类型', '')

            # 解析行程ID
            trip_id = int(row.get('行程', 0)) if row.get('行程', '').isdigit() else 0

            # 解析信息字段
            info_str = row.get('信息', '')
            parsed_info = self.parse_info_field(info_str)

            record = {
                'row_num': row_num,
                'time': time_sec,
                'hour': hour,
                'minute': minute,
                'type': event_type,
                'vehicle': vehicle_str,
                'vehicle_id': vehicle_id,
                'soc': soc_value,
                'trip_id': trip_id,
                'info': info_str,
                **parsed_info  # 合并解析的信息字段
            }

            return record

        except Exception as e:
            if row_num <= 5:  # 只打印前5行的错误
                print(f"解析第{row_num}行失败: {e}")
            return None

    def parse_info_field(self, info_str: str) -> Dict:
        """
        解析信息字段，提取详细信息

        Args:
            info_str: 信息字符串

        Returns:
            解析后的信息字典
        """
        parsed = {
            'origin': None,
            'destination': None,
            'trip_time': None,
            'delay': 0,
            'charging_station': None,
            'charging_params': None
        }

        # 解析trip信息: trip = origin->destination@time
        trip_match = re.search(r'trip\s*=\s*([^-]+)->([^@]+)@(\d+)', info_str)
        if trip_match:
            parsed['origin'] = trip_match.group(1).strip()
            parsed['destination'] = trip_match.group(2).strip()
            parsed['trip_time'] = int(trip_match.group(3))

        # 解析delay信息
        delay_match = re.search(r'delay\s*=\s*(\d+)', info_str)
        if delay_match:
            parsed['delay'] = int(delay_match.group(1))

        # 解析充电站信息
        cs_match = re.search(r'cs\s*=\s*([^,]+)', info_str)
        if cs_match:
            cs_value = cs_match.group(1).strip()
            if cs_value != 'None':
                parsed['charging_station'] = cs_value

        # 解析充电参数
        cs_param_match = re.search(r'cs_param\s*=\s*([\d\.\s]+)', info_str)
        if cs_param_match:
            params_str = cs_param_match.group(1).strip()
            if params_str:
                parsed['charging_params'] = params_str

        return parsed

    def extract_trips(self, records: List[Dict], label: str):
        """
        从记录中提取行程信息

        Args:
            records: 记录列表
            label: 数据标签
        """
        trips = defaultdict(list)  # {vehicle_id: [trips]}
        current_trips = {}  # {vehicle_id: current_trip}

        for record in records:
            vehicle_id = record['vehicle_id']
            event_type = record['type']

            if '出发' in event_type:
                # 开始新行程
                trip = {
                    'vehicle_id': vehicle_id,
                    'start_time': record['time'],
                    'start_soc': record['soc'],
                    'origin': record['origin'],
                    'destination': record['destination'],
                    'delay': record['delay'],
                    'trip_id': record['trip_id']
                }
                current_trips[vehicle_id] = trip

            elif '到达' in event_type and vehicle_id in current_trips:
                # 结束行程
                trip = current_trips[vehicle_id]
                trip['end_time'] = record['time']
                trip['end_soc'] = record['soc']
                trip['duration'] = trip['end_time'] - trip['start_time']
                trip['soc_consumed'] = trip['start_soc'] - trip['end_soc']

                trips[vehicle_id].append(trip)
                del current_trips[vehicle_id]

        self.trips[label] = dict(trips)

        # 统计行程信息
        all_trips = []
        for vehicle_trips in trips.values():
            all_trips.extend(vehicle_trips)

        if all_trips:
            durations = [t['duration'] for t in all_trips if t['duration'] > 0]
            soc_consumed = [t['soc_consumed'] for t in all_trips if t['soc_consumed'] >= 0]

            print(f"{label} - 提取行程数: {len(all_trips)}")
            if durations:
                print(f"  平均行程时间: {statistics.mean(durations):.1f}秒")
            if soc_consumed:
                print(f"  平均SOC消耗: {statistics.mean(soc_consumed)*100:.2f}%")

    def extract_charging_events(self, records: List[Dict], label: str):
        """
        提取充电事件信息

        Args:
            records: 记录列表
            label: 数据标签
        """
        charging_events = {
            'fast_charging': [],  # 快充事件
            'slow_charging': [],  # 慢充事件
            'all_events': []      # 所有充电事件
        }

        current_charging = {}  # {vehicle_id: charging_info}

        for record in records:
            vehicle_id = record['vehicle_id']
            event_type = record['type']

            # 快充事件
            if '快充开始' in event_type:
                current_charging[f"fast_{vehicle_id}"] = {
                    'type': 'fast',
                    'vehicle_id': vehicle_id,
                    'start_time': record['time'],
                    'start_soc': record['soc'],
                    'station': record['charging_station']
                }
            elif '快充完成' in event_type:
                key = f"fast_{vehicle_id}"
                if key in current_charging:
                    event = current_charging[key]
                    event['end_time'] = record['time']
                    event['end_soc'] = record['soc']
                    event['duration'] = event['end_time'] - event['start_time']
                    event['soc_gained'] = event['end_soc'] - event['start_soc']

                    charging_events['fast_charging'].append(event)
                    charging_events['all_events'].append(event)
                    del current_charging[key]

            # 慢充事件
            elif '加入慢充站' in event_type:
                current_charging[f"slow_{vehicle_id}"] = {
                    'type': 'slow',
                    'vehicle_id': vehicle_id,
                    'start_time': record['time'],
                    'start_soc': record['soc'],
                    'station': record.get('charging_station')
                }
            elif '离开慢充站' in event_type:
                key = f"slow_{vehicle_id}"
                if key in current_charging:
                    event = current_charging[key]
                    event['end_time'] = record['time']
                    event['end_soc'] = record['soc']
                    event['duration'] = event['end_time'] - event['start_time']
                    event['soc_gained'] = event['end_soc'] - event['start_soc']

                    charging_events['slow_charging'].append(event)
                    charging_events['all_events'].append(event)
                    del current_charging[key]

        self.charging_events[label] = charging_events

        # 统计充电信息
        print(f"{label} - 充电事件统计:")
        print(f"  快充事件: {len(charging_events['fast_charging'])}次")
        print(f"  慢充事件: {len(charging_events['slow_charging'])}次")

        if charging_events['all_events']:
            durations = [e['duration'] for e in charging_events['all_events'] if e['duration'] > 0]
            soc_gains = [e['soc_gained'] for e in charging_events['all_events'] if e['soc_gained'] > 0]

            if durations:
                print(f"  平均充电时长: {statistics.mean(durations)/60:.1f}分钟")
            if soc_gains:
                print(f"  平均充电量: {statistics.mean(soc_gains)*100:.2f}%")

    def calculate_comprehensive_statistics(self, records: List[Dict], label: str) -> Dict:
        """
        计算全面的统计信息

        Args:
            records: 记录列表
            label: 数据标签

        Returns:
            统计信息字典
        """
        stats = {}

        # 基础统计
        stats['basic'] = {
            'total_records': len(records),
            'unique_vehicles': len(set(r['vehicle_id'] for r in records)),
            'time_range': (
                min(r['time'] for r in records),
                max(r['time'] for r in records)
            ),
            'duration_hours': (max(r['time'] for r in records) - min(r['time'] for r in records)) / 3600
        }

        # SOC统计
        soc_values = [r['soc'] for r in records if r['soc'] > 0]
        if soc_values:
            stats['soc'] = {
                'mean': statistics.mean(soc_values),
                'median': statistics.median(soc_values),
                'stdev': statistics.stdev(soc_values) if len(soc_values) > 1 else 0,
                'min': min(soc_values),
                'max': max(soc_values),
                'q1': statistics.quantiles(soc_values, n=4)[0] if len(soc_values) > 3 else min(soc_values),
                'q3': statistics.quantiles(soc_values, n=4)[2] if len(soc_values) > 3 else max(soc_values),
                'count': len(soc_values)
            }
        else:
            stats['soc'] = {}

        # 事件类型统计
        event_types = Counter(r['type'] for r in records)
        stats['event_types'] = dict(event_types)

        # 时间分布统计
        hourly_events = defaultdict(int)
        for r in records:
            hourly_events[r['hour']] += 1
        stats['hourly_distribution'] = dict(hourly_events)

        # 高峰时段分析
        if hourly_events:
            peak_hour = max(hourly_events.items(), key=lambda x: x[1])
            low_hour = min(hourly_events.items(), key=lambda x: x[1])
            stats['peak_analysis'] = {
                'peak_hour': peak_hour[0],
                'peak_count': peak_hour[1],
                'low_hour': low_hour[0],
                'low_count': low_hour[1]
            }

        # 车辆活跃度统计
        vehicle_activity = Counter(r['vehicle_id'] for r in records)
        activity_values = list(vehicle_activity.values())
        if activity_values:
            stats['vehicle_activity'] = {
                'mean_events_per_vehicle': statistics.mean(activity_values),
                'max_events': max(activity_values),
                'min_events': min(activity_values),
                'most_active_vehicles': vehicle_activity.most_common(5)
            }

        # 行程统计
        if label in self.trips:
            all_trips = []
            for trips in self.trips[label].values():
                all_trips.extend(trips)

            if all_trips:
                durations = [t['duration'] for t in all_trips if t.get('duration', 0) > 0]
                soc_consumed = [t['soc_consumed'] for t in all_trips if t.get('soc_consumed', 0) >= 0]

                stats['trips'] = {
                    'total_trips': len(all_trips),
                    'avg_duration': statistics.mean(durations) if durations else 0,
                    'max_duration': max(durations) if durations else 0,
                    'min_duration': min(durations) if durations else 0,
                    'avg_soc_consumed': statistics.mean(soc_consumed) if soc_consumed else 0,
                    'total_distance_time': sum(durations) if durations else 0
                }

        # 充电统计
        if label in self.charging_events:
            ce = self.charging_events[label]
            all_events = ce['all_events']

            if all_events:
                durations = [e['duration'] for e in all_events if e.get('duration', 0) > 0]
                soc_gains = [e['soc_gained'] for e in all_events if e.get('soc_gained', 0) > 0]

                # 充电频次统计
                charging_vehicles = set(e['vehicle_id'] for e in all_events)
                hourly_charging = defaultdict(int)
                for e in all_events:
                    hour = e['start_time'] // 3600
                    hourly_charging[hour] += 1

                stats['charging'] = {
                    'total_events': len(all_events),
                    'fast_charging': len(ce['fast_charging']),
                    'slow_charging': len(ce['slow_charging']),
                    'vehicles_charged': len(charging_vehicles),
                    'avg_duration': statistics.mean(durations) if durations else 0,
                    'avg_soc_gained': statistics.mean(soc_gains) if soc_gains else 0,
                    'peak_charging_hour': max(hourly_charging.items(), key=lambda x: x[1])[0] if hourly_charging else 0,
                    'charging_frequency': len(all_events) / stats['basic']['unique_vehicles'] if stats['basic']['unique_vehicles'] > 0 else 0
                }

        self.stats[label] = stats
        return stats

    def create_soc_comparison_charts(self):
        """创建SOC统计对比柱状图"""
        if not HAS_MATPLOTLIB or len(self.stats) < 1:
            print("跳过SOC图表生成")
            return

        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 3, figure=fig)

        labels = list(self.stats.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

        # 1. SOC分布直方图
        ax1 = fig.add_subplot(gs[0, :2])
        for i, label in enumerate(labels):
            records = self.data[label]
            soc_values = [r['soc'] * 100 for r in records if r['soc'] > 0]
            ax1.hist(soc_values, bins=50, alpha=0.6, label=f'{label}',
                    color=colors[i % len(colors)], density=True)

        ax1.set_title('SOC分布直方图', fontsize=14, fontweight='bold')
        ax1.set_xlabel('SOC (%)')
        ax1.set_ylabel('概率密度')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. SOC统计对比柱状图
        ax2 = fig.add_subplot(gs[0, 2])
        if labels and 'soc' in self.stats[labels[0]]:
            metrics = ['mean', 'median', 'stdev']
            metric_names = ['平均值', '中位数', '标准差']
            x = np.arange(len(metric_names))
            width = 0.35

            for i, label in enumerate(labels):
                if 'soc' in self.stats[label]:
                    values = [self.stats[label]['soc'][m] * 100 for m in metrics]
                    ax2.bar(x + i*width, values, width, label=f'{label}',
                           color=colors[i % len(colors)], alpha=0.8)

            ax2.set_title('SOC统计指标对比', fontsize=12, fontweight='bold')
            ax2.set_ylabel('SOC (%)')
            ax2.set_xticks(x + width/2)
            ax2.set_xticklabels(metric_names)
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # 3. SOC箱线图
        ax3 = fig.add_subplot(gs[1, 0])
        soc_data = []
        box_labels = []
        for label in labels:
            records = self.data[label]
            soc_values = [r['soc'] * 100 for r in records if r['soc'] > 0]
            if soc_values:
                soc_data.append(soc_values)
                box_labels.append(label)

        if soc_data:
            bp = ax3.boxplot(soc_data, labels=box_labels, patch_artist=True)
            for i, box in enumerate(bp['boxes']):
                box.set_facecolor(colors[i % len(colors)])
                box.set_alpha(0.7)

        ax3.set_title('SOC分布箱线图', fontsize=12, fontweight='bold')
        ax3.set_ylabel('SOC (%)')
        ax3.grid(True, alpha=0.3)

        # 4. SOC时间变化趋势
        ax4 = fig.add_subplot(gs[1, 1:])
        for i, label in enumerate(labels):
            records = self.data[label]
            # 按小时聚合平均SOC
            hourly_soc = defaultdict(list)
            for r in records:
                if r['soc'] > 0:
                    hourly_soc[r['hour']].append(r['soc'])

            hours = sorted(hourly_soc.keys())
            avg_soc = [statistics.mean(hourly_soc[h]) * 100 for h in hours]

            ax4.plot(hours, avg_soc, marker='o', label=f'{label}',
                    color=colors[i % len(colors)], linewidth=2, markersize=4)

        ax4.set_title('SOC时间变化趋势', fontsize=12, fontweight='bold')
        ax4.set_xlabel('时间 (小时)')
        ax4.set_ylabel('平均SOC (%)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. 充电时SOC分布
        ax5 = fig.add_subplot(gs[2, 0])
        for i, label in enumerate(labels):
            records = self.data[label]
            charging_soc = [r['soc'] * 100 for r in records if '充' in r['type'] and r['soc'] > 0]
            if charging_soc:
                ax5.hist(charging_soc, bins=30, alpha=0.6, label=f'{label}充电SOC',
                        color=colors[i % len(colors)], density=True)

        ax5.set_title('充电时SOC分布', fontsize=12, fontweight='bold')
        ax5.set_xlabel('SOC (%)')
        ax5.set_ylabel('概率密度')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. 车辆SOC差异分析
        ax6 = fig.add_subplot(gs[2, 1:])
        for i, label in enumerate(labels[:2]):  # 只显示前两个数据集
            records = self.data[label]
            # 计算每辆车的平均SOC
            vehicle_soc = defaultdict(list)
            for r in records:
                if r['soc'] > 0:
                    vehicle_soc[r['vehicle_id']].append(r['soc'])

            # 选择活跃车辆（记录数>10）
            active_vehicles = [(v, statistics.mean(socs)*100)
                              for v, socs in vehicle_soc.items()
                              if len(socs) > 10]
            active_vehicles.sort(key=lambda x: x[1])

            if len(active_vehicles) > 20:
                # 只显示前20辆车
                vehicles = active_vehicles[:20]
                vehicle_ids = [v[0] for v in vehicles]
                avg_socs = [v[1] for v in vehicles]

                ax6.barh([f'v{vid}' for vid in vehicle_ids], avg_socs,
                        alpha=0.6, label=f'{label}', color=colors[i % len(colors)])

        ax6.set_title('车辆平均SOC对比 (前20辆活跃车辆)', fontsize=12, fontweight='bold')
        ax6.set_xlabel('平均SOC (%)')
        ax6.set_ylabel('车辆ID')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        plt.suptitle('V2Sim SOC全面统计分析', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'soc_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"SOC分析图表已保存: {self.output_dir / 'soc_comprehensive_analysis.png'}")

    def create_charging_analysis_charts(self):
        """创建充电策略和频次分析图表"""
        if not HAS_MATPLOTLIB or len(self.charging_events) < 1:
            print("跳过充电分析图表生成")
            return

        fig = plt.figure(figsize=(18, 10))
        gs = GridSpec(2, 3, figure=fig)

        labels = list(self.charging_events.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

        # 1. 充电类型对比
        ax1 = fig.add_subplot(gs[0, 0])
        charging_types = []
        for label in labels:
            ce = self.charging_events[label]
            charging_types.append({
                'label': label,
                'fast': len(ce['fast_charging']),
                'slow': len(ce['slow_charging'])
            })

        if charging_types:
            x = np.arange(len(labels))
            width = 0.35

            fast_counts = [ct['fast'] for ct in charging_types]
            slow_counts = [ct['slow'] for ct in charging_types]

            ax1.bar(x - width/2, fast_counts, width, label='快充', color='#e74c3c', alpha=0.8)
            ax1.bar(x + width/2, slow_counts, width, label='慢充', color='#3498db', alpha=0.8)

            ax1.set_title('充电类型对比', fontsize=12, fontweight='bold')
            ax1.set_xlabel('数据集')
            ax1.set_ylabel('充电次数')
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels)
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # 2. 充电频次时间分布
        ax2 = fig.add_subplot(gs[0, 1])
        for i, label in enumerate(labels):
            ce = self.charging_events[label]
            all_events = ce['all_events']

            if all_events:
                hourly_charging = defaultdict(int)
                for event in all_events:
                    hour = event['start_time'] // 3600
                    hourly_charging[hour] += 1

                hours = sorted(hourly_charging.keys())
                counts = [hourly_charging[h] for h in hours]

                ax2.plot(hours, counts, marker='o', label=f'{label}',
                        color=colors[i % len(colors)], linewidth=2)

        ax2.set_title('充电频次时间分布', fontsize=12, fontweight='bold')
        ax2.set_xlabel('时间 (小时)')
        ax2.set_ylabel('充电次数')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 充电时长分布
        ax3 = fig.add_subplot(gs[0, 2])
        for i, label in enumerate(labels):
            ce = self.charging_events[label]
            all_events = ce['all_events']

            if all_events:
                durations = [e['duration']/60 for e in all_events if e.get('duration', 0) > 0]
                if durations:
                    ax3.hist(durations, bins=30, alpha=0.6, label=f'{label}',
                            color=colors[i % len(colors)], density=True)

        ax3.set_title('充电时长分布', fontsize=12, fontweight='bold')
        ax3.set_xlabel('充电时长 (分钟)')
        ax3.set_ylabel('概率密度')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 充电量分析
        ax4 = fig.add_subplot(gs[1, 0])
        for i, label in enumerate(labels):
            ce = self.charging_events[label]
            all_events = ce['all_events']

            if all_events:
                soc_gains = [e['soc_gained']*100 for e in all_events if e.get('soc_gained', 0) > 0]
                if soc_gains:
                    ax4.hist(soc_gains, bins=30, alpha=0.6, label=f'{label}',
                            color=colors[i % len(colors)], density=True)

        ax4.set_title('充电量分布', fontsize=12, fontweight='bold')
        ax4.set_xlabel('充电量 (SOC %)')
        ax4.set_ylabel('概率密度')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. 充电策略分析
        ax5 = fig.add_subplot(gs[1, 1])
        strategy_data = []
        for label in labels:
            if label in self.stats and 'charging' in self.stats[label]:
                charging_stats = self.stats[label]['charging']
                strategy_data.append({
                    'label': label,
                    'frequency': charging_stats.get('charging_frequency', 0),
                    'avg_duration': charging_stats.get('avg_duration', 0) / 60,  # 转换为分钟
                    'avg_gained': charging_stats.get('avg_soc_gained', 0) * 100
                })

        if strategy_data:
            metrics = ['frequency', 'avg_duration', 'avg_gained']
            metric_names = ['充电频率\n(次/车)', '平均时长\n(分钟)', '平均充电量\n(%)']

            x = np.arange(len(metric_names))
            width = 0.35

            for i, sd in enumerate(strategy_data):
                values = [sd[m] for m in metrics]
                ax5.bar(x + i*width, values, width, label=sd['label'],
                       color=colors[i % len(colors)], alpha=0.8)

            ax5.set_title('充电策略指标对比', fontsize=12, fontweight='bold')
            ax5.set_ylabel('数值')
            ax5.set_xticks(x + width/2)
            ax5.set_xticklabels(metric_names)
            ax5.legend()
            ax5.grid(True, alpha=0.3)

        # 6. 充电车辆比例
        ax6 = fig.add_subplot(gs[1, 2])
        charging_ratios = []
        for label in labels:
            if label in self.stats:
                basic_stats = self.stats[label]['basic']
                if 'charging' in self.stats[label]:
                    charging_stats = self.stats[label]['charging']
                    ratio = charging_stats.get('vehicles_charged', 0) / basic_stats['unique_vehicles'] * 100
                    charging_ratios.append({'label': label, 'ratio': ratio})

        if charging_ratios:
            labels_plot = [cr['label'] for cr in charging_ratios]
            ratios = [cr['ratio'] for cr in charging_ratios]

            bars = ax6.bar(labels_plot, ratios, color=colors[:len(labels_plot)], alpha=0.8)

            # 添加数值标签
            for bar, ratio in zip(bars, ratios):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height,
                        f'{ratio:.1f}%', ha='center', va='bottom')

            ax6.set_title('充电车辆比例', fontsize=12, fontweight='bold')
            ax6.set_ylabel('充电车辆比例 (%)')
            ax6.set_ylim(0, 100)
            ax6.grid(True, alpha=0.3)

        plt.suptitle('V2Sim 充电策略与频次分析', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'charging_strategy_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"充电分析图表已保存: {self.output_dir / 'charging_strategy_analysis.png'}")

    def create_traffic_flow_charts(self):
        """创建交通流数据分析图表"""
        if not HAS_MATPLOTLIB or len(self.data) < 1:
            print("跳过交通流图表生成")
            return

        fig = plt.figure(figsize=(18, 10))
        gs = GridSpec(2, 3, figure=fig)

        labels = list(self.data.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

        # 1. 事件类型分布
        ax1 = fig.add_subplot(gs[0, 0])
        for i, label in enumerate(labels):
            if label in self.stats and 'event_types' in self.stats[label]:
                event_types = self.stats[label]['event_types']
                # 只显示主要事件类型
                main_types = dict(sorted(event_types.items(), key=lambda x: x[1], reverse=True)[:5])

                ax1.bar([f'{label[:4]}-{k[:4]}' for k in main_types.keys()],
                       main_types.values(), alpha=0.8, color=colors[i % len(colors)])

        ax1.set_title('主要事件类型分布', fontsize=12, fontweight='bold')
        ax1.set_xlabel('事件类型')
        ax1.set_ylabel('事件数')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)

        # 2. 时间流量分布
        ax2 = fig.add_subplot(gs[0, 1:])
        for i, label in enumerate(labels):
            if label in self.stats and 'hourly_distribution' in self.stats[label]:
                hourly = self.stats[label]['hourly_distribution']
                hours = sorted(hourly.keys())
                counts = [hourly[h] for h in hours]

                ax2.plot(hours, counts, marker='o', label=f'{label}',
                        color=colors[i % len(colors)], linewidth=2, markersize=4)

        ax2.set_title('交通流时间分布', fontsize=12, fontweight='bold')
        ax2.set_xlabel('时间 (小时)')
        ax2.set_ylabel('事件数')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 车辆活跃度分布
        ax3 = fig.add_subplot(gs[1, 0])
        for i, label in enumerate(labels):
            records = self.data[label]
            vehicle_counts = Counter(r['vehicle_id'] for r in records)
            activity_values = list(vehicle_counts.values())

            if activity_values:
                ax3.hist(activity_values, bins=30, alpha=0.6, label=f'{label}',
                        color=colors[i % len(colors)], density=True)

        ax3.set_title('车辆活跃度分布', fontsize=12, fontweight='bold')
        ax3.set_xlabel('每车事件数')
        ax3.set_ylabel('概率密度')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. OD流量分析
        ax4 = fig.add_subplot(gs[1, 1])
        for i, label in enumerate(labels[:2]):  # 只分析前两个数据集
            records = self.data[label]
            od_pairs = defaultdict(int)

            for r in records:
                if r['origin'] and r['destination']:
                    # 简化OD对显示
                    origin = r['origin'].split('#')[0] if '#' in r['origin'] else r['origin'][:10]
                    dest = r['destination'].split('#')[0] if '#' in r['destination'] else r['destination'][:10]
                    od_pairs[f'{origin}->{dest}'] += 1

            # 显示前10个热门OD对
            top_od = sorted(od_pairs.items(), key=lambda x: x[1], reverse=True)[:10]
            if top_od:
                od_names = [od[0][:15] for od in top_od]  # 限制长度
                od_counts = [od[1] for od in top_od]

                ax4.barh([f'{label[:4]}-{name}' for name in od_names], od_counts,
                        alpha=0.8, color=colors[i % len(colors)])

        ax4.set_title('热门OD对 (前10)', fontsize=12, fontweight='bold')
        ax4.set_xlabel('行程数')
        ax4.set_ylabel('OD对')
        ax4.grid(True, alpha=0.3)

        # 5. 交通流峰值分析
        ax5 = fig.add_subplot(gs[1, 2])
        peak_data = []
        for label in labels:
            if label in self.stats and 'peak_analysis' in self.stats[label]:
                peak = self.stats[label]['peak_analysis']
                peak_data.append({
                    'label': label,
                    'peak_hour': peak['peak_hour'],
                    'peak_count': peak['peak_count'],
                    'low_count': peak['low_count']
                })

        if peak_data:
            x = np.arange(len(peak_data))
            width = 0.35

            peak_counts = [pd['peak_count'] for pd in peak_data]
            low_counts = [pd['low_count'] for pd in peak_data]

            ax5.bar(x - width/2, peak_counts, width, label='高峰', color='#e74c3c', alpha=0.8)
            ax5.bar(x + width/2, low_counts, width, label='低谷', color='#3498db', alpha=0.8)

            # 添加高峰时段标签
            for i, pd in enumerate(peak_data):
                ax5.text(i, peak_counts[i], f'{pd["peak_hour"]}h',
                        ha='center', va='bottom', fontsize=9)

            ax5.set_title('交通流峰值对比', fontsize=12, fontweight='bold')
            ax5.set_xlabel('数据集')
            ax5.set_ylabel('事件数')
            ax5.set_xticks(x)
            ax5.set_xticklabels([pd['label'] for pd in peak_data])
            ax5.legend()
            ax5.grid(True, alpha=0.3)

        plt.suptitle('V2Sim 交通流数据分析', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'traffic_flow_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"交通流分析图表已保存: {self.output_dir / 'traffic_flow_analysis.png'}")

    def create_travel_time_charts(self):
        """创建行驶时间统计图表"""
        if not HAS_MATPLOTLIB or len(self.trips) < 1:
            print("跳过行驶时间图表生成")
            return

        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 2, figure=fig)

        labels = list(self.trips.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

        # 1. 行程时间分布
        ax1 = fig.add_subplot(gs[0, 0])
        for i, label in enumerate(labels):
            all_trips = []
            for trips in self.trips[label].values():
                all_trips.extend(trips)

            if all_trips:
                durations = [t['duration']/60 for t in all_trips if t.get('duration', 0) > 0]
                if durations:
                    ax1.hist(durations, bins=50, alpha=0.6, label=f'{label}',
                            color=colors[i % len(colors)], density=True)

        ax1.set_title('行程时间分布', fontsize=12, fontweight='bold')
        ax1.set_xlabel('行程时间 (分钟)')
        ax1.set_ylabel('概率密度')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 行程时间统计对比
        ax2 = fig.add_subplot(gs[0, 1])
        time_stats = []
        for label in labels:
            if label in self.stats and 'trips' in self.stats[label]:
                trips_stats = self.stats[label]['trips']
                time_stats.append({
                    'label': label,
                    'avg': trips_stats.get('avg_duration', 0) / 60,
                    'max': trips_stats.get('max_duration', 0) / 60,
                    'min': trips_stats.get('min_duration', 0) / 60
                })

        if time_stats:
            metrics = ['avg', 'max', 'min']
            metric_names = ['平均时间', '最长时间', '最短时间']

            x = np.arange(len(metric_names))
            width = 0.35

            for i, ts in enumerate(time_stats):
                values = [ts[m] for m in metrics]
                ax2.bar(x + i*width, values, width, label=ts['label'],
                       color=colors[i % len(colors)], alpha=0.8)

            ax2.set_title('行程时间统计对比', fontsize=12, fontweight='bold')
            ax2.set_ylabel('时间 (分钟)')
            ax2.set_xticks(x + width/2)
            ax2.set_xticklabels(metric_names)
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # 3. SOC消耗与行程时间关系
        ax3 = fig.add_subplot(gs[1, 0])
        for i, label in enumerate(labels):
            all_trips = []
            for trips in self.trips[label].values():
                all_trips.extend(trips)

            if all_trips:
                durations = []
                soc_consumed = []
                for t in all_trips:
                    if t.get('duration', 0) > 0 and t.get('soc_consumed', 0) >= 0:
                        durations.append(t['duration']/60)
                        soc_consumed.append(t['soc_consumed']*100)

                if durations and soc_consumed:
                    # 采样显示（避免点太多）
                    sample_size = min(500, len(durations))
                    sample_indices = np.random.choice(len(durations), sample_size, replace=False)
                    sampled_durations = [durations[i] for i in sample_indices]
                    sampled_soc = [soc_consumed[i] for i in sample_indices]

                    ax3.scatter(sampled_durations, sampled_soc, alpha=0.3,
                              s=10, label=f'{label}', color=colors[i % len(colors)])

        ax3.set_title('SOC消耗与行程时间关系', fontsize=12, fontweight='bold')
        ax3.set_xlabel('行程时间 (分钟)')
        ax3.set_ylabel('SOC消耗 (%)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 行程数时间分布
        ax4 = fig.add_subplot(gs[1, 1])
        for i, label in enumerate(labels):
            all_trips = []
            for trips in self.trips[label].values():
                all_trips.extend(trips)

            if all_trips:
                hourly_trips = defaultdict(int)
                for trip in all_trips:
                    hour = trip['start_time'] // 3600
                    hourly_trips[hour] += 1

                hours = sorted(hourly_trips.keys())
                counts = [hourly_trips[h] for h in hours]

                ax4.plot(hours, counts, marker='o', label=f'{label}',
                        color=colors[i % len(colors)], linewidth=2)

        ax4.set_title('行程开始时间分布', fontsize=12, fontweight='bold')
        ax4.set_xlabel('时间 (小时)')
        ax4.set_ylabel('行程数')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.suptitle('V2Sim 行驶时间统计分析', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'travel_time_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"行驶时间分析图表已保存: {self.output_dir / 'travel_time_analysis.png'}")

    def generate_comprehensive_report(self):
        """生成全面的分析报告"""
        report_lines = [
            "# V2Sim 全面交通数据分析报告",
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 1. 数据概览",
            ""
        ]

        # 基础统计
        for label, stats in self.stats.items():
            report_lines.extend([
                f"### {label}",
                f"- **总记录数**: {stats['basic']['total_records']:,}",
                f"- **涉及车辆数**: {stats['basic']['unique_vehicles']:,}",
                f"- **仿真时长**: {stats['basic']['duration_hours']:.1f} 小时",
                ""
            ])

        # SOC统计
        report_lines.extend([
            "## 2. SOC统计分析",
            ""
        ])

        for label, stats in self.stats.items():
            if 'soc' in stats:
                soc = stats['soc']
                report_lines.extend([
                    f"### {label} SOC统计",
                    f"- **平均值**: {soc['mean']*100:.2f}%",
                    f"- **中位数**: {soc['median']*100:.2f}%",
                    f"- **标准差**: {soc['stdev']*100:.2f}%",
                    f"- **范围**: [{soc['min']*100:.1f}%, {soc['max']*100:.1f}%]",
                    f"- **四分位数**: Q1={soc['q1']*100:.1f}%, Q3={soc['q3']*100:.1f}%",
                    ""
                ])

        # 充电策略分析
        report_lines.extend([
            "## 3. 充电策略分析",
            ""
        ])

        for label, stats in self.stats.items():
            if 'charging' in stats:
                charging = stats['charging']
                report_lines.extend([
                    f"### {label} 充电统计",
                    f"- **总充电事件**: {charging['total_events']:,}",
                    f"- **快充/慢充**: {charging['fast_charging']}/{charging['slow_charging']}",
                    f"- **充电车辆数**: {charging['vehicles_charged']:,}",
                    f"- **平均充电时长**: {charging['avg_duration']/60:.1f} 分钟",
                    f"- **平均充电量**: {charging['avg_soc_gained']*100:.2f}%",
                    f"- **充电频率**: {charging['charging_frequency']:.2f} 次/车",
                    f"- **高峰充电时段**: {charging['peak_charging_hour']}时",
                    ""
                ])

        # 交通流分析
        report_lines.extend([
            "## 4. 交通流数据分析",
            ""
        ])

        for label, stats in self.stats.items():
            if 'peak_analysis' in stats:
                peak = stats['peak_analysis']
                report_lines.extend([
                    f"### {label} 交通流特征",
                    f"- **高峰时段**: {peak['peak_hour']}时 ({peak['peak_count']}事件)",
                    f"- **低谷时段**: {peak['low_hour']}时 ({peak['low_count']}事件)",
                    f"- **峰谷比**: {peak['peak_count']/peak['low_count']:.1f}",
                    ""
                ])

        # 行驶时间统计
        report_lines.extend([
            "## 5. 行驶时间统计",
            ""
        ])

        for label, stats in self.stats.items():
            if 'trips' in stats:
                trips = stats['trips']
                report_lines.extend([
                    f"### {label} 行程统计",
                    f"- **总行程数**: {trips['total_trips']:,}",
                    f"- **平均行程时间**: {trips['avg_duration']/60:.1f} 分钟",
                    f"- **最长/最短行程**: {trips['max_duration']/60:.1f}/{trips['min_duration']/60:.1f} 分钟",
                    f"- **平均SOC消耗**: {trips['avg_soc_consumed']*100:.2f}%",
                    f"- **总行驶时间**: {trips['total_distance_time']/3600:.1f} 小时",
                    ""
                ])

        # 对比分析
        if len(self.stats) >= 2:
            report_lines.extend([
                "## 6. 对比分析总结",
                "",
                "### 关键差异",
                ""
            ])

            labels = list(self.stats.keys())
            stats1, stats2 = self.stats[labels[0]], self.stats[labels[1]]

            # SOC差异
            if 'soc' in stats1 and 'soc' in stats2:
                soc_diff = (stats2['soc']['mean'] - stats1['soc']['mean']) * 100
                report_lines.append(f"- **SOC平均值差异**: {soc_diff:+.2f}%")

            # 充电差异
            if 'charging' in stats1 and 'charging' in stats2:
                charging_diff = stats2['charging']['total_events'] - stats1['charging']['total_events']
                freq_diff = stats2['charging']['charging_frequency'] - stats1['charging']['charging_frequency']
                report_lines.append(f"- **充电事件差异**: {charging_diff:+,} 次")
                report_lines.append(f"- **充电频率差异**: {freq_diff:+.2f} 次/车")

            # 行程差异
            if 'trips' in stats1 and 'trips' in stats2:
                time_diff = (stats2['trips']['avg_duration'] - stats1['trips']['avg_duration']) / 60
                soc_diff = (stats2['trips']['avg_soc_consumed'] - stats1['trips']['avg_soc_consumed']) * 100
                report_lines.append(f"- **平均行程时间差异**: {time_diff:+.1f} 分钟")
                report_lines.append(f"- **平均SOC消耗差异**: {soc_diff:+.2f}%")

        # 主要发现
        report_lines.extend([
            "",
            "## 7. 主要发现与建议",
            "",
            "### 主要发现",
        ])

        # 自动生成发现
        findings = []
        if len(self.stats) >= 2:
            labels = list(self.stats.keys())
            stats1, stats2 = self.stats[labels[0]], self.stats[labels[1]]

            if 'soc' in stats1 and 'soc' in stats2:
                soc_diff = (stats2['soc']['mean'] - stats1['soc']['mean']) * 100
                if abs(soc_diff) > 0.5:
                    findings.append(f"* SOC管理策略发生变化，平均SOC差异 {soc_diff:+.2f}%")

            if 'charging' in stats1 and 'charging' in stats2:
                freq_diff = stats2['charging']['charging_frequency'] - stats1['charging']['charging_frequency']
                if abs(freq_diff) > 0.1:
                    findings.append(f"* 充电行为模式改变，充电频率差异 {freq_diff:+.2f} 次/车")

            if 'trips' in stats1 and 'trips' in stats2:
                trip_diff = stats2['trips']['total_trips'] - stats1['trips']['total_trips']
                if abs(trip_diff) > 100:
                    findings.append(f"* 行程模式发生变化，总行程数差异 {trip_diff:+,}")

        if findings:
            report_lines.extend(findings)
        else:
            report_lines.append("* 数据集间差异较小，运行模式基本一致")

        report_lines.extend([
            "",
            "### 建议",
            "1. 深入分析高峰时段的交通流特征",
            "2. 优化充电站布局以提高充电效率",
            "3. 研究SOC管理策略对能耗的影响",
            "4. 评估不同时段的车辆调度策略",
            "5. 分析充电行为对电网负荷的影响",
            "",
            "---",
            f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "分析工具: V2Sim Comprehensive Traffic Analyzer v1.0"
        ])

        # 保存报告
        report_content = "\n".join(report_lines)
        report_file = self.output_dir / "comprehensive_analysis_report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"综合分析报告已保存: {report_file}")

        # 同时保存JSON格式的统计数据
        json_data = {
            'statistics': self.stats,
            'analysis_time': datetime.now().isoformat(),
            'data_summary': {}
        }

        for label in self.data:
            json_data['data_summary'][label] = {
                'record_count': len(self.data[label]),
                'trip_count': sum(len(trips) for trips in self.trips.get(label, {}).values()),
                'charging_event_count': len(self.charging_events.get(label, {}).get('all_events', []))
            }

        json_file = self.output_dir / "analysis_statistics.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        print(f"统计数据已保存: {json_file}")

    def run_comprehensive_analysis(self, *csv_files):
        """
        运行全面分析

        Args:
            csv_files: CSV文件路径和标签的元组列表，如 [(file1, label1), (file2, label2)]
        """
        print("=" * 60)
        print("V2Sim 全面交通CSV数据分析")
        print("=" * 60)

        try:
            # 1. 加载所有CSV文件
            print("\n=== 第1步: 加载数据文件 ===")
            for file_path, label in csv_files:
                self.load_csv_file(file_path, label)

            if not self.data:
                print("错误: 没有成功加载任何数据")
                return

            # 2. 计算统计信息
            print("\n=== 第2步: 计算统计信息 ===")
            for label, records in self.data.items():
                self.calculate_comprehensive_statistics(records, label)

            # 3. 生成分析图表
            print("\n=== 第3步: 生成分析图表 ===")
            self.create_soc_comparison_charts()
            self.create_charging_analysis_charts()
            self.create_traffic_flow_charts()
            self.create_travel_time_charts()

            # 4. 生成报告
            print("\n=== 第4步: 生成分析报告 ===")
            self.generate_comprehensive_report()

            print("\n" + "=" * 60)
            print("分析完成！")
            print(f"所有结果已保存在: {self.output_dir}")
            print("=" * 60)

        except Exception as e:
            print(f"\n分析过程出错: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    # 定义要分析的CSV文件
    csv_files = [
        (r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_norl_9_16_21\traffic.csv", "原生SUMO"),
        (r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_rl_9_16_22\traffic.csv", "RL插件")
    ]

    # 创建分析器并运行
    analyzer = ComprehensiveTrafficAnalyzer("comprehensive_traffic_results")
    analyzer.run_comprehensive_analysis(*csv_files)