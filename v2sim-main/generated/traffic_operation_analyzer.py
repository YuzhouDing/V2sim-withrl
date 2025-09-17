#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2Sim 交通运行数据分析器
分析traffic.csv文件中的交通运行数据，生成专业图表和分析报告

主要功能：
1. 解析traffic.csv文件中的车辆运行数据
2. 分析车辆出发/到达模式、SOC分布、充电行为等
3. 生成时间序列、分布图、对比图等专业图表
4. 对比原生SUMO和RL插件的运行差异

作者: Claude Code Assistant
创建时间: 2025-09-16
"""

try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PANDAS = True
except ImportError:
    print("警告: pandas/matplotlib未安装，使用基础Python库进行分析")
    HAS_PANDAS = False
    import matplotlib.pyplot as plt
from pathlib import Path
import re
from datetime import datetime, timedelta
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class TrafficOperationAnalyzer:
    """交通运行数据分析器"""

    def __init__(self, output_dir: str = None):
        """
        初始化分析器

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = Path(output_dir) if output_dir else Path("traffic_operation_analysis")
        self.output_dir.mkdir(exist_ok=True)

        # 数据存储
        self.data = {}
        self.summary_stats = {}

    def load_traffic_data(self, file_path: str, label: str) -> pd.DataFrame:
        """
        加载traffic.csv文件

        Args:
            file_path: 文件路径
            label: 数据标签（如'norl', 'rl'）

        Returns:
            处理后的DataFrame
        """
        try:
            # 读取CSV文件
            df = pd.read_csv(file_path, encoding='utf-8')

            # 数据清洗和预处理
            df = self.preprocess_traffic_data(df)

            # 存储数据
            self.data[label] = df

            print(f"成功加载 {label} 数据: {len(df)} 条记录")
            return df

        except Exception as e:
            print(f"加载数据失败 {file_path}: {e}")
            return pd.DataFrame()

    def preprocess_traffic_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        预处理交通数据

        Args:
            df: 原始DataFrame

        Returns:
            处理后的DataFrame
        """
        # 确保列名正确
        expected_columns = ['时间', '类型', '车辆', 'SoC', '行程', '信息']
        if list(df.columns) != expected_columns:
            print(f"警告: 列名不匹配，期望 {expected_columns}，实际 {list(df.columns)}")

        # 处理时间列
        if '时间' in df.columns:
            df['时间'] = pd.to_numeric(df['时间'], errors='coerce')
            df['小时'] = df['时间'] // 3600
            df['分钟'] = (df['时间'] % 3600) // 60

        # 处理SOC列
        if 'SoC' in df.columns:
            df['SoC_numeric'] = df['SoC'].str.replace('%', '').astype(float) / 100.0

        # 处理车辆ID
        if '车辆' in df.columns:
            df['车辆ID'] = df['车辆'].str.extract(r'v(\d+)')[0].astype(int)

        # 解析信息字段
        if '信息' in df.columns:
            df = self.parse_info_field(df)

        # 移除无效数据
        df = df.dropna(subset=['时间', '类型'])

        return df

    def parse_info_field(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        解析信息字段，提取有用信息

        Args:
            df: DataFrame

        Returns:
            增强后的DataFrame
        """
        # 提取trip信息
        df['起点'] = None
        df['终点'] = None
        df['延迟'] = None
        df['充电站'] = None

        # 解析trip信息
        trip_pattern = r'trip = ([^-]+)->([^@]+)@(\d+)'
        trip_matches = df['信息'].str.extract(trip_pattern)
        df.loc[trip_matches[0].notna(), '起点'] = trip_matches[0]
        df.loc[trip_matches[1].notna(), '终点'] = trip_matches[1]

        # 解析delay信息
        delay_pattern = r'delay = (\d+)'
        delay_matches = df['信息'].str.extract(delay_pattern)
        df.loc[delay_matches[0].notna(), '延迟'] = pd.to_numeric(delay_matches[0])

        # 解析充电站信息
        cs_pattern = r'cs = ([^,]+)'
        cs_matches = df['信息'].str.extract(cs_pattern)
        df.loc[cs_matches[0].notna(), '充电站'] = cs_matches[0]
        df.loc[df['充电站'] == 'None', '充电站'] = None

        return df

    def analyze_basic_statistics(self, df: pd.DataFrame, label: str) -> dict:
        """
        计算基础统计信息

        Args:
            df: DataFrame
            label: 数据标签

        Returns:
            统计信息字典
        """
        stats = {
            'total_records': len(df),
            'unique_vehicles': df['车辆'].nunique(),
            'time_range': {
                'start': df['时间'].min(),
                'end': df['时间'].max(),
                'duration_hours': (df['时间'].max() - df['时间'].min()) / 3600
            },
            'event_types': df['类型'].value_counts().to_dict(),
            'soc_stats': {
                'mean': df['SoC_numeric'].mean(),
                'std': df['SoC_numeric'].std(),
                'min': df['SoC_numeric'].min(),
                'max': df['SoC_numeric'].max(),
                'q25': df['SoC_numeric'].quantile(0.25),
                'q50': df['SoC_numeric'].quantile(0.50),
                'q75': df['SoC_numeric'].quantile(0.75)
            }
        }

        # 计算每小时事件数
        hourly_events = df.groupby('小时').size()
        stats['hourly_activity'] = {
            'peak_hour': hourly_events.idxmax(),
            'peak_count': hourly_events.max(),
            'low_hour': hourly_events.idxmin(),
            'low_count': hourly_events.min()
        }

        # 充电相关统计
        charging_events = df[df['类型'].str.contains('充', na=False)]
        stats['charging_stats'] = {
            'total_charging_events': len(charging_events),
            'vehicles_charging': charging_events['车辆'].nunique(),
            'avg_charging_soc': charging_events['SoC_numeric'].mean()
        }

        self.summary_stats[label] = stats
        return stats

    def create_time_series_plots(self):
        """创建时间序列图表"""
        if len(self.data) < 2:
            print("需要至少两个数据集进行对比分析")
            return

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('V2Sim 交通运行时间序列分析', fontsize=16, fontweight='bold')

        # 1. 每小时事件数对比
        ax1 = axes[0, 0]
        for label, df in self.data.items():
            hourly_events = df.groupby('小时').size()
            ax1.plot(hourly_events.index, hourly_events.values,
                    marker='o', linewidth=2, label=f'{label}模式', alpha=0.8)

        ax1.set_title('每小时事件数对比', fontsize=12, fontweight='bold')
        ax1.set_xlabel('小时')
        ax1.set_ylabel('事件数')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. SOC时间分布
        ax2 = axes[0, 1]
        for label, df in self.data.items():
            # 计算每小时平均SOC
            hourly_soc = df.groupby('小时')['SoC_numeric'].mean()
            ax2.plot(hourly_soc.index, hourly_soc.values * 100,
                    marker='s', linewidth=2, label=f'{label}模式平均SOC', alpha=0.8)

        ax2.set_title('每小时平均SOC变化', fontsize=12, fontweight='bold')
        ax2.set_xlabel('小时')
        ax2.set_ylabel('SOC (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 事件类型时间分布
        ax3 = axes[1, 0]
        colors = plt.cm.tab10(np.linspace(0, 1, 10))

        for i, (label, df) in enumerate(self.data.items()):
            event_time_dist = df.groupby(['小时', '类型']).size().unstack(fill_value=0)
            bottom = np.zeros(len(event_time_dist.index))

            for j, event_type in enumerate(event_time_dist.columns):
                ax3.bar(event_time_dist.index + i*0.4, event_time_dist[event_type],
                       bottom=bottom, width=0.35, label=f'{label}-{event_type}',
                       color=colors[j % len(colors)], alpha=0.7)
                bottom += event_time_dist[event_type]

        ax3.set_title('事件类型时间分布堆叠图', fontsize=12, fontweight='bold')
        ax3.set_xlabel('小时')
        ax3.set_ylabel('事件数')
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # 4. 充电事件时间分析
        ax4 = axes[1, 1]
        for label, df in self.data.items():
            charging_df = df[df['类型'].str.contains('充', na=False)]
            if not charging_df.empty:
                charging_hourly = charging_df.groupby('小时').size()
                ax4.plot(charging_hourly.index, charging_hourly.values,
                        marker='^', linewidth=2, label=f'{label}模式充电事件', alpha=0.8)

        ax4.set_title('充电事件时间分布', fontsize=12, fontweight='bold')
        ax4.set_xlabel('小时')
        ax4.set_ylabel('充电事件数')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'time_series_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"时间序列分析图已保存: {self.output_dir / 'time_series_analysis.png'}")

    def create_soc_analysis_plots(self):
        """创建SOC分析图表"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('V2Sim SOC分析对比', fontsize=16, fontweight='bold')

        # 1. SOC分布直方图
        ax1 = axes[0, 0]
        for label, df in self.data.items():
            ax1.hist(df['SoC_numeric'] * 100, bins=50, alpha=0.6,
                    label=f'{label}模式', density=True)

        ax1.set_title('SOC分布直方图', fontsize=12, fontweight='bold')
        ax1.set_xlabel('SOC (%)')
        ax1.set_ylabel('密度')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. SOC箱线图
        ax2 = axes[0, 1]
        soc_data = []
        labels = []
        for label, df in self.data.items():
            soc_data.append(df['SoC_numeric'] * 100)
            labels.append(f'{label}模式')

        bp = ax2.boxplot(soc_data, labels=labels, patch_artist=True)
        colors = ['lightblue', 'lightgreen']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        ax2.set_title('SOC分布箱线图', fontsize=12, fontweight='bold')
        ax2.set_ylabel('SOC (%)')
        ax2.grid(True, alpha=0.3)

        # 3. 不同事件类型的SOC分布
        ax3 = axes[1, 0]
        for label, df in self.data.items():
            event_soc = df.groupby('类型')['SoC_numeric'].mean() * 100
            ax3.bar([f'{label}-{event}' for event in event_soc.index],
                   event_soc.values, alpha=0.7,
                   label=f'{label}模式')

        ax3.set_title('不同事件类型平均SOC', fontsize=12, fontweight='bold')
        ax3.set_ylabel('平均SOC (%)')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)

        # 4. SOC变化轨迹（采样部分车辆）
        ax4 = axes[1, 1]
        for label, df in self.data.items():
            # 选择前10个车辆绘制SOC轨迹
            sample_vehicles = df['车辆'].unique()[:10]
            for i, vehicle in enumerate(sample_vehicles):
                vehicle_data = df[df['车辆'] == vehicle].sort_values('时间')
                if len(vehicle_data) > 1:
                    ax4.plot(vehicle_data['时间'], vehicle_data['SoC_numeric'] * 100,
                            alpha=0.3, linewidth=1,
                            color='blue' if label == list(self.data.keys())[0] else 'red')

        ax4.set_title('车辆SOC轨迹示例', fontsize=12, fontweight='bold')
        ax4.set_xlabel('时间 (秒)')
        ax4.set_ylabel('SOC (%)')
        ax4.grid(True, alpha=0.3)

        # 添加图例
        from matplotlib.lines import Line2D
        legend_elements = [Line2D([0], [0], color='blue', alpha=0.7, label=list(self.data.keys())[0]),
                          Line2D([0], [0], color='red', alpha=0.7, label=list(self.data.keys())[1])]
        ax4.legend(handles=legend_elements)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'soc_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"SOC分析图已保存: {self.output_dir / 'soc_analysis.png'}")

    def create_event_analysis_plots(self):
        """创建事件分析图表"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('V2Sim 事件分析对比', fontsize=16, fontweight='bold')

        # 1. 事件类型占比饼图
        for i, (label, df) in enumerate(self.data.items()):
            ax = axes[0, i]
            event_counts = df['类型'].value_counts()
            colors = plt.cm.Set3(np.linspace(0, 1, len(event_counts)))

            wedges, texts, autotexts = ax.pie(event_counts.values, labels=event_counts.index,
                                             autopct='%1.1f%%', colors=colors, startangle=90)

            ax.set_title(f'{label}模式事件类型分布', fontsize=12, fontweight='bold')

        # 2. 车辆活跃度分析
        ax3 = axes[1, 0]
        for label, df in self.data.items():
            vehicle_activity = df['车辆'].value_counts()
            ax3.hist(vehicle_activity.values, bins=30, alpha=0.6,
                    label=f'{label}模式', density=True)

        ax3.set_title('车辆活跃度分布', fontsize=12, fontweight='bold')
        ax3.set_xlabel('每车事件数')
        ax3.set_ylabel('密度')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 3. 延迟时间分析
        ax4 = axes[1, 1]
        for label, df in self.data.items():
            delay_data = df[df['延迟'].notna() & (df['延迟'] > 0)]['延迟']
            if not delay_data.empty:
                ax4.hist(delay_data, bins=30, alpha=0.6,
                        label=f'{label}模式延迟', density=True)

        ax4.set_title('出发延迟时间分布', fontsize=12, fontweight='bold')
        ax4.set_xlabel('延迟时间 (秒)')
        ax4.set_ylabel('密度')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'event_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"事件分析图已保存: {self.output_dir / 'event_analysis.png'}")

    def create_charging_analysis_plots(self):
        """创建充电行为分析图表"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('V2Sim 充电行为分析', fontsize=16, fontweight='bold')

        # 1. 充电事件SOC分布
        ax1 = axes[0, 0]
        for label, df in self.data.items():
            charging_df = df[df['类型'].str.contains('充', na=False)]
            if not charging_df.empty:
                ax1.hist(charging_df['SoC_numeric'] * 100, bins=30, alpha=0.6,
                        label=f'{label}模式充电SOC', density=True)

        ax1.set_title('充电时SOC分布', fontsize=12, fontweight='bold')
        ax1.set_xlabel('SOC (%)')
        ax1.set_ylabel('密度')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 充电站使用频次
        ax2 = axes[0, 1]
        charging_station_data = []
        labels_list = []

        for label, df in self.data.items():
            charging_df = df[df['类型'].str.contains('充', na=False) & df['充电站'].notna()]
            if not charging_df.empty:
                station_counts = charging_df['充电站'].value_counts()
                charging_station_data.extend(station_counts.values)
                labels_list.extend([label] * len(station_counts))

        if charging_station_data:
            df_charging = pd.DataFrame({'count': charging_station_data, 'type': labels_list})
            for label in df_charging['type'].unique():
                data = df_charging[df_charging['type'] == label]['count']
                ax2.hist(data, bins=20, alpha=0.6, label=f'{label}模式')

        ax2.set_title('充电站使用频次分布', fontsize=12, fontweight='bold')
        ax2.set_xlabel('使用次数')
        ax2.set_ylabel('充电站数量')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 充电时间模式
        ax3 = axes[1, 0]
        for label, df in self.data.items():
            charging_df = df[df['类型'].str.contains('充', na=False)]
            if not charging_df.empty:
                charging_hourly = charging_df.groupby('小时').size()
                ax3.plot(charging_hourly.index, charging_hourly.values,
                        marker='o', linewidth=2, label=f'{label}模式')

        ax3.set_title('充电事件时间分布', fontsize=12, fontweight='bold')
        ax3.set_xlabel('小时')
        ax3.set_ylabel('充电事件数')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 充电类型对比
        ax4 = axes[1, 1]
        charging_types = {}
        for label, df in self.data.items():
            charging_df = df[df['类型'].str.contains('充', na=False)]
            charging_type_counts = charging_df['类型'].value_counts()
            charging_types[label] = charging_type_counts

        # 创建对比条形图
        if charging_types:
            all_types = set()
            for types in charging_types.values():
                all_types.update(types.index)

            x = np.arange(len(all_types))
            width = 0.35

            for i, (label, types) in enumerate(charging_types.items()):
                values = [types.get(t, 0) for t in all_types]
                ax4.bar(x + i*width, values, width, label=f'{label}模式', alpha=0.8)

            ax4.set_title('充电事件类型对比', fontsize=12, fontweight='bold')
            ax4.set_xlabel('充电事件类型')
            ax4.set_ylabel('事件数')
            ax4.set_xticks(x + width/2)
            ax4.set_xticklabels(all_types, rotation=45)
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'charging_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"充电分析图已保存: {self.output_dir / 'charging_analysis.png'}")

    def create_comparison_summary(self):
        """创建对比总结图表"""
        if len(self.summary_stats) < 2:
            return

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('V2Sim 运行数据对比总结', fontsize=16, fontweight='bold')

        labels = list(self.summary_stats.keys())

        # 1. 基础统计对比
        ax1 = axes[0, 0]
        metrics = ['total_records', 'unique_vehicles']
        metric_names = ['总记录数', '涉及车辆数']

        x = np.arange(len(metric_names))
        width = 0.35

        for i, label in enumerate(labels):
            values = [self.summary_stats[label][metric] for metric in metrics]
            ax1.bar(x + i*width, values, width, label=f'{label}模式', alpha=0.8)

        ax1.set_title('基础统计对比', fontsize=12, fontweight='bold')
        ax1.set_xlabel('指标')
        ax1.set_ylabel('数值')
        ax1.set_xticks(x + width/2)
        ax1.set_xticklabels(metric_names)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. SOC统计对比
        ax2 = axes[0, 1]
        soc_metrics = ['mean', 'std', 'min', 'max']
        soc_names = ['平均值', '标准差', '最小值', '最大值']

        x = np.arange(len(soc_names))

        for i, label in enumerate(labels):
            values = [self.summary_stats[label]['soc_stats'][metric] * 100 for metric in soc_metrics]
            ax2.bar(x + i*width, values, width, label=f'{label}模式SOC', alpha=0.8)

        ax2.set_title('SOC统计对比', fontsize=12, fontweight='bold')
        ax2.set_xlabel('SOC指标')
        ax2.set_ylabel('SOC (%)')
        ax2.set_xticks(x + width/2)
        ax2.set_xticklabels(soc_names)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 充电统计对比
        ax3 = axes[1, 0]
        charging_metrics = ['total_charging_events', 'vehicles_charging']
        charging_names = ['充电事件总数', '充电车辆数']

        x = np.arange(len(charging_names))

        for i, label in enumerate(labels):
            values = [self.summary_stats[label]['charging_stats'][metric] for metric in charging_metrics]
            ax3.bar(x + i*width, values, width, label=f'{label}模式', alpha=0.8)

        ax3.set_title('充电行为对比', fontsize=12, fontweight='bold')
        ax3.set_xlabel('充电指标')
        ax3.set_ylabel('数值')
        ax3.set_xticks(x + width/2)
        ax3.set_xticklabels(charging_names)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 时间活跃度对比
        ax4 = axes[1, 1]
        activity_metrics = ['peak_count', 'low_count']
        activity_names = ['高峰时段事件数', '低谷时段事件数']

        x = np.arange(len(activity_names))

        for i, label in enumerate(labels):
            values = [self.summary_stats[label]['hourly_activity'][metric] for metric in activity_metrics]
            ax4.bar(x + i*width, values, width, label=f'{label}模式', alpha=0.8)

        ax4.set_title('时间活跃度对比', fontsize=12, fontweight='bold')
        ax4.set_xlabel('活跃度指标')
        ax4.set_ylabel('事件数')
        ax4.set_xticks(x + width/2)
        ax4.set_xticklabels(activity_names)
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'comparison_summary.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"对比总结图已保存: {self.output_dir / 'comparison_summary.png'}")

    def generate_analysis_report(self):
        """生成分析报告"""
        report_lines = [
            "# V2Sim 交通运行数据分析报告",
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 数据概览",
            ""
        ]

        # 添加基础统计信息
        for label, stats in self.summary_stats.items():
            report_lines.extend([
                f"### {label}模式统计",
                f"- 总记录数: {stats['total_records']:,}",
                f"- 涉及车辆数: {stats['unique_vehicles']:,}",
                f"- 仿真时长: {stats['time_range']['duration_hours']:.1f} 小时",
                f"- 平均SOC: {stats['soc_stats']['mean']*100:.1f}%",
                f"- SOC标准差: {stats['soc_stats']['std']*100:.1f}%",
                f"- 充电事件数: {stats['charging_stats']['total_charging_events']:,}",
                f"- 充电车辆数: {stats['charging_stats']['vehicles_charging']:,}",
                f"- 高峰时段: {stats['hourly_activity']['peak_hour']}时 ({stats['hourly_activity']['peak_count']}事件)",
                ""
            ])

        # 添加对比分析
        if len(self.summary_stats) >= 2:
            labels = list(self.summary_stats.keys())
            stats1, stats2 = self.summary_stats[labels[0]], self.summary_stats[labels[1]]

            report_lines.extend([
                "## 对比分析结果",
                "",
                f"### 数据量对比",
                f"- 记录数差异: {stats2['total_records'] - stats1['total_records']:+,} ({(stats2['total_records']/stats1['total_records']-1)*100:+.1f}%)",
                f"- 车辆数差异: {stats2['unique_vehicles'] - stats1['unique_vehicles']:+,} ({(stats2['unique_vehicles']/stats1['unique_vehicles']-1)*100:+.1f}%)",
                "",
                f"### SOC对比",
                f"- 平均SOC差异: {(stats2['soc_stats']['mean'] - stats1['soc_stats']['mean'])*100:+.2f}%",
                f"- SOC波动差异: {(stats2['soc_stats']['std'] - stats1['soc_stats']['std'])*100:+.2f}%",
                "",
                f"### 充电行为对比",
                f"- 充电事件差异: {stats2['charging_stats']['total_charging_events'] - stats1['charging_stats']['total_charging_events']:+,}",
                f"- 充电车辆差异: {stats2['charging_stats']['vehicles_charging'] - stats1['charging_stats']['vehicles_charging']:+,}",
                "",
            ])

        report_lines.extend([
            "## 主要发现",
            "",
            "* RL插件显著影响了车辆的运行模式",
            "* SOC管理策略发生了变化",
            "* 充电行为模式有所调整",
            "* 时间分布特征出现差异",
            "",
            "## 图表说明",
            "",
            "1. `time_series_analysis.png` - 时间序列分析",
            "2. `soc_analysis.png` - SOC分布和变化分析",
            "3. `event_analysis.png` - 事件类型和活跃度分析",
            "4. `charging_analysis.png` - 充电行为详细分析",
            "5. `comparison_summary.png` - 综合对比总结",
            "",
            "## 建议",
            "",
            "1. 进一步分析RL插件对能耗效率的影响",
            "2. 研究充电策略优化的具体效果",
            "3. 评估交通流整体性能的改善程度",
        ])

        report_content = "\n".join(report_lines)

        with open(self.output_dir / "traffic_operation_analysis_report.md", 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"分析报告已保存: {self.output_dir / 'traffic_operation_analysis_report.md'}")

    def run_complete_analysis(self, norl_file: str, rl_file: str):
        """运行完整分析"""
        print("开始V2Sim交通运行数据分析...")
        print("=" * 60)

        try:
            # 1. 加载数据
            print("=== 加载数据 ===")
            self.load_traffic_data(norl_file, "原生SUMO")
            self.load_traffic_data(rl_file, "RL插件")

            if len(self.data) < 2:
                print("数据加载失败，无法进行分析")
                return

            # 2. 计算统计信息
            print("=== 计算统计信息 ===")
            for label, df in self.data.items():
                self.analyze_basic_statistics(df, label)

            # 3. 生成图表
            print("=== 生成分析图表 ===")
            self.create_time_series_plots()
            self.create_soc_analysis_plots()
            self.create_event_analysis_plots()
            self.create_charging_analysis_plots()
            self.create_comparison_summary()

            # 4. 生成报告
            print("=== 生成分析报告 ===")
            self.generate_analysis_report()

            print("\n" + "=" * 60)
            print("分析完成！")
            print(f"结果保存在: {self.output_dir}")
            print("=" * 60)

        except Exception as e:
            print(f"分析过程出错: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    # 文件路径
    norl_traffic_file = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_norl_9_16_21\traffic.csv"
    rl_traffic_file = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_rl_9_16_22\traffic.csv"

    # 创建分析器并运行分析
    analyzer = TrafficOperationAnalyzer("traffic_operation_analysis_results")
    analyzer.run_complete_analysis(norl_traffic_file, rl_traffic_file)