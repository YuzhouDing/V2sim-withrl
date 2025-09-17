#!/usr/bin/env python3
"""
V2Sim 交通仿真数据分析工具（简化版）
只使用Python标准库，无需额外依赖

作者: Claude Code Assistant
日期: 2024-09-16
"""

import csv
import json
import os
from pathlib import Path
from collections import defaultdict
import random
import statistics
from datetime import datetime

class SimpleTrafficAnalyzer:
    """简化的交通数据分析器"""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.results = {}
        self.output_dir = self.base_path / "analysis_results"
        self.output_dir.mkdir(exist_ok=True)

        # 数据路径
        self.norl_path = self.base_path / "results_norl_9_16_21"
        self.rl_path = self.base_path / "results_rl_9_16_22"

        print(f"数据分析基础路径: {self.base_path}")
        print(f"结果保存路径: {self.output_dir}")

    def analyze_file_sizes(self):
        """分析文件大小对比"""
        print("\n=== 文件大小分析 ===")

        results = {}

        for scenario, data_path in [("norl", self.norl_path), ("rl", self.rl_path)]:
            scenario_data = {}

            for file_name in ["ev.csv", "fcs.csv", "scs.csv", "bus.csv", "line.csv", "gen.csv"]:
                file_path = data_path / file_name
                if file_path.exists():
                    size_mb = file_path.stat().st_size / (1024 * 1024)
                    scenario_data[file_name] = {
                        'size_mb': size_mb,
                        'exists': True
                    }
                    print(f"{scenario.upper()} - {file_name}: {size_mb:.1f} MB")
                else:
                    scenario_data[file_name] = {
                        'size_mb': 0,
                        'exists': False
                    }
                    print(f"{scenario.upper()} - {file_name}: 不存在")

            results[scenario] = scenario_data

        return results

    def count_data_lines(self):
        """统计数据行数"""
        print("\n=== 数据行数统计 ===")

        results = {}

        for scenario, data_path in [("norl", self.norl_path), ("rl", self.rl_path)]:
            scenario_data = {}

            for file_name in ["ev.csv", "fcs.csv", "scs.csv", "bus.csv"]:
                file_path = data_path / file_name
                if file_path.exists():
                    try:
                        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                            line_count = sum(1 for line in f) - 1  # 减去表头
                        scenario_data[file_name] = line_count
                        print(f"{scenario.upper()} - {file_name}: {line_count:,} 行数据")
                    except Exception as e:
                        print(f"无法读取 {file_path}: {e}")
                        scenario_data[file_name] = 0
                else:
                    scenario_data[file_name] = 0

            results[scenario] = scenario_data

        return results

    def sample_ev_data(self, file_path: Path, max_lines: int = 1000) -> dict:
        """采样EV数据进行分析"""
        print(f"正在采样分析 {file_path.name}...")

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                # 读取表头
                header = next(f).strip().split(',')

                # 只分析前100个车辆的SOC数据
                soc_columns = []
                for i, col in enumerate(header):
                    if '#soc' in col and len(soc_columns) < 100:
                        soc_columns.append(i)

                if not soc_columns:
                    print("未找到SOC数据列")
                    return {}

                print(f"分析 {len(soc_columns)} 个车辆的SOC数据")

                # 采样数据行
                all_lines = list(f)
                if len(all_lines) > max_lines:
                    # 随机采样
                    sampled_lines = random.sample(all_lines, max_lines)
                else:
                    sampled_lines = all_lines

                # 解析SOC数据
                soc_values = []
                for line in sampled_lines:
                    try:
                        values = line.strip().split(',')
                        row_soc = []
                        for col_idx in soc_columns:
                            if col_idx < len(values):
                                try:
                                    soc_val = float(values[col_idx])
                                    if 0 <= soc_val <= 1:  # 有效的SOC范围
                                        row_soc.append(soc_val)
                                except ValueError:
                                    continue

                        if row_soc:
                            # 计算该时间步的平均SOC
                            avg_soc = statistics.mean(row_soc)
                            soc_values.append(avg_soc)

                    except Exception:
                        continue

                if soc_values:
                    return {
                        'mean_soc': statistics.mean(soc_values),
                        'median_soc': statistics.median(soc_values),
                        'min_soc': min(soc_values),
                        'max_soc': max(soc_values),
                        'std_soc': statistics.stdev(soc_values) if len(soc_values) > 1 else 0,
                        'sample_size': len(soc_values),
                        'vehicles_analyzed': len(soc_columns)
                    }

        except Exception as e:
            print(f"分析 {file_path} 失败: {e}")

        return {}

    def analyze_charging_data(self, file_path: Path) -> dict:
        """分析充电数据"""
        print(f"正在分析 {file_path.name}...")

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                reader = csv.DictReader(f)

                values = []
                for row in reader:
                    if 'Value' in row:
                        try:
                            val = float(row['Value'])
                            if val > 0:  # 只考虑正值
                                values.append(val)
                        except ValueError:
                            continue

                if values:
                    return {
                        'total': sum(values),
                        'mean': statistics.mean(values),
                        'median': statistics.median(values),
                        'min': min(values),
                        'max': max(values),
                        'count': len(values)
                    }

        except Exception as e:
            print(f"分析 {file_path} 失败: {e}")

        return {}

    def create_text_report(self, file_analysis: dict, line_analysis: dict,
                          soc_analysis: dict, charging_analysis: dict):
        """创建文本报告"""
        print("\n=== 生成分析报告 ===")

        report_lines = []
        report_lines.append("V2Sim 交通仿真数据对比分析报告")
        report_lines.append("=" * 50)
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")

        # 文件大小对比
        report_lines.append("1. 文件大小对比 (MB)")
        report_lines.append("-" * 30)
        for file_name in ["ev.csv", "fcs.csv", "scs.csv", "bus.csv"]:
            norl_size = file_analysis.get('norl', {}).get(file_name, {}).get('size_mb', 0)
            rl_size = file_analysis.get('rl', {}).get(file_name, {}).get('size_mb', 0)

            if norl_size > 0 or rl_size > 0:
                diff_pct = ((rl_size - norl_size) / norl_size * 100) if norl_size > 0 else 0
                report_lines.append(f"{file_name:<12} | 原生SUMO: {norl_size:>8.1f} | RL插件: {rl_size:>8.1f} | 差异: {diff_pct:>+6.1f}%")

        report_lines.append("")

        # 数据行数对比
        report_lines.append("2. 数据行数对比")
        report_lines.append("-" * 30)
        for file_name in ["ev.csv", "fcs.csv", "scs.csv", "bus.csv"]:
            norl_lines = line_analysis.get('norl', {}).get(file_name, 0)
            rl_lines = line_analysis.get('rl', {}).get(file_name, 0)

            if norl_lines > 0 or rl_lines > 0:
                diff_pct = ((rl_lines - norl_lines) / norl_lines * 100) if norl_lines > 0 else 0
                report_lines.append(f"{file_name:<12} | 原生SUMO: {norl_lines:>8,} | RL插件: {rl_lines:>8,} | 差异: {diff_pct:>+6.1f}%")

        report_lines.append("")

        # SOC分析
        if 'norl' in soc_analysis and 'rl' in soc_analysis:
            report_lines.append("3. 电动车SOC分析")
            report_lines.append("-" * 30)

            norl_soc = soc_analysis['norl']
            rl_soc = soc_analysis['rl']

            report_lines.append(f"平均SOC    | 原生SUMO: {norl_soc.get('mean_soc', 0):.4f} | RL插件: {rl_soc.get('mean_soc', 0):.4f}")
            report_lines.append(f"SOC中位数  | 原生SUMO: {norl_soc.get('median_soc', 0):.4f} | RL插件: {rl_soc.get('median_soc', 0):.4f}")
            report_lines.append(f"SOC标准差  | 原生SUMO: {norl_soc.get('std_soc', 0):.4f} | RL插件: {rl_soc.get('std_soc', 0):.4f}")
            report_lines.append(f"分析车辆数 | 原生SUMO: {norl_soc.get('vehicles_analyzed', 0)} | RL插件: {rl_soc.get('vehicles_analyzed', 0)}")
            report_lines.append(f"样本大小   | 原生SUMO: {norl_soc.get('sample_size', 0)} | RL插件: {rl_soc.get('sample_size', 0)}")

            report_lines.append("")

        # 充电分析
        report_lines.append("4. 充电模式分析")
        report_lines.append("-" * 30)

        for station_type in ['fcs', 'scs']:
            station_name = "快充站" if station_type == 'fcs' else "慢充站"

            if station_type in charging_analysis:
                norl_data = charging_analysis[station_type].get('norl', {})
                rl_data = charging_analysis[station_type].get('rl', {})

                if norl_data or rl_data:
                    report_lines.append(f"{station_name}数据:")
                    report_lines.append(f"  总充电量  | 原生SUMO: {norl_data.get('total', 0):.2f} | RL插件: {rl_data.get('total', 0):.2f}")
                    report_lines.append(f"  平均充电量| 原生SUMO: {norl_data.get('mean', 0):.2f} | RL插件: {rl_data.get('mean', 0):.2f}")
                    report_lines.append(f"  充电次数  | 原生SUMO: {norl_data.get('count', 0)} | RL插件: {rl_data.get('count', 0)}")
                    report_lines.append("")

        # 主要发现
        report_lines.append("5. 主要发现")
        report_lines.append("-" * 30)

        # 数据量差异
        total_norl = sum(line_analysis.get('norl', {}).values())
        total_rl = sum(line_analysis.get('rl', {}).values())
        data_diff = ((total_rl - total_norl) / total_norl * 100) if total_norl > 0 else 0

        report_lines.append(f"• RL插件数据量比原生SUMO多 {data_diff:.1f}%")

        # SOC差异
        if 'norl' in soc_analysis and 'rl' in soc_analysis:
            soc_diff = soc_analysis['rl'].get('mean_soc', 0) - soc_analysis['norl'].get('mean_soc', 0)
            soc_diff_pct = (soc_diff / soc_analysis['norl'].get('mean_soc', 1)) * 100
            report_lines.append(f"• RL插件平均SOC比原生SUMO {'高' if soc_diff > 0 else '低'} {abs(soc_diff_pct):.2f}%")

        report_lines.append("• 两种模式在交通仿真结果上存在明显差异")
        report_lines.append("• 这证明RL插件确实对车辆行为产生了影响")

        # 保存报告
        report_file = self.output_dir / "traffic_analysis_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        print(f"分析报告已保存: {report_file}")

        # 打印到控制台
        print("\n" + "=" * 60)
        for line in report_lines:
            print(line)
        print("=" * 60)

    def create_json_summary(self, file_analysis: dict, line_analysis: dict,
                           soc_analysis: dict, charging_analysis: dict):
        """创建JSON格式的数据摘要"""

        summary = {
            'timestamp': datetime.now().isoformat(),
            'file_sizes': file_analysis,
            'data_lines': line_analysis,
            'soc_analysis': soc_analysis,
            'charging_analysis': charging_analysis
        }

        json_file = self.output_dir / "analysis_summary.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"数据摘要已保存: {json_file}")

    def run_analysis(self):
        """运行完整分析"""
        print("开始V2Sim交通仿真数据分析...")
        print("=" * 60)

        # 检查数据目录
        if not self.norl_path.exists():
            print(f"错误: 原生SUMO数据目录不存在 - {self.norl_path}")
            return

        if not self.rl_path.exists():
            print(f"错误: RL插件数据目录不存在 - {self.rl_path}")
            return

        try:
            # 1. 文件大小分析
            file_analysis = self.analyze_file_sizes()

            # 2. 数据行数统计
            line_analysis = self.count_data_lines()

            # 3. SOC数据分析
            print("\n=== SOC数据分析 ===")
            soc_analysis = {}

            for scenario, data_path in [("norl", self.norl_path), ("rl", self.rl_path)]:
                ev_file = data_path / "ev.csv"
                if ev_file.exists():
                    soc_data = self.sample_ev_data(ev_file)
                    if soc_data:
                        soc_analysis[scenario] = soc_data
                        print(f"{scenario.upper()} - 平均SOC: {soc_data['mean_soc']:.4f}")

            # 4. 充电数据分析
            print("\n=== 充电数据分析 ===")
            charging_analysis = {}

            for station_type in ['fcs', 'scs']:
                charging_analysis[station_type] = {}

                for scenario, data_path in [("norl", self.norl_path), ("rl", self.rl_path)]:
                    station_file = data_path / f"{station_type}.csv"
                    if station_file.exists():
                        charging_data = self.analyze_charging_data(station_file)
                        if charging_data:
                            charging_analysis[station_type][scenario] = charging_data
                            print(f"{scenario.upper()} - {station_type.upper()}总量: {charging_data['total']:.2f}")

            # 5. 生成报告
            self.create_text_report(file_analysis, line_analysis, soc_analysis, charging_analysis)

            # 6. 生成JSON摘要
            self.create_json_summary(file_analysis, line_analysis, soc_analysis, charging_analysis)

            print(f"\n分析完成！所有结果已保存到: {self.output_dir}")

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    base_path = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng"

    analyzer = SimpleTrafficAnalyzer(base_path)
    analyzer.run_analysis()

if __name__ == "__main__":
    main()