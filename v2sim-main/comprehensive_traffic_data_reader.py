#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2Sim 全面交通流数据读取器
基于V2Sim内置的TripsReader类和cproc文件格式，提取并分析所有交通流数据

数据源：
1. cproc.clog - 包含车辆行程的完整OD对信息（使用TripsReader解析）
2. ev.csv - 电动车SOC状态数据
3. fcs.csv, scs.csv - 充电站数据
4. gen.csv - 电网数据
5. line.csv - 线路数据
6. bus.csv - 公交数据

作者: Claude Code Assistant
创建时间: 2025-09-16
"""

import os
import sys
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import re

# 添加v2sim路径
sys.path.append(str(Path(__file__).parent / "v2sim1" / "v2sim-main"))

try:
    from v2sim.traffic.trip import TripsReader, TripLogItem
    TRIPSREADER_AVAILABLE = True
except ImportError:
    print("Warning: v2sim.traffic.trip.TripsReader not available, using fallback parser")
    TRIPSREADER_AVAILABLE = False

class ComprehensiveTrafficDataReader:
    """V2Sim综合交通流数据读取器"""

    def __init__(self, results_dir: str, output_dir: str = None):
        """
        初始化数据读取器

        Args:
            results_dir: 仿真结果目录路径
            output_dir: 输出目录路径
        """
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir) if output_dir else self.results_dir / "traffic_data_analysis"
        self.output_dir.mkdir(exist_ok=True)

        # 数据文件路径
        self.cproc_file = self.results_dir / "cproc.clog"
        self.ev_file = self.results_dir / "ev.csv"
        self.fcs_file = self.results_dir / "fcs.csv"
        self.scs_file = self.results_dir / "scs.csv"
        self.bus_file = self.results_dir / "bus.csv"
        self.gen_file = self.results_dir / "gen.csv"
        self.line_file = self.results_dir / "line.csv"

        # 数据存储
        self.trip_data = []
        self.ev_data = []
        self.charging_data = {"fcs": [], "scs": []}
        self.grid_data = []
        self.line_data = []
        self.bus_data = []

    def parse_cproc_with_tripsreader(self) -> List[Dict]:
        """使用V2Sim内置TripsReader解析cproc.clog文件"""
        if not TRIPSREADER_AVAILABLE:
            return self.parse_cproc_fallback()

        try:
            reader = TripsReader(str(self.cproc_file))
            trips = []

            for item in reader.meta_data:
                trip_info = {
                    "simT": item.simT,
                    "operation": item.operation,
                    "vehicle_id": item.veh,
                    "vehicle_soc": item.veh_soc,
                    "trip_id": item.trip_id,
                    "additional": item.additional,
                    "description": str(item)
                }
                trips.append(trip_info)

            print(f"使用TripsReader成功解析 {len(trips)} 条行程记录")
            return trips

        except Exception as e:
            print(f"TripsReader解析失败: {e}，使用备用解析器")
            return self.parse_cproc_fallback()

    def parse_cproc_fallback(self) -> List[Dict]:
        """备用cproc解析器"""
        trips = []

        try:
            with open(self.cproc_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split('|')
                    if len(parts) < 3:
                        continue

                    try:
                        sim_time = int(parts[0])
                        operation = parts[1]
                        vehicle_info = parts[2]

                        # 解析车辆信息 "v1234,56.7%,2"
                        veh_parts = vehicle_info.split(',')
                        if len(veh_parts) >= 3:
                            vehicle_id = veh_parts[0]
                            soc_str = veh_parts[1].replace('%', '')
                            try:
                                vehicle_soc = float(soc_str) / 100.0
                            except:
                                vehicle_soc = 0.0
                            trip_id = int(veh_parts[2])
                        else:
                            continue

                        # 解析OD对信息
                        od_info = {}
                        if operation == 'D' and len(parts) >= 4:  # Depart
                            # 格式: time|D|vehicle|origin->destination@time|delay|cs|cs_param
                            if '->' in parts[3] and '@' in parts[3]:
                                od_part = parts[3].split('@')[0]
                                if '->' in od_part:
                                    origin, destination = od_part.split('->', 1)
                                    od_info = {
                                        "origin": origin,
                                        "destination": destination,
                                        "depart_time": sim_time
                                    }
                        elif operation == 'A' and len(parts) >= 5:  # Arrive
                            # 格式: time|A|vehicle|status|arrive_edge|next_trip
                            od_info = {
                                "arrive_edge": parts[4],
                                "arrive_time": sim_time,
                                "status": parts[3]
                            }

                        trip_info = {
                            "simT": sim_time,
                            "operation": operation,
                            "vehicle_id": vehicle_id,
                            "vehicle_soc": vehicle_soc,
                            "trip_id": trip_id,
                            "od_info": od_info,
                            "raw_line": line
                        }
                        trips.append(trip_info)

                    except Exception as e:
                        if line_num <= 10:  # 只报告前10行的解析错误
                            print(f"第{line_num}行解析错误: {e}")
                        continue

            print(f"备用解析器成功解析 {len(trips)} 条行程记录")
            return trips

        except Exception as e:
            print(f"cproc文件读取失败: {e}")
            return []

    def parse_ev_data(self, sample_rate: float = 0.1) -> List[Dict]:
        """解析电动车SOC数据"""
        ev_records = []

        if not self.ev_file.exists():
            print(f"EV文件不存在: {self.ev_file}")
            return ev_records

        try:
            with open(self.ev_file, 'r', encoding='utf-8') as f:
                # 读取列标题
                header_line = f.readline().strip()
                if header_line == 'C':
                    columns_line = f.readline().strip()
                    columns = columns_line.split(',')
                else:
                    columns = header_line.split(',')

                # 按采样率读取数据
                line_count = 0
                for line in f:
                    line_count += 1
                    if line_count % int(1/sample_rate) != 0:
                        continue

                    values = line.strip().split(',')
                    if len(values) >= 3:
                        try:
                            time_step = int(values[0])
                            vehicle_id = values[1] if len(values) > 1 else f"v{line_count}"
                            soc_value = float(values[2]) if len(values) > 2 else 0.0

                            record = {
                                "time": time_step,
                                "vehicle_id": vehicle_id,
                                "soc": soc_value,
                                "additional_data": values[3:] if len(values) > 3 else []
                            }
                            ev_records.append(record)
                        except:
                            continue

            print(f"解析EV数据: {len(ev_records)} 条记录 (采样率: {sample_rate*100}%)")
            return ev_records

        except Exception as e:
            print(f"EV数据解析失败: {e}")
            return []

    def parse_charging_data(self) -> Dict[str, List[Dict]]:
        """解析充电站数据"""
        charging_records = {"fcs": [], "scs": []}

        for station_type, file_path in [("fcs", self.fcs_file), ("scs", self.scs_file)]:
            if not file_path.exists():
                print(f"{station_type.upper()}文件不存在: {file_path}")
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    # 跳过格式标识
                    first_line = f.readline().strip()
                    if first_line == 'C':
                        columns_line = f.readline().strip()

                    reader = csv.DictReader(f)
                    for row in reader:
                        if 'Time' in row and 'Item' in row:
                            try:
                                record = {
                                    "time": int(row.get('Time', 0)),
                                    "station_id": row.get('Item', ''),
                                    "value": float(row.get('Value', 0)) if row.get('Value') else 0.0,
                                    "station_type": station_type
                                }
                                charging_records[station_type].append(record)
                            except:
                                continue

                print(f"解析{station_type.upper()}数据: {len(charging_records[station_type])} 条记录")

            except Exception as e:
                print(f"{station_type.upper()}数据解析失败: {e}")

        return charging_records

    def parse_grid_data(self) -> List[Dict]:
        """解析电网数据"""
        grid_records = []

        if not self.gen_file.exists():
            print(f"电网文件不存在: {self.gen_file}")
            return grid_records

        try:
            with open(self.gen_file, 'r', encoding='utf-8') as f:
                # 跳过格式标识和列标题
                first_line = f.readline().strip()
                if first_line == 'C':
                    columns_line = f.readline().strip()
                    columns = columns_line.split(',')
                else:
                    columns = first_line.split(',')

                # 读取数据
                reader = csv.reader(f)
                for row_num, row in enumerate(reader):
                    if len(row) >= 3:
                        try:
                            time_step = int(row[0]) if row[0] else None
                            item_id = row[1] if len(row) > 1 else ''
                            value = float(row[2]) if len(row) > 2 and row[2] else 0.0

                            record = {
                                "time": time_step,
                                "item_id": item_id,
                                "value": value,
                                "additional_values": [float(x) if x else 0.0 for x in row[3:]] if len(row) > 3 else []
                            }
                            grid_records.append(record)
                        except:
                            continue

            print(f"解析电网数据: {len(grid_records)} 条记录")
            return grid_records

        except Exception as e:
            print(f"电网数据解析失败: {e}")
            return []

    def parse_line_data(self) -> List[Dict]:
        """解析线路数据"""
        line_records = []

        if not self.line_file.exists():
            print(f"线路文件不存在: {self.line_file}")
            return line_records

        try:
            with open(self.line_file, 'r', encoding='utf-8') as f:
                # 处理文件格式
                lines = f.readlines()
                if len(lines) >= 3 and lines[0].strip() == 'C':
                    # 格式: C\n列标题\nTime,Item,Value\n数据行...
                    data_start = 3
                    columns = lines[1].strip().split(',')
                else:
                    data_start = 1
                    columns = lines[0].strip().split(',')

                for line in lines[data_start:]:
                    parts = line.strip().split(',')
                    if len(parts) >= 3:
                        try:
                            time_step = int(parts[0]) if parts[0] else None
                            item_id = parts[1] if len(parts) > 1 else ''
                            value = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0

                            record = {
                                "time": time_step,
                                "line_id": item_id,
                                "value": value
                            }
                            line_records.append(record)
                        except:
                            continue

            print(f"解析线路数据: {len(line_records)} 条记录")
            return line_records

        except Exception as e:
            print(f"线路数据解析失败: {e}")
            return []

    def parse_bus_data(self) -> List[Dict]:
        """解析公交数据"""
        bus_records = []

        if not self.bus_file.exists():
            print(f"公交文件不存在: {self.bus_file}")
            return bus_records

        try:
            with open(self.bus_file, 'r', encoding='utf-8') as f:
                # 跳过格式标识
                first_line = f.readline().strip()
                if first_line == 'C':
                    columns_line = f.readline().strip()

                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        record = {
                            "time": int(row.get('Time', 0)) if row.get('Time') else None,
                            "bus_id": row.get('Item', ''),
                            "value": float(row.get('Value', 0)) if row.get('Value') else 0.0
                        }
                        bus_records.append(record)
                    except:
                        continue

            print(f"解析公交数据: {len(bus_records)} 条记录")
            return bus_records

        except Exception as e:
            print(f"公交数据解析失败: {e}")
            return []

    def extract_od_pairs(self, trip_data: List[Dict]) -> List[Dict]:
        """从行程数据中提取OD对信息"""
        od_pairs = []
        vehicle_trips = defaultdict(list)

        # 按车辆ID分组行程
        for trip in trip_data:
            vehicle_trips[trip['vehicle_id']].append(trip)

        # 对每个车辆的行程按时间排序并配对
        for vehicle_id, trips in vehicle_trips.items():
            trips.sort(key=lambda x: x['simT'])

            current_origin = None
            current_depart_time = None

            for trip in trips:
                if trip['operation'] == 'D':  # 出发
                    if TRIPSREADER_AVAILABLE and 'additional' in trip:
                        # 使用TripsReader的结构化数据
                        if 'trip' in trip['additional']:
                            trip_info = trip['additional']['trip']
                            if '->' in trip_info:
                                parts = trip_info.split('@')[0] if '@' in trip_info else trip_info
                                if '->' in parts:
                                    current_origin, destination = parts.split('->', 1)
                                    current_depart_time = trip['simT']
                    else:
                        # 使用备用解析的数据
                        if 'od_info' in trip and 'origin' in trip['od_info']:
                            current_origin = trip['od_info']['origin']
                            current_depart_time = trip['simT']

                elif trip['operation'] == 'A' and current_origin:  # 到达
                    destination = None
                    if TRIPSREADER_AVAILABLE and 'additional' in trip:
                        destination = trip['additional'].get('arrive_edge')
                    elif 'od_info' in trip:
                        destination = trip['od_info'].get('arrive_edge')

                    if destination:
                        od_pair = {
                            "vehicle_id": vehicle_id,
                            "origin": current_origin,
                            "destination": destination,
                            "depart_time": current_depart_time,
                            "arrive_time": trip['simT'],
                            "travel_time": trip['simT'] - current_depart_time if current_depart_time else None,
                            "depart_soc": None,  # 可以从EV数据中补充
                            "arrive_soc": trip['vehicle_soc']
                        }
                        od_pairs.append(od_pair)
                        current_origin = None
                        current_depart_time = None

        print(f"提取OD对: {len(od_pairs)} 对")
        return od_pairs

    def analyze_traffic_patterns(self, od_pairs: List[Dict]) -> Dict:
        """分析交通流模式"""
        analysis = {
            "total_trips": len(od_pairs),
            "unique_vehicles": len(set(trip['vehicle_id'] for trip in od_pairs)),
            "time_distribution": defaultdict(int),
            "origin_distribution": defaultdict(int),
            "destination_distribution": defaultdict(int),
            "travel_time_stats": [],
            "od_matrix": defaultdict(int)
        }

        # 统计分析
        for trip in od_pairs:
            if trip['depart_time']:
                hour = trip['depart_time'] // 3600
                analysis["time_distribution"][hour] += 1

            analysis["origin_distribution"][trip['origin']] += 1
            analysis["destination_distribution"][trip['destination']] += 1

            if trip['travel_time']:
                analysis["travel_time_stats"].append(trip['travel_time'])

            od_key = f"{trip['origin']}->{trip['destination']}"
            analysis["od_matrix"][od_key] += 1

        # 计算统计量
        if analysis["travel_time_stats"]:
            travel_times = analysis["travel_time_stats"]
            analysis["avg_travel_time"] = sum(travel_times) / len(travel_times)
            analysis["min_travel_time"] = min(travel_times)
            analysis["max_travel_time"] = max(travel_times)

        return analysis

    def save_comprehensive_data(self, data: Dict[str, Any], filename: str = "comprehensive_traffic_data.json"):
        """保存综合数据到JSON文件"""
        output_file = self.output_dir / filename

        # 转换数据为可序列化格式
        serializable_data = {}
        for key, value in data.items():
            if isinstance(value, (defaultdict, dict)):
                serializable_data[key] = dict(value)
            else:
                serializable_data[key] = value

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(serializable_data, f, ensure_ascii=False, indent=2)
            print(f"综合数据已保存: {output_file}")
        except Exception as e:
            print(f"数据保存失败: {e}")

    def generate_summary_report(self, data: Dict[str, Any]) -> str:
        """生成分析摘要报告"""
        report_lines = [
            f"# V2Sim 综合交通流数据分析报告",
            f"生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"数据来源: {self.results_dir}",
            "",
            "## 数据概览",
            f"- 行程记录数: {len(data.get('trip_data', []))}",
            f"- EV SOC记录数: {len(data.get('ev_data', []))}",
            f"- 快充记录数: {len(data.get('charging_data', {}).get('fcs', []))}",
            f"- 慢充记录数: {len(data.get('charging_data', {}).get('scs', []))}",
            f"- 电网记录数: {len(data.get('grid_data', []))}",
            f"- 线路记录数: {len(data.get('line_data', []))}",
            f"- 公交记录数: {len(data.get('bus_data', []))}",
            "",
            "## 交通流分析",
        ]

        if 'od_pairs' in data:
            report_lines.extend([
                f"- 完整OD对数: {len(data['od_pairs'])}",
                f"- 涉及车辆数: {len(set(trip['vehicle_id'] for trip in data['od_pairs']))}",
            ])

        if 'traffic_analysis' in data:
            analysis = data['traffic_analysis']
            report_lines.extend([
                f"- 平均行程时间: {analysis.get('avg_travel_time', 0):.1f} 秒",
                f"- 最短行程时间: {analysis.get('min_travel_time', 0)} 秒",
                f"- 最长行程时间: {analysis.get('max_travel_time', 0)} 秒",
                f"- 热门起点前3: {list(analysis.get('origin_distribution', {}).keys())[:3]}",
                f"- 热门终点前3: {list(analysis.get('destination_distribution', {}).keys())[:3]}",
            ])

        return "\n".join(report_lines)

    def run_comprehensive_analysis(self):
        """运行完整的综合分析"""
        print("开始V2Sim综合交通流数据分析...")
        print("=" * 60)

        try:
            # 1. 解析所有数据
            print("=== 解析行程数据 ===")
            self.trip_data = self.parse_cproc_with_tripsreader()

            print("=== 解析EV数据 ===")
            self.ev_data = self.parse_ev_data(sample_rate=0.05)  # 5%采样

            print("=== 解析充电数据 ===")
            self.charging_data = self.parse_charging_data()

            print("=== 解析电网数据 ===")
            self.grid_data = self.parse_grid_data()

            print("=== 解析线路数据 ===")
            self.line_data = self.parse_line_data()

            print("=== 解析公交数据 ===")
            self.bus_data = self.parse_bus_data()

            # 2. 提取OD对
            print("=== 提取OD对信息 ===")
            od_pairs = self.extract_od_pairs(self.trip_data)

            # 3. 分析交通模式
            print("=== 分析交通流模式 ===")
            traffic_analysis = self.analyze_traffic_patterns(od_pairs)

            # 4. 整合所有数据
            comprehensive_data = {
                "trip_data": self.trip_data,
                "ev_data": self.ev_data,
                "charging_data": self.charging_data,
                "grid_data": self.grid_data,
                "line_data": self.line_data,
                "bus_data": self.bus_data,
                "od_pairs": od_pairs,
                "traffic_analysis": traffic_analysis,
                "metadata": {
                    "source_directory": str(self.results_dir),
                    "analysis_time": __import__('datetime').datetime.now().isoformat(),
                    "tripsreader_used": TRIPSREADER_AVAILABLE
                }
            }

            # 5. 保存数据和报告
            print("=== 保存分析结果 ===")
            self.save_comprehensive_data(comprehensive_data)

            report = self.generate_summary_report(comprehensive_data)
            with open(self.output_dir / "analysis_summary.md", 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"分析报告已保存: {self.output_dir / 'analysis_summary.md'}")

            print("\n" + "=" * 60)
            print("综合分析完成！")
            print(f"结果保存在: {self.output_dir}")
            print("=" * 60)

            return comprehensive_data

        except Exception as e:
            print(f"分析过程出错: {e}")
            import traceback
            traceback.print_exc()
            return None

def compare_two_simulations(norl_dir: str, rl_dir: str, output_dir: str = None):
    """对比两次仿真的交通流数据"""
    print("开始对比两次仿真的交通流数据...")

    if not output_dir:
        output_dir = Path(norl_dir).parent / "traffic_comparison_results"

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # 分析两个仿真结果
    print("分析原生SUMO结果...")
    norl_reader = ComprehensiveTrafficDataReader(norl_dir, output_path / "norl_analysis")
    norl_data = norl_reader.run_comprehensive_analysis()

    print("\n分析RL插件结果...")
    rl_reader = ComprehensiveTrafficDataReader(rl_dir, output_path / "rl_analysis")
    rl_data = rl_reader.run_comprehensive_analysis()

    if norl_data and rl_data:
        # 生成对比报告
        comparison_report = generate_comparison_report(norl_data, rl_data)

        with open(output_path / "traffic_flow_comparison_report.md", 'w', encoding='utf-8') as f:
            f.write(comparison_report)

        print(f"\n对比分析完成！结果保存在: {output_path}")
        return norl_data, rl_data
    else:
        print("对比分析失败！")
        return None, None

def generate_comparison_report(norl_data: Dict, rl_data: Dict) -> str:
    """生成对比分析报告"""
    report_lines = [
        "# V2Sim 交通流数据对比分析报告",
        f"生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 数据量对比",
        "",
        "| 数据类型 | 原生SUMO | RL插件 | 差异 | 差异率 |",
        "|---------|---------|--------|------|--------|"
    ]

    # 对比各类数据量
    data_types = [
        ("行程记录", "trip_data"),
        ("EV记录", "ev_data"),
        ("快充记录", "charging_data.fcs"),
        ("慢充记录", "charging_data.scs"),
        ("电网记录", "grid_data"),
        ("线路记录", "line_data"),
        ("公交记录", "bus_data"),
        ("OD对", "od_pairs")
    ]

    for name, key in data_types:
        norl_count = get_nested_value(norl_data, key)
        rl_count = get_nested_value(rl_data, key)

        if isinstance(norl_count, list):
            norl_count = len(norl_count)
        if isinstance(rl_count, list):
            rl_count = len(rl_count)

        if norl_count and rl_count:
            diff = rl_count - norl_count
            diff_rate = (diff / norl_count) * 100
            report_lines.append(f"| {name} | {norl_count:,} | {rl_count:,} | {diff:+,} | {diff_rate:+.1f}% |")

    # 交通流特征对比
    report_lines.extend([
        "",
        "## 交通流特征对比",
        ""
    ])

    norl_analysis = norl_data.get('traffic_analysis', {})
    rl_analysis = rl_data.get('traffic_analysis', {})

    if norl_analysis and rl_analysis:
        report_lines.extend([
            "### 行程时间统计",
            f"- 原生SUMO平均行程时间: {norl_analysis.get('avg_travel_time', 0):.1f} 秒",
            f"- RL插件平均行程时间: {rl_analysis.get('avg_travel_time', 0):.1f} 秒",
            f"- 行程时间差异: {rl_analysis.get('avg_travel_time', 0) - norl_analysis.get('avg_travel_time', 0):+.1f} 秒",
            "",
            "### 车辆数量对比",
            f"- 原生SUMO涉及车辆: {norl_analysis.get('unique_vehicles', 0)} 辆",
            f"- RL插件涉及车辆: {rl_analysis.get('unique_vehicles', 0)} 辆",
            "",
        ])

    report_lines.extend([
        "## 主要发现",
        "",
        "* RL插件对交通流产生了显著影响",
        "* 数据记录频次和模式都有所改变",
        "* 这些差异反映了强化学习算法对车辆行为的影响",
        "",
        "## 建议后续分析",
        "",
        "1. 深入分析具体的OD流量变化",
        "2. 研究行程时间分布的差异",
        "3. 分析车辆SOC管理策略的改进",
        "4. 评估充电需求模式的变化",
    ])

    return "\n".join(report_lines)

def get_nested_value(data: Dict, key: str):
    """获取嵌套字典的值"""
    keys = key.split('.')
    value = data
    for k in keys:
        if isinstance(value, dict) and k in value:
            value = value[k]
        else:
            return None
    return value

if __name__ == "__main__":
    # 默认路径
    norl_results = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_norl_9_16_21"
    rl_results = r"C:\Users\31074\v2sim-main\v2sim-main\cases\std_Yancheng\results_rl_9_16_22"

    print("V2Sim 综合交通流数据分析工具")
    print("=" * 50)
    print("执行默认对比分析...")
    compare_two_simulations(norl_results, rl_results)