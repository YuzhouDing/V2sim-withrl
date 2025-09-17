#!/usr/bin/env python3
"""
基于历史仿真数据的RL预训练脚本
分析已有的traffic.csv数据，从中学习最优驾驶策略
"""

import pandas as pd
import pickle
import numpy as np
from collections import defaultdict
from pathlib import Path
import csv
import gzip

class HistoricalDataPretrainer:
    """基于历史数据的预训练器"""

    def __init__(self, learning_rate=0.15, discount=0.95):
        self.learning_rate = learning_rate
        self.discount = discount

        # Q表
        self.q_table = defaultdict(lambda: [0.0] * 9)
        self.state_action_count = defaultdict(int)

        # 动作定义
        self.actions = [
            {"acc": -2.0, "lane": 0},   # 0: 减速+保持
            {"acc": -1.0, "lane": 0},   # 1: 轻减速+保持
            {"acc":  0.0, "lane": 0},   # 2: 保持速度+保持
            {"acc":  1.0, "lane": 0},   # 3: 轻加速+保持
            {"acc":  2.0, "lane": 0},   # 4: 加速+保持
            {"acc":  0.0, "lane": -1},  # 5: 保持+左变道
            {"acc":  0.0, "lane":  1},  # 6: 保持+右变道
            {"acc": -1.0, "lane": -1},  # 7: 减速+左变道
            {"acc": -1.0, "lane":  1}   # 8: 减速+右变道
        ]

        # 统计
        self.total_samples = 0
        self.good_behaviors = 0

    def get_state_key(self, state_vector):
        """状态离散化"""
        discrete = []
        for value in state_vector:
            if value < 0.2:
                discrete.append(0)
            elif value < 0.4:
                discrete.append(1)
            elif value < 0.6:
                discrete.append(2)
            elif value < 0.8:
                discrete.append(3)
            else:
                discrete.append(4)
        return tuple(discrete)

    def parse_traffic_csv(self, csv_path):
        """解析traffic.csv文件"""
        print(f"🔍 分析历史数据: {csv_path}")

        # 检查文件是否为压缩格式
        if csv_path.suffix == '.gz':
            opener = gzip.open
            mode = 'rt'
        else:
            opener = open
            mode = 'r'

        vehicle_data = defaultdict(list)

        try:
            with opener(csv_path, mode, encoding='utf-8') as f:
                # 跳过可能的'C'行
                first_line = f.readline().strip()
                if first_line == 'C':
                    header_line = f.readline().strip()
                else:
                    header_line = first_line

                # 解析列名
                columns = header_line.split(',')
                print(f"📋 数据列: {columns[:10]}...")  # 只显示前10列

                reader = csv.DictReader(f, fieldnames=columns)

                for i, row in enumerate(reader):
                    if i % 10000 == 0:
                        print(f"  处理第 {i:,} 行...")

                    try:
                        vehicle_id = row.get('vehicle_id', '')
                        if not vehicle_id:
                            continue

                        # 提取关键数据
                        data_point = {
                            'time': float(row.get('time', 0)),
                            'vehicle_id': vehicle_id,
                            'speed': float(row.get('speed', 0)),
                            'soc': float(row.get('soc', 50)) / 100.0,  # 转换为0-1
                            'x': float(row.get('x', 0)),
                            'y': float(row.get('y', 0)),
                            'event': row.get('event', '').strip()
                        }

                        vehicle_data[vehicle_id].append(data_point)

                    except (ValueError, KeyError) as e:
                        continue

                    # 限制处理数量以避免内存问题
                    if i > 50000:  # 处理前5万行
                        break

        except Exception as e:
            print(f"❌ 文件解析错误: {e}")
            return {}

        print(f"✅ 解析完成，获得 {len(vehicle_data)} 辆车的数据")
        return vehicle_data

    def extract_driving_patterns(self, vehicle_data):
        """从历史数据中提取驾驶模式"""
        print("🧠 提取驾驶模式...")

        training_samples = []

        for vehicle_id, trajectory in vehicle_data.items():
            if len(trajectory) < 3:
                continue

            # 按时间排序
            trajectory.sort(key=lambda x: x['time'])

            # 分析轨迹中的状态-动作-奖励序列
            for i in range(len(trajectory) - 2):
                current = trajectory[i]
                next_point = trajectory[i + 1]
                future = trajectory[i + 2]

                try:
                    # 构造状态
                    state = self.construct_state(current, trajectory, i)

                    # 推断动作
                    action_idx = self.infer_action(current, next_point)

                    # 计算奖励
                    reward = self.calculate_historical_reward(current, next_point, future)

                    # 构造下一状态
                    next_state = self.construct_state(next_point, trajectory, i + 1)

                    training_samples.append({
                        'state': state,
                        'action': action_idx,
                        'reward': reward,
                        'next_state': next_state
                    })

                except Exception:
                    continue

        print(f"📊 提取到 {len(training_samples)} 个训练样本")
        return training_samples

    def construct_state(self, data_point, trajectory, index):
        """从数据点构造状态向量"""
        # 基础状态：速度归一化
        speed = min(data_point['speed'] / 20.0, 1.0)

        # SOC状态
        soc = data_point['soc']

        # 模拟前车距离（基于同时间附近车辆）
        leader_dist = 1.0  # 默认无前车
        leader_speed = speed

        # 简单的交通信号状态（基于事件）
        tls_dist = 1.0
        tls_green = 1.0
        if 'signal' in data_point['event'].lower() or 'stop' in data_point['event'].lower():
            tls_dist = 0.2
            tls_green = 0.0

        # 位置归一化（简化）
        position = (data_point['x'] % 1000) / 1000.0

        return [speed, leader_dist, leader_speed, tls_dist, tls_green, position]

    def infer_action(self, current, next_point):
        """从连续两个数据点推断动作"""
        # 计算速度变化
        speed_change = next_point['speed'] - current['speed']

        # 基于速度变化推断动作
        if speed_change > 2.0:
            return 4  # 加速
        elif speed_change > 0.5:
            return 3  # 轻加速
        elif speed_change < -2.0:
            return 0  # 减速
        elif speed_change < -0.5:
            return 1  # 轻减速
        else:
            return 2  # 保持

    def calculate_historical_reward(self, current, next_point, future):
        """基于历史数据计算奖励"""
        reward = 0.0

        # 速度合理性奖励
        speed = next_point['speed']
        if 8.0 <= speed <= 15.0:
            reward += 0.5
        elif speed < 3.0:
            reward -= 0.3

        # 平滑驾驶奖励
        speed_change = abs(next_point['speed'] - current['speed'])
        if speed_change < 1.0:
            reward += 0.2
        elif speed_change > 3.0:
            reward -= 0.3

        # SOC管理奖励
        soc_change = next_point['soc'] - current['soc']
        if soc_change > -0.01:  # SOC没有显著下降
            reward += 0.1

        # 事件相关奖励
        if 'charging' in next_point['event'].lower():
            if current['soc'] < 0.3:  # 低电量时充电
                reward += 0.5
            elif current['soc'] > 0.8:  # 高电量时充电
                reward -= 0.2

        return reward

    def train_from_samples(self, training_samples):
        """使用训练样本更新Q表"""
        print("🎯 开始基于历史数据训练...")

        # 多轮训练以确保收敛
        for epoch in range(5):
            print(f"训练轮次 {epoch + 1}/5")

            # 随机打乱样本
            np.random.shuffle(training_samples)

            epoch_reward = 0.0
            good_actions = 0

            for i, sample in enumerate(training_samples):
                state_key = self.get_state_key(sample['state'])
                next_state_key = self.get_state_key(sample['next_state'])

                # 更新Q值
                old_q = self.q_table[state_key][sample['action']]
                next_max_q = max(self.q_table[next_state_key])
                target = sample['reward'] + self.discount * next_max_q

                self.q_table[state_key][sample['action']] += self.learning_rate * (target - old_q)

                epoch_reward += sample['reward']
                if sample['reward'] > 0:
                    good_actions += 1

                self.total_samples += 1

                # 进度输出
                if (i + 1) % 5000 == 0:
                    print(f"  样本 {i + 1:,}/{len(training_samples):,}")

            avg_reward = epoch_reward / len(training_samples)
            good_ratio = good_actions / len(training_samples)

            print(f"  轮次 {epoch + 1} 完成:")
            print(f"    平均奖励: {avg_reward:.3f}")
            print(f"    正奖励比例: {good_ratio:.1%}")
            print(f"    Q表大小: {len(self.q_table)}")

        print(f"✅ 历史数据训练完成！")

    def save_model(self, filepath):
        """保存模型"""
        model_data = {
            'q_table': dict(self.q_table),
            'epsilon': 0.1,  # 预训练后设置较低探索率
            'total_reward': sum(sum(q_values) for q_values in self.q_table.values()),
            'total_samples': self.total_samples,
            'training_method': 'historical_data'
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"💾 模型已保存: {filepath}")

def main():
    """主函数"""
    print("📚 基于历史数据的RL预训练系统")
    print("=" * 50)

    # 查找历史数据文件
    possible_paths = [
        Path("results_norl_9_16_21/traffic.csv"),
        Path("results_rl_9_16_22/traffic.csv"),
        Path("comprehensive_traffic_results/traffic.csv"),
        Path("traffic_flow_results/traffic.csv")
    ]

    csv_file = None
    for path in possible_paths:
        if path.exists():
            csv_file = path
            break

    if not csv_file:
        print("❌ 未找到历史数据文件！")
        print("请确保以下文件之一存在:")
        for path in possible_paths:
            print(f"  - {path}")
        return

    print(f"📁 找到数据文件: {csv_file}")

    # 创建预训练器
    trainer = HistoricalDataPretrainer()

    try:
        # 解析历史数据
        vehicle_data = trainer.parse_traffic_csv(csv_file)

        if not vehicle_data:
            print("❌ 无法解析历史数据，退出")
            return

        # 提取驾驶模式
        training_samples = trainer.extract_driving_patterns(vehicle_data)

        if not training_samples:
            print("❌ 无法提取有效的驾驶模式，退出")
            return

        # 训练模型
        trainer.train_from_samples(training_samples)

        # 保存模型
        save_path = Path("rl_clean_historical.pkl")
        trainer.save_model(save_path)

        print(f"\n🎉 历史数据预训练完成！")
        print(f"📊 处理样本: {len(training_samples):,}")
        print(f"🧠 Q表条目: {len(trainer.q_table):,}")
        print(f"📁 模型文件: {save_path.absolute()}")
        print(f"🔄 请将此文件复制到V2Sim工作目录，并重命名为 'rl_clean.pkl'")

    except Exception as e:
        print(f"❌ 训练过程出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()