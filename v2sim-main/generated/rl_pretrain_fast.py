#!/usr/bin/env python3
"""
RL插件快速预训练脚本
通过模拟场景快速训练Q表，无需完整SUMO仿真
"""

import pickle
import random
import numpy as np
from collections import defaultdict
from pathlib import Path

class QLearningPretrainer:
    """Q学习预训练器"""

    def __init__(self, learning_rate=0.2, discount=0.95, epsilon=1.0):
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995

        # Q表
        self.q_table = defaultdict(lambda: [0.0] * 9)
        self.visit_count = defaultdict(int)

        # 动作定义（与原插件保持一致）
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
        self.total_reward = 0.0
        self.episode_count = 0

    def get_state_key(self, state_vector):
        """将状态向量转换为离散的状态键"""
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

    def generate_training_scenario(self):
        """生成训练场景"""
        scenarios = [
            # 场景1: 正常跟车
            {
                "speed": random.uniform(0.3, 0.8),      # 正常速度
                "leader_dist": random.uniform(0.4, 1.0), # 安全距离
                "leader_speed": random.uniform(0.3, 0.8),
                "tls_dist": random.uniform(0.5, 1.0),   # 远离信号灯
                "tls_green": 1.0,                       # 绿灯
                "position": random.uniform(0.0, 1.0)
            },
            # 场景2: 紧急制动
            {
                "speed": random.uniform(0.5, 1.0),      # 较高速度
                "leader_dist": random.uniform(0.0, 0.2), # 很近距离
                "leader_speed": random.uniform(0.0, 0.3), # 前车慢
                "tls_dist": random.uniform(0.5, 1.0),
                "tls_green": 1.0,
                "position": random.uniform(0.0, 1.0)
            },
            # 场景3: 红灯停车
            {
                "speed": random.uniform(0.3, 0.8),
                "leader_dist": random.uniform(0.5, 1.0),
                "leader_speed": random.uniform(0.3, 0.8),
                "tls_dist": random.uniform(0.0, 0.3),   # 接近信号灯
                "tls_green": 0.0,                       # 红灯
                "position": random.uniform(0.0, 1.0)
            },
            # 场景4: 自由行驶
            {
                "speed": random.uniform(0.2, 0.6),
                "leader_dist": 1.0,                     # 无前车
                "leader_speed": random.uniform(0.5, 1.0),
                "tls_dist": random.uniform(0.5, 1.0),
                "tls_green": 1.0,
                "position": random.uniform(0.0, 1.0)
            },
            # 场景5: 低速拥堵
            {
                "speed": random.uniform(0.0, 0.3),      # 低速
                "leader_dist": random.uniform(0.2, 0.5), # 较近距离
                "leader_speed": random.uniform(0.0, 0.3), # 前车也慢
                "tls_dist": random.uniform(0.3, 1.0),
                "tls_green": random.choice([0.0, 1.0]),
                "position": random.uniform(0.0, 1.0)
            }
        ]

        # 随机选择场景并添加噪声
        scenario = random.choice(scenarios)
        state = [
            scenario["speed"],
            scenario["leader_dist"],
            scenario["leader_speed"],
            scenario["tls_dist"],
            scenario["tls_green"],
            scenario["position"]
        ]

        # 添加少量噪声
        noise = np.random.normal(0, 0.05, 6)
        state = [max(0, min(1, s + n)) for s, n in zip(state, noise)]

        return state

    def calculate_reward(self, prev_state, action, curr_state):
        """计算奖励（与原插件保持一致）"""
        reward = 0.0

        # 速度奖励
        speed = curr_state[0] * 20.0
        if 8.0 <= speed <= 15.0:
            reward += 0.5
        elif speed < 3.0:
            reward -= 0.3

        # 安全奖励
        leader_dist = curr_state[1] * 50.0
        if leader_dist > 20.0:
            reward += 0.2
        elif leader_dist < 5.0:
            reward -= 1.0

        # 效率奖励
        if speed > 0:
            reward += 0.1

        # 平滑驾驶奖励
        acc = action["acc"]
        if abs(acc) < 0.5:
            reward += 0.1
        elif abs(acc) > 1.5:
            reward -= 0.2

        # 交通规则奖励
        tls_dist = curr_state[3] * 100.0
        is_green = curr_state[4] > 0.5
        if not is_green and tls_dist < 20.0 and speed > 5.0:
            reward -= 0.5

        return reward

    def simulate_action_effect(self, state, action):
        """模拟动作效果"""
        new_state = state.copy()

        # 速度变化
        current_speed = state[0]
        acc = action["acc"]
        new_speed = max(0.0, min(1.0, current_speed + acc * 0.05))  # 归一化加速度
        new_state[0] = new_speed

        # 距离变化（简化模拟）
        if state[1] < 1.0:  # 有前车
            # 根据速度差调整跟车距离
            speed_diff = new_state[0] - state[2]  # 与前车速度差
            distance_change = speed_diff * 0.1
            new_state[1] = max(0.0, min(1.0, state[1] + distance_change))

        # 信号灯距离变化
        if new_speed > 0:
            new_state[3] = max(0.0, state[3] - new_speed * 0.05)

        # 位置变化
        new_state[5] = min(1.0, state[5] + new_speed * 0.01)

        return new_state

    def select_action(self, state):
        """选择动作"""
        state_key = self.get_state_key(state)
        self.visit_count[state_key] += 1

        if random.random() < self.epsilon:
            # 探索
            action_idx = random.randrange(9)
        else:
            # 利用
            q_values = self.q_table[state_key]
            max_q = max(q_values)
            best_actions = [i for i, q in enumerate(q_values) if q == max_q]
            action_idx = random.choice(best_actions)

        return action_idx, self.actions[action_idx]

    def update_q(self, state, action_idx, reward, next_state):
        """更新Q值"""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)

        old_q = self.q_table[state_key][action_idx]
        next_max_q = max(self.q_table[next_state_key])
        target = reward + self.discount * next_max_q

        self.q_table[state_key][action_idx] += self.learning_rate * (target - old_q)

        # 更新探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.total_reward += reward

    def train_episode(self, max_steps=100):
        """训练一个episode"""
        state = self.generate_training_scenario()
        episode_reward = 0.0

        for step in range(max_steps):
            # 选择动作
            action_idx, action = self.select_action(state)

            # 模拟执行
            next_state = self.simulate_action_effect(state, action)

            # 计算奖励
            reward = self.calculate_reward(state, action, next_state)
            episode_reward += reward

            # 更新Q表
            self.update_q(state, action_idx, reward, next_state)

            # 更新状态
            state = next_state

            # 终止条件
            if random.random() < 0.1:  # 10%概率随机终止
                break

        self.episode_count += 1
        return episode_reward

    def train(self, num_episodes=10000, save_interval=1000, save_path="rl_pretrained.pkl"):
        """执行预训练"""
        print(f"开始预训练，目标episodes: {num_episodes}")
        print(f"保存路径: {save_path}")

        best_reward = float('-inf')
        recent_rewards = []

        for episode in range(num_episodes):
            episode_reward = self.train_episode()
            recent_rewards.append(episode_reward)

            # 保持最近100个episode的奖励记录
            if len(recent_rewards) > 100:
                recent_rewards.pop(0)

            # 定期输出进度
            if (episode + 1) % save_interval == 0:
                avg_reward = np.mean(recent_rewards)
                print(f"Episode {episode + 1}/{num_episodes}")
                print(f"  平均奖励: {avg_reward:.3f}")
                print(f"  累积奖励: {self.total_reward:.3f}")
                print(f"  探索率: {self.epsilon:.3f}")
                print(f"  Q表大小: {len(self.q_table)}")
                print(f"  访问状态数: {sum(self.visit_count.values())}")

                # 保存中间结果
                if avg_reward > best_reward:
                    best_reward = avg_reward
                    self.save_model(save_path)
                    print(f"  💾 保存最佳模型 (奖励: {best_reward:.3f})")
                print("-" * 50)

        # 最终保存
        self.save_model(save_path)
        print(f"\n🎉 预训练完成！")
        print(f"📊 总episodes: {num_episodes}")
        print(f"📈 最终奖励: {np.mean(recent_rewards[-50:]):.3f}")
        print(f"🧠 Q表大小: {len(self.q_table)}")
        print(f"💾 模型已保存: {save_path}")

    def save_model(self, filepath):
        """保存模型"""
        model_data = {
            'q_table': dict(self.q_table),
            'epsilon': self.epsilon,
            'total_reward': self.total_reward,
            'episode_count': self.episode_count,
            'visit_count': dict(self.visit_count)
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

def main():
    """主函数"""
    print("🚀 RL插件预训练系统")
    print("=" * 50)

    # 创建预训练器
    trainer = QLearningPretrainer(
        learning_rate=0.2,    # 较高学习率，快速学习
        discount=0.95,        # 与原插件一致
        epsilon=1.0          # 从100%探索开始
    )

    # 设置保存路径
    save_path = Path("rl_clean_pretrained.pkl")

    # 选择训练强度
    print("选择训练强度:")
    print("1. 快速训练 (5,000 episodes, ~2分钟)")
    print("2. 标准训练 (20,000 episodes, ~5分钟)")
    print("3. 深度训练 (50,000 episodes, ~10分钟)")
    print("4. 专业训练 (100,000 episodes, ~20分钟)")

    try:
        choice = input("请选择 (1-4): ").strip()

        if choice == "1":
            episodes = 5000
        elif choice == "2":
            episodes = 20000
        elif choice == "3":
            episodes = 50000
        elif choice == "4":
            episodes = 100000
        else:
            print("使用默认设置: 标准训练")
            episodes = 20000

    except KeyboardInterrupt:
        print("\n使用默认设置: 标准训练")
        episodes = 20000

    print(f"\n开始 {episodes:,} episodes 预训练...")

    # 执行训练
    try:
        trainer.train(
            num_episodes=episodes,
            save_interval=max(1000, episodes // 20),
            save_path=save_path
        )

        print(f"\n✅ 预训练成功完成！")
        print(f"📁 模型文件: {save_path.absolute()}")
        print(f"🔄 请将此文件复制到V2Sim工作目录，并重命名为 'rl_clean.pkl'")
        print(f"🎯 下次仿真时将使用预训练的智能模型！")

    except KeyboardInterrupt:
        print(f"\n⏹️  训练被中断")
        print(f"💾 保存当前进度...")
        trainer.save_model(save_path)
        print(f"✅ 部分训练结果已保存")

if __name__ == "__main__":
    main()