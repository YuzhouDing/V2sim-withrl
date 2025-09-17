#!/usr/bin/env python3
"""
基于专家知识的RL预训练脚本
使用交通工程学的最佳实践预训练Q表
"""

import pickle
import numpy as np
from collections import defaultdict
from pathlib import Path

class ExpertKnowledgePretrainer:
    """基于专家知识的预训练器"""

    def __init__(self):
        # Q表
        self.q_table = defaultdict(lambda: [0.0] * 9)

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

        # 专家知识规则
        self.expert_rules = self.define_expert_rules()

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

    def define_expert_rules(self):
        """定义专家知识规则"""
        return [
            # 规则1: 红灯前减速停车
            {
                'name': '红灯停车',
                'condition': lambda s: s[3] < 0.3 and s[4] < 0.5,  # 接近红灯
                'preferred_actions': [0, 1],  # 减速动作
                'forbidden_actions': [3, 4],  # 禁止加速
                'q_bonus': 2.0
            },

            # 规则2: 跟车距离过近时减速
            {
                'name': '安全跟车',
                'condition': lambda s: s[1] < 0.3,  # 跟车距离过近
                'preferred_actions': [0, 1, 2],  # 减速或保持
                'forbidden_actions': [3, 4],  # 禁止加速
                'q_bonus': 1.5
            },

            # 规则3: 绿灯且无障碍时保持合理速度
            {
                'name': '绿灯通行',
                'condition': lambda s: s[3] > 0.5 and s[4] > 0.5 and s[1] > 0.6,
                'preferred_actions': [2, 3],  # 保持或轻加速
                'forbidden_actions': [],
                'q_bonus': 1.0
            },

            # 规则4: 低速时适当加速
            {
                'name': '低速加速',
                'condition': lambda s: s[0] < 0.3 and s[1] > 0.5 and s[4] > 0.5,
                'preferred_actions': [3, 4],  # 加速动作
                'forbidden_actions': [0],  # 禁止进一步减速
                'q_bonus': 1.2
            },

            # 规则5: 高速时保持或轻微减速
            {
                'name': '高速控制',
                'condition': lambda s: s[0] > 0.8,
                'preferred_actions': [1, 2],  # 轻减速或保持
                'forbidden_actions': [4],  # 禁止继续加速
                'q_bonus': 1.0
            },

            # 规则6: 前车慢速时减速
            {
                'name': '前车慢速适应',
                'condition': lambda s: s[2] < 0.4 and s[1] < 0.6,
                'preferred_actions': [0, 1],  # 减速适应
                'forbidden_actions': [3, 4],  # 禁止加速
                'q_bonus': 1.5
            },

            # 规则7: 自由行驶时保持经济速度
            {
                'name': '经济行驶',
                'condition': lambda s: s[1] > 0.8 and s[4] > 0.5,
                'preferred_actions': [2, 3],  # 保持适中速度
                'forbidden_actions': [],
                'q_bonus': 0.8
            },

            # 规则8: 能量管理（避免急加速）
            {
                'name': '节能驾驶',
                'condition': lambda s: True,  # 适用于所有情况
                'preferred_actions': [1, 2, 3],  # 平稳动作
                'forbidden_actions': [],
                'q_bonus': 0.5,
                'q_penalty': -0.3,  # 对急加速/急减速的惩罚
                'penalty_actions': [0, 4]  # 急加速和急减速
            }
        ]

    def generate_state_space(self):
        """生成完整的状态空间"""
        states = []

        # 6维状态空间，每维5个离散值
        for speed in range(5):
            for leader_dist in range(5):
                for leader_speed in range(5):
                    for tls_dist in range(5):
                        for tls_green in range(2):  # 0或1
                            for position in range(5):
                                state = (speed, leader_dist, leader_speed, tls_dist, tls_green, position)
                                states.append(state)

        return states

    def apply_expert_knowledge(self):
        """应用专家知识到Q表"""
        print("🧠 应用专家知识到Q表...")

        states = self.generate_state_space()
        print(f"📊 生成状态空间: {len(states):,} 个状态")

        rule_applications = {rule['name']: 0 for rule in self.expert_rules}

        for state_key in states:
            # 将离散状态转换为连续值用于规则判断
            continuous_state = [
                state_key[0] / 4.0,  # speed: 0-1
                state_key[1] / 4.0,  # leader_dist: 0-1
                state_key[2] / 4.0,  # leader_speed: 0-1
                state_key[3] / 4.0,  # tls_dist: 0-1
                state_key[4],        # tls_green: 0 or 1
                state_key[5] / 4.0   # position: 0-1
            ]

            # 初始化Q值
            if state_key not in self.q_table:
                self.q_table[state_key] = [0.0] * 9

            # 应用每个专家规则
            for rule in self.expert_rules:
                if rule['condition'](continuous_state):
                    rule_applications[rule['name']] += 1

                    # 奖励偏好动作
                    for action_idx in rule['preferred_actions']:
                        self.q_table[state_key][action_idx] += rule['q_bonus']

                    # 惩罚禁止动作
                    for action_idx in rule['forbidden_actions']:
                        self.q_table[state_key][action_idx] -= 1.0

                    # 特殊惩罚（如节能规则）
                    if 'penalty_actions' in rule and 'q_penalty' in rule:
                        for action_idx in rule['penalty_actions']:
                            self.q_table[state_key][action_idx] += rule['q_penalty']

        # 输出规则应用统计
        print("📋 专家规则应用统计:")
        for rule_name, count in rule_applications.items():
            percentage = count / len(states) * 100
            print(f"  {rule_name}: {count:,} 次 ({percentage:.1f}%)")

        # 归一化Q值
        self.normalize_q_values()

        print(f"✅ 专家知识应用完成！Q表条目: {len(self.q_table):,}")

    def normalize_q_values(self):
        """归一化Q值到合理范围"""
        all_q_values = []
        for q_values in self.q_table.values():
            all_q_values.extend(q_values)

        if not all_q_values:
            return

        # 计算统计信息
        mean_q = np.mean(all_q_values)
        std_q = np.std(all_q_values)
        min_q = np.min(all_q_values)
        max_q = np.max(all_q_values)

        print(f"📊 Q值统计: 均值={mean_q:.3f}, 标准差={std_q:.3f}, 范围=[{min_q:.3f}, {max_q:.3f}]")

        # 轻微归一化，保持相对关系
        if std_q > 0:
            scale_factor = 2.0 / std_q  # 将标准差缩放到2
            for state_key in self.q_table:
                for i in range(9):
                    # 中心化并缩放
                    self.q_table[state_key][i] = (self.q_table[state_key][i] - mean_q) * scale_factor

        print("✅ Q值归一化完成")

    def add_exploration_noise(self, noise_level=0.1):
        """添加探索噪声，避免过于确定性"""
        print(f"🎲 添加探索噪声 (水平: {noise_level})")

        for state_key in self.q_table:
            for i in range(9):
                noise = np.random.normal(0, noise_level)
                self.q_table[state_key][i] += noise

        print("✅ 探索噪声添加完成")

    def validate_expert_knowledge(self):
        """验证专家知识的合理性"""
        print("🔍 验证专家知识...")

        test_scenarios = [
            # 测试场景1: 红灯前高速行驶
            {
                'name': '红灯前高速',
                'state': [0.8, 0.8, 0.6, 0.2, 0.0, 0.5],  # 高速、接近红灯
                'expected_best': [0, 1],  # 应该减速
                'expected_worst': [3, 4]   # 不应该加速
            },

            # 测试场景2: 跟车过近
            {
                'name': '跟车过近',
                'state': [0.6, 0.1, 0.3, 0.8, 1.0, 0.3],  # 跟车距离很近
                'expected_best': [0, 1],  # 应该减速
                'expected_worst': [3, 4]   # 不应该加速
            },

            # 测试场景3: 绿灯自由行驶
            {
                'name': '绿灯自由行驶',
                'state': [0.4, 0.9, 0.7, 0.8, 1.0, 0.4],  # 无障碍绿灯
                'expected_best': [2, 3],  # 保持或轻加速
                'expected_worst': [0]      # 不应该减速
            }
        ]

        validation_passed = 0

        for scenario in test_scenarios:
            state_key = self.get_state_key(scenario['state'])
            q_values = self.q_table[state_key]

            # 找到最高和最低Q值的动作
            best_action = np.argmax(q_values)
            worst_action = np.argmin(q_values)

            # 检查是否符合期望
            best_match = best_action in scenario['expected_best']
            worst_match = worst_action in scenario['expected_worst']

            print(f"  {scenario['name']}:")
            print(f"    最优动作: {best_action} ({'✅' if best_match else '❌'})")
            print(f"    最差动作: {worst_action} ({'✅' if worst_match else '❌'})")
            print(f"    Q值分布: {[f'{q:.2f}' for q in q_values]}")

            if best_match and worst_match:
                validation_passed += 1

        success_rate = validation_passed / len(test_scenarios)
        print(f"\n📊 验证结果: {validation_passed}/{len(test_scenarios)} 通过 ({success_rate:.1%})")

        if success_rate >= 0.8:
            print("✅ 专家知识验证通过！")
        else:
            print("⚠️  专家知识可能需要调整")

        return success_rate >= 0.8

    def save_model(self, filepath):
        """保存模型"""
        model_data = {
            'q_table': dict(self.q_table),
            'epsilon': 0.05,  # 预训练后设置很低的探索率
            'total_reward': 0.0,
            'action_count': 0,
            'training_method': 'expert_knowledge',
            'expert_rules_count': len(self.expert_rules)
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"💾 专家模型已保存: {filepath}")

def main():
    """主函数"""
    print("🎓 基于专家知识的RL预训练系统")
    print("=" * 50)

    # 创建预训练器
    trainer = ExpertKnowledgePretrainer()

    print("📚 专家知识规则:")
    for i, rule in enumerate(trainer.expert_rules, 1):
        print(f"  {i}. {rule['name']}")

    try:
        # 应用专家知识
        trainer.apply_expert_knowledge()

        # 添加少量探索噪声
        trainer.add_exploration_noise(noise_level=0.05)

        # 验证专家知识
        validation_success = trainer.validate_expert_knowledge()

        # 保存模型
        save_path = Path("rl_clean_expert.pkl")
        trainer.save_model(save_path)

        print(f"\n🎉 专家知识预训练完成！")
        print(f"🧠 规则数量: {len(trainer.expert_rules)}")
        print(f"📊 Q表大小: {len(trainer.q_table):,}")
        print(f"✅ 验证状态: {'通过' if validation_success else '需要改进'}")
        print(f"📁 模型文件: {save_path.absolute()}")
        print(f"\n🔄 使用说明:")
        print(f"  1. 将文件复制到V2Sim工作目录")
        print(f"  2. 重命名为 'rl_clean.pkl'")
        print(f"  3. 启动仿真享受专家级驾驶！")

    except Exception as e:
        print(f"❌ 预训练过程出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()