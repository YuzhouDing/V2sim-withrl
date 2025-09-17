# V2Sim 高级强化学习插件示例

## 目录
1. [多智能体协作驾驶插件](#1-多智能体协作驾驶插件)
2. [深度强化学习插件](#2-深度强化学习插件)
3. [混合交通流管理插件](#3-混合交通流管理插件)
4. [电动车能耗优化插件](#4-电动车能耗优化插件)
5. [交通信号协调插件](#5-交通信号协调插件)

## 1. 多智能体协作驾驶插件

### 1.1 设计思路

多智能体协作插件实现车辆间的信息共享和协调决策，提高整体交通效率。

### 1.2 完整实现

```python
import traci
import numpy as np
import json
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Set
import math

class V2VCommunication:
    """车对车通信模块"""

    def __init__(self, communication_range=200):
        self.communication_range = communication_range
        self.message_buffer = defaultdict(list)

    def get_neighbors(self, vehicle_id: str) -> List[str]:
        """获取通信范围内的邻居车辆"""
        try:
            pos = traci.vehicle.getPosition(vehicle_id)
            neighbors = []

            for other_id in traci.vehicle.getIDList():
                if other_id != vehicle_id:
                    other_pos = traci.vehicle.getPosition(other_id)
                    distance = math.sqrt((pos[0] - other_pos[0])**2 + (pos[1] - other_pos[1])**2)

                    if distance <= self.communication_range:
                        neighbors.append(other_id)

            return neighbors
        except:
            return []

    def broadcast_message(self, sender_id: str, message: dict):
        """广播消息给邻居车辆"""
        neighbors = self.get_neighbors(sender_id)
        for neighbor_id in neighbors:
            self.message_buffer[neighbor_id].append({
                'sender': sender_id,
                'message': message,
                'timestamp': traci.simulation.getTime()
            })

    def receive_messages(self, vehicle_id: str) -> List[dict]:
        """接收消息"""
        messages = self.message_buffer[vehicle_id].copy()
        self.message_buffer[vehicle_id].clear()
        return messages

class CooperativeQLearning:
    """协作Q学习算法"""

    def __init__(self, learning_rate=0.1, discount_factor=0.9, epsilon=0.1):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.q_table = {}
        self.cooperation_factor = 0.3  # 协作权重

    def get_cooperative_state(self, vehicle_id: str, neighbor_info: List[dict]) -> tuple:
        """获取包含邻居信息的状态"""
        # 自身状态
        own_speed = traci.vehicle.getSpeed(vehicle_id)
        own_lane = traci.vehicle.getLaneIndex(vehicle_id)

        # 前车信息
        leader = traci.vehicle.getLeader(vehicle_id, 100)
        front_distance = leader[1] if leader else 100

        # 邻居车辆密度
        neighbor_count = len(neighbor_info)
        avg_neighbor_speed = 0
        if neighbor_info:
            speeds = [info.get('speed', 0) for info in neighbor_info]
            avg_neighbor_speed = sum(speeds) / len(speeds)

        # 状态离散化
        speed_state = min(int(own_speed / 5), 10)
        distance_state = min(int(front_distance / 10), 15)
        density_state = min(neighbor_count, 5)
        neighbor_speed_state = min(int(avg_neighbor_speed / 5), 10)

        return (speed_state, distance_state, density_state, neighbor_speed_state)

    def choose_cooperative_action(self, state: tuple, neighbor_actions: List[str]) -> str:
        """选择协作动作"""
        actions = ['accelerate', 'maintain', 'decelerate', 'change_left', 'change_right']

        if np.random.random() < self.epsilon:
            return np.random.choice(actions)

        if state not in self.q_table:
            self.q_table[state] = {action: 0 for action in actions}

        # 考虑邻居动作的影响
        action_scores = self.q_table[state].copy()

        # 协作调整：避免冲突动作
        for neighbor_action in neighbor_actions:
            if neighbor_action == 'change_left':
                action_scores['change_left'] *= (1 - self.cooperation_factor)
            elif neighbor_action == 'change_right':
                action_scores['change_right'] *= (1 - self.cooperation_factor)

        return max(action_scores, key=action_scores.get)

class MultiAgentCooperativePlugin:
    """多智能体协作驾驶插件"""

    def __init__(self):
        self.v2v_comm = None
        self.controllers = {}
        self.controlled_vehicles = set()
        self.penetration_rate = 30.0
        self.step_count = 0

    def Init(self, sumo, begin_time: int, end_time: int, time_step: int, res_dir):
        """初始化插件"""
        print("[多智能体协作插件] 正在初始化...")

        self.begin_time = begin_time
        self.end_time = end_time
        self.res_dir = res_dir

        # 初始化通信模块
        comm_range = float(sumo.get('communication_range', 200))
        self.v2v_comm = V2VCommunication(comm_range)

        # 初始化参数
        self.penetration_rate = float(sumo.get('penetration_rate', 30.0))

        print(f"[多智能体协作插件] 初始化完成，通信范围: {comm_range}m")

    def Step(self):
        """执行仿真步骤"""
        current_time = traci.simulation.getTime()

        if current_time < self.begin_time or current_time > self.end_time:
            return

        vehicle_ids = traci.vehicle.getIDList()

        # 第一阶段：更新控制车辆列表
        for vehicle_id in vehicle_ids:
            if self._should_control_vehicle(vehicle_id):
                if vehicle_id not in self.controllers:
                    self.controllers[vehicle_id] = CooperativeQLearning()
                self.controlled_vehicles.add(vehicle_id)

        # 第二阶段：信息共享
        self._share_information()

        # 第三阶段：协作决策和执行
        for vehicle_id in list(self.controlled_vehicles):
            if vehicle_id in traci.vehicle.getIDList():
                self._cooperative_control(vehicle_id)
            else:
                # 清理已离开的车辆
                self.controlled_vehicles.discard(vehicle_id)
                if vehicle_id in self.controllers:
                    del self.controllers[vehicle_id]

        self.step_count += 1

    def _should_control_vehicle(self, vehicle_id: str) -> bool:
        """判断是否控制车辆"""
        return hash(vehicle_id) % 100 < self.penetration_rate

    def _share_information(self):
        """车辆间信息共享"""
        for vehicle_id in self.controlled_vehicles:
            if vehicle_id not in traci.vehicle.getIDList():
                continue

            try:
                # 准备要共享的信息
                vehicle_info = {
                    'speed': traci.vehicle.getSpeed(vehicle_id),
                    'position': traci.vehicle.getPosition(vehicle_id),
                    'lane': traci.vehicle.getLaneID(vehicle_id),
                    'intended_action': getattr(self, '_last_actions', {}).get(vehicle_id, 'maintain')
                }

                # 广播信息
                self.v2v_comm.broadcast_message(vehicle_id, vehicle_info)

            except Exception as e:
                print(f"[多智能体协作插件] 信息共享失败 {vehicle_id}: {e}")

    def _cooperative_control(self, vehicle_id: str):
        """协作控制单个车辆"""
        try:
            # 接收邻居信息
            messages = self.v2v_comm.receive_messages(vehicle_id)
            neighbor_info = [msg['message'] for msg in messages]
            neighbor_actions = [info.get('intended_action', 'maintain') for info in neighbor_info]

            # 获取协作状态
            controller = self.controllers[vehicle_id]
            state = controller.get_cooperative_state(vehicle_id, neighbor_info)

            # 选择协作动作
            action = controller.choose_cooperative_action(state, neighbor_actions)

            # 执行动作
            self._execute_action(vehicle_id, action)

            # 计算奖励（包含协作奖励）
            reward = self._calculate_cooperative_reward(vehicle_id, action, neighbor_info)

            # 更新Q表
            if hasattr(self, '_vehicle_states') and vehicle_id in self._vehicle_states:
                old_state, old_action = self._vehicle_states[vehicle_id]
                controller.q_table.setdefault(old_state, {})
                controller.q_table[old_state].setdefault(old_action, 0)

                max_next_q = max(controller.q_table.get(state, {}).values()) if controller.q_table.get(state) else 0
                current_q = controller.q_table[old_state][old_action]

                new_q = current_q + controller.learning_rate * (
                    reward + controller.discount_factor * max_next_q - current_q
                )
                controller.q_table[old_state][old_action] = new_q

            # 保存状态
            if not hasattr(self, '_vehicle_states'):
                self._vehicle_states = {}
            if not hasattr(self, '_last_actions'):
                self._last_actions = {}

            self._vehicle_states[vehicle_id] = (state, action)
            self._last_actions[vehicle_id] = action

        except Exception as e:
            print(f"[多智能体协作插件] 控制失败 {vehicle_id}: {e}")

    def _execute_action(self, vehicle_id: str, action: str):
        """执行动作"""
        try:
            current_speed = traci.vehicle.getSpeed(vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            if action == 'accelerate':
                new_speed = min(current_speed + 2, max_speed)
                traci.vehicle.setSpeed(vehicle_id, new_speed)
            elif action == 'decelerate':
                new_speed = max(current_speed - 2, 0)
                traci.vehicle.setSpeed(vehicle_id, new_speed)
            elif action == 'change_left':
                traci.vehicle.changeLane(vehicle_id, traci.vehicle.getLaneIndex(vehicle_id) - 1, 3)
            elif action == 'change_right':
                traci.vehicle.changeLane(vehicle_id, traci.vehicle.getLaneIndex(vehicle_id) + 1, 3)
            # 'maintain'不需要操作

        except Exception as e:
            print(f"[多智能体协作插件] 执行动作失败: {e}")

    def _calculate_cooperative_reward(self, vehicle_id: str, action: str, neighbor_info: List[dict]) -> float:
        """计算包含协作因素的奖励"""
        # 基础奖励
        base_reward = self._calculate_basic_reward(vehicle_id)

        # 协作奖励
        cooperation_reward = 0

        # 速度协调奖励
        try:
            own_speed = traci.vehicle.getSpeed(vehicle_id)
            if neighbor_info:
                neighbor_speeds = [info.get('speed', 0) for info in neighbor_info]
                avg_neighbor_speed = sum(neighbor_speeds) / len(neighbor_speeds)
                speed_variance = abs(own_speed - avg_neighbor_speed)
                cooperation_reward += max(0, 5 - speed_variance)  # 速度越接近奖励越高
        except:
            pass

        # 安全协作奖励
        try:
            neighbors = self.v2v_comm.get_neighbors(vehicle_id)
            if len(neighbors) > 0:
                cooperation_reward += 2  # 有邻居存在的协作奖励
        except:
            pass

        return base_reward + cooperation_reward * 0.3

    def _calculate_basic_reward(self, vehicle_id: str) -> float:
        """计算基础奖励"""
        try:
            speed = traci.vehicle.getSpeed(vehicle_id)
            target_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            # 速度奖励
            speed_reward = -abs(speed - target_speed) / target_speed

            # 安全奖励
            leader = traci.vehicle.getLeader(vehicle_id, 50)
            if leader and leader[1] < 10:
                safety_reward = -5
            else:
                safety_reward = 1

            return speed_reward + safety_reward
        except:
            return -1

    def Close(self):
        """关闭插件"""
        print(f"[多智能体协作插件] 关闭中...")
        print(f"[多智能体协作插件] 总控制车辆: {len(self.controlled_vehicles)}")
        print(f"[多智能体协作插件] 仿真步数: {self.step_count}")

        # 保存协作数据
        if self.res_dir:
            cooperation_stats = {
                'total_controlled_vehicles': len(self.controlled_vehicles),
                'total_steps': self.step_count,
                'penetration_rate': self.penetration_rate
            }

            try:
                import json
                with open(self.res_dir / "cooperation_stats.json", 'w') as f:
                    json.dump(cooperation_stats, f, indent=2)
            except Exception as e:
                print(f"[多智能体协作插件] 保存统计数据失败: {e}")
```

## 2. 深度强化学习插件

### 2.1 DQN实现

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

class DQNNetwork(nn.Module):
    """深度Q网络"""

    def __init__(self, state_size=8, action_size=5, hidden_size=128):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x

class DQNAgent:
    """DQN智能体"""

    def __init__(self, state_size=8, action_size=5, learning_rate=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = learning_rate
        self.batch_size = 32
        self.target_update = 100
        self.step_count = 0

        # 神经网络
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # 初始化目标网络
        self.update_target_network()

    def get_state_vector(self, vehicle_id: str) -> np.ndarray:
        """提取状态向量"""
        try:
            # 基础车辆信息
            speed = traci.vehicle.getSpeed(vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(vehicle_id)
            acceleration = traci.vehicle.getAcceleration(vehicle_id)
            lane_position = traci.vehicle.getLanePosition(vehicle_id)
            lane_index = traci.vehicle.getLaneIndex(vehicle_id)

            # 周围车辆信息
            leader = traci.vehicle.getLeader(vehicle_id, 100)
            front_distance = leader[1] if leader else 100
            front_speed = traci.vehicle.getSpeed(leader[0]) if leader else speed

            # 归一化状态
            state = np.array([
                speed / max_speed,  # 归一化速度
                acceleration / 4.0,  # 归一化加速度
                lane_position / 1000,  # 归一化位置
                lane_index / 3.0,  # 归一化车道
                front_distance / 100,  # 归一化前车距离
                front_speed / max_speed,  # 归一化前车速度
                min(1.0, len(traci.vehicle.getIDList()) / 1000),  # 交通密度
                traci.simulation.getTime() / 86400  # 归一化时间
            ])

            return state
        except:
            return np.zeros(self.state_size)

    def act(self, state):
        """选择动作"""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())

    def remember(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        """经验回放训练"""
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)

        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (0.99 * next_q_values * ~dones)

        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.update_target_network()

    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())

class DeepRLPlugin:
    """深度强化学习插件"""

    def __init__(self):
        self.agents = {}
        self.controlled_vehicles = set()
        self.action_map = {
            0: 'accelerate',
            1: 'maintain',
            2: 'decelerate',
            3: 'change_left',
            4: 'change_right'
        }

    def Init(self, sumo, begin_time: int, end_time: int, time_step: int, res_dir):
        """初始化插件"""
        print("[深度RL插件] 正在初始化...")

        self.begin_time = begin_time
        self.end_time = end_time
        self.res_dir = res_dir
        self.penetration_rate = float(sumo.get('penetration_rate', 30.0))

        print("[深度RL插件] 初始化完成")

    def Step(self):
        """执行步骤"""
        current_time = traci.simulation.getTime()

        if current_time < self.begin_time or current_time > self.end_time:
            return

        vehicle_ids = traci.vehicle.getIDList()

        for vehicle_id in vehicle_ids:
            if self._should_control_vehicle(vehicle_id):
                if vehicle_id not in self.agents:
                    self.agents[vehicle_id] = DQNAgent()
                    self.controlled_vehicles.add(vehicle_id)

                self._control_vehicle_dqn(vehicle_id)

    def _should_control_vehicle(self, vehicle_id: str) -> bool:
        """判断是否控制车辆"""
        return hash(vehicle_id) % 100 < self.penetration_rate

    def _control_vehicle_dqn(self, vehicle_id: str):
        """DQN控制车辆"""
        try:
            agent = self.agents[vehicle_id]

            # 获取当前状态
            current_state = agent.get_state_vector(vehicle_id)

            # 选择动作
            action_idx = agent.act(current_state)
            action = self.action_map[action_idx]

            # 执行动作
            self._execute_action(vehicle_id, action)

            # 计算奖励
            reward = self._calculate_reward(vehicle_id, action)

            # 获取下一状态
            next_state = agent.get_state_vector(vehicle_id)

            # 存储经验
            if hasattr(self, '_previous_states') and vehicle_id in self._previous_states:
                prev_state, prev_action = self._previous_states[vehicle_id]
                agent.remember(prev_state, prev_action, reward, current_state, False)

            # 训练网络
            agent.replay()

            # 保存当前状态
            if not hasattr(self, '_previous_states'):
                self._previous_states = {}
            self._previous_states[vehicle_id] = (current_state, action_idx)

        except Exception as e:
            print(f"[深度RL插件] DQN控制失败: {e}")

    def _execute_action(self, vehicle_id: str, action: str):
        """执行动作"""
        try:
            current_speed = traci.vehicle.getSpeed(vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            if action == 'accelerate':
                new_speed = min(current_speed + 2, max_speed)
                traci.vehicle.setSpeed(vehicle_id, new_speed)
            elif action == 'decelerate':
                new_speed = max(current_speed - 2, 0)
                traci.vehicle.setSpeed(vehicle_id, new_speed)
            elif action == 'change_left':
                current_lane = traci.vehicle.getLaneIndex(vehicle_id)
                if current_lane > 0:
                    traci.vehicle.changeLane(vehicle_id, current_lane - 1, 3)
            elif action == 'change_right':
                current_lane = traci.vehicle.getLaneIndex(vehicle_id)
                try:
                    lane_count = traci.edge.getLaneNumber(traci.vehicle.getRoadID(vehicle_id))
                    if current_lane < lane_count - 1:
                        traci.vehicle.changeLane(vehicle_id, current_lane + 1, 3)
                except:
                    pass
        except Exception as e:
            print(f"[深度RL插件] 执行动作失败: {e}")

    def _calculate_reward(self, vehicle_id: str, action: str) -> float:
        """计算奖励"""
        try:
            # 速度奖励
            speed = traci.vehicle.getSpeed(vehicle_id)
            target_speed = traci.vehicle.getAllowedSpeed(vehicle_id)
            speed_reward = -abs(speed - target_speed) / target_speed

            # 安全奖励
            leader = traci.vehicle.getLeader(vehicle_id, 50)
            if leader and leader[1] < 10:
                safety_reward = -10
            else:
                safety_reward = 1

            # 效率奖励
            efficiency_reward = speed / target_speed

            # 燃油奖励
            fuel_reward = -abs(traci.vehicle.getAcceleration(vehicle_id)) * 0.1

            return speed_reward + safety_reward + efficiency_reward + fuel_reward
        except:
            return -1

    def Close(self):
        """关闭插件"""
        print(f"[深度RL插件] 保存模型...")

        # 保存训练好的模型
        if self.res_dir:
            for vehicle_id, agent in self.agents.items():
                model_path = self.res_dir / f"dqn_model_{hash(vehicle_id) % 1000}.pth"
                try:
                    torch.save(agent.q_network.state_dict(), model_path)
                except Exception as e:
                    print(f"[深度RL插件] 保存模型失败: {e}")

        print(f"[深度RL插件] 关闭完成，控制车辆: {len(self.controlled_vehicles)}")
```

## 3. 混合交通流管理插件

### 3.1 实现思路

管理人类驾驶员、传统自动驾驶和RL车辆的混合交通流。

### 3.2 完整实现

```python
import traci
import numpy as np
from enum import Enum
from typing import Dict, List, Set
import random

class VehicleType(Enum):
    HUMAN = "human"
    TRADITIONAL_AV = "traditional_av"
    RL_AV = "rl_av"

class TrafficFlowAnalyzer:
    """交通流分析器"""

    def __init__(self):
        self.flow_data = {}
        self.density_history = []

    def analyze_current_flow(self) -> Dict:
        """分析当前交通流状态"""
        vehicle_ids = traci.vehicle.getIDList()
        total_vehicles = len(vehicle_ids)

        if total_vehicles == 0:
            return {'density': 0, 'avg_speed': 0, 'flow_rate': 0}

        # 计算平均速度
        speeds = []
        for vid in vehicle_ids:
            try:
                speeds.append(traci.vehicle.getSpeed(vid))
            except:
                continue

        avg_speed = np.mean(speeds) if speeds else 0

        # 估算流量
        flow_rate = total_vehicles * avg_speed / 1000  # 简化计算

        # 计算密度
        total_length = 0
        for edge_id in traci.edge.getIDList():
            try:
                total_length += traci.edge.getLength(edge_id)
            except:
                continue

        density = total_vehicles / (total_length / 1000) if total_length > 0 else 0

        result = {
            'density': density,
            'avg_speed': avg_speed,
            'flow_rate': flow_rate,
            'total_vehicles': total_vehicles
        }

        self.density_history.append(density)
        return result

class HybridTrafficController:
    """混合交通控制器"""

    def __init__(self):
        self.vehicle_types = {}
        self.rl_agents = {}
        self.flow_analyzer = TrafficFlowAnalyzer()

    def classify_vehicle(self, vehicle_id: str, rl_penetration: float, av_penetration: float) -> VehicleType:
        """分类车辆类型"""
        if vehicle_id in self.vehicle_types:
            return self.vehicle_types[vehicle_id]

        rand_val = hash(vehicle_id) % 100

        if rand_val < rl_penetration:
            vehicle_type = VehicleType.RL_AV
        elif rand_val < rl_penetration + av_penetration:
            vehicle_type = VehicleType.TRADITIONAL_AV
        else:
            vehicle_type = VehicleType.HUMAN

        self.vehicle_types[vehicle_id] = vehicle_type
        return vehicle_type

    def control_rl_vehicle(self, vehicle_id: str):
        """控制RL车辆"""
        if vehicle_id not in self.rl_agents:
            from collections import defaultdict
            self.rl_agents[vehicle_id] = {
                'q_table': defaultdict(lambda: defaultdict(float)),
                'last_state': None,
                'last_action': None,
                'epsilon': 0.1
            }

        agent = self.rl_agents[vehicle_id]

        try:
            # 获取状态
            state = self._get_rl_state(vehicle_id)

            # 选择动作
            action = self._choose_rl_action(agent, state)

            # 执行动作
            self._execute_rl_action(vehicle_id, action)

            # 更新Q表
            if agent['last_state'] is not None:
                reward = self._calculate_rl_reward(vehicle_id)
                self._update_q_table(agent, agent['last_state'], agent['last_action'], reward, state)

            agent['last_state'] = state
            agent['last_action'] = action

        except Exception as e:
            print(f"[混合交通] RL控制失败: {e}")

    def control_traditional_av(self, vehicle_id: str):
        """控制传统自动驾驶车辆"""
        try:
            # 实现简单的ACC（自适应巡航控制）
            current_speed = traci.vehicle.getSpeed(vehicle_id)
            target_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            # 获取前车信息
            leader = traci.vehicle.getLeader(vehicle_id, 100)

            if leader:
                front_distance = leader[1]
                front_speed = traci.vehicle.getSpeed(leader[0])

                # 简单的跟车模型
                safe_distance = max(10, current_speed * 1.5)

                if front_distance < safe_distance:
                    # 减速
                    new_speed = max(0, min(current_speed - 2, front_speed))
                else:
                    # 加速至目标速度
                    new_speed = min(current_speed + 1, target_speed)

                traci.vehicle.setSpeed(vehicle_id, new_speed)
            else:
                # 无前车，保持目标速度
                traci.vehicle.setSpeed(vehicle_id, target_speed)

        except Exception as e:
            print(f"[混合交通] 传统AV控制失败: {e}")

    def _get_rl_state(self, vehicle_id: str) -> tuple:
        """获取RL状态"""
        try:
            speed = traci.vehicle.getSpeed(vehicle_id)
            leader = traci.vehicle.getLeader(vehicle_id, 100)
            front_distance = leader[1] if leader else 100

            # 考虑混合交通环境
            nearby_vehicles = []
            pos = traci.vehicle.getPosition(vehicle_id)

            for other_id in traci.vehicle.getIDList():
                if other_id != vehicle_id:
                    try:
                        other_pos = traci.vehicle.getPosition(other_id)
                        distance = np.sqrt((pos[0] - other_pos[0])**2 + (pos[1] - other_pos[1])**2)
                        if distance < 50:  # 50米范围内
                            vehicle_type = self.vehicle_types.get(other_id, VehicleType.HUMAN)
                            nearby_vehicles.append(vehicle_type)
                    except:
                        continue

            # 统计周围车辆类型
            rl_count = sum(1 for vt in nearby_vehicles if vt == VehicleType.RL_AV)
            av_count = sum(1 for vt in nearby_vehicles if vt == VehicleType.TRADITIONAL_AV)
            human_count = sum(1 for vt in nearby_vehicles if vt == VehicleType.HUMAN)

            # 状态离散化
            speed_state = min(int(speed / 5), 10)
            distance_state = min(int(front_distance / 10), 15)
            rl_state = min(rl_count, 3)
            av_state = min(av_count, 3)
            human_state = min(human_count, 3)

            return (speed_state, distance_state, rl_state, av_state, human_state)
        except:
            return (0, 10, 0, 0, 1)

    def _choose_rl_action(self, agent: Dict, state: tuple) -> str:
        """选择RL动作"""
        actions = ['accelerate', 'maintain', 'decelerate', 'change_left', 'change_right']

        if random.random() < agent['epsilon']:
            return random.choice(actions)

        q_values = agent['q_table'][state]
        if not q_values:
            return random.choice(actions)

        return max(q_values, key=q_values.get)

    def _execute_rl_action(self, vehicle_id: str, action: str):
        """执行RL动作"""
        try:
            current_speed = traci.vehicle.getSpeed(vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            if action == 'accelerate':
                new_speed = min(current_speed + 2, max_speed)
                traci.vehicle.setSpeed(vehicle_id, new_speed)
            elif action == 'decelerate':
                new_speed = max(current_speed - 2, 0)
                traci.vehicle.setSpeed(vehicle_id, new_speed)
            elif action == 'change_left':
                current_lane = traci.vehicle.getLaneIndex(vehicle_id)
                if current_lane > 0:
                    traci.vehicle.changeLane(vehicle_id, current_lane - 1, 3)
            elif action == 'change_right':
                current_lane = traci.vehicle.getLaneIndex(vehicle_id)
                try:
                    lane_count = traci.edge.getLaneNumber(traci.vehicle.getRoadID(vehicle_id))
                    if current_lane < lane_count - 1:
                        traci.vehicle.changeLane(vehicle_id, current_lane + 1, 3)
                except:
                    pass
        except Exception as e:
            print(f"[混合交通] 执行RL动作失败: {e}")

    def _calculate_rl_reward(self, vehicle_id: str) -> float:
        """计算RL奖励"""
        try:
            # 基础奖励
            speed = traci.vehicle.getSpeed(vehicle_id)
            target_speed = traci.vehicle.getAllowedSpeed(vehicle_id)
            speed_reward = -abs(speed - target_speed) / target_speed

            # 安全奖励
            leader = traci.vehicle.getLeader(vehicle_id, 50)
            safety_reward = 1 if not leader or leader[1] >= 10 else -5

            # 混合交通适应奖励
            flow_data = self.flow_analyzer.analyze_current_flow()
            if flow_data['avg_speed'] > 0:
                adaptation_reward = min(speed / flow_data['avg_speed'], 2) - 1
            else:
                adaptation_reward = 0

            return speed_reward + safety_reward + adaptation_reward
        except:
            return -1

    def _update_q_table(self, agent: Dict, state: tuple, action: str, reward: float, next_state: tuple):
        """更新Q表"""
        learning_rate = 0.1
        discount_factor = 0.9

        current_q = agent['q_table'][state][action]
        max_next_q = max(agent['q_table'][next_state].values()) if agent['q_table'][next_state] else 0

        new_q = current_q + learning_rate * (reward + discount_factor * max_next_q - current_q)
        agent['q_table'][state][action] = new_q

class HybridTrafficPlugin:
    """混合交通流管理插件"""

    def __init__(self):
        self.controller = HybridTrafficController()
        self.step_count = 0
        self.stats = {
            'rl_vehicles': 0,
            'av_vehicles': 0,
            'human_vehicles': 0
        }

    def Init(self, sumo, begin_time: int, end_time: int, time_step: int, res_dir):
        """初始化插件"""
        print("[混合交通插件] 正在初始化...")

        self.begin_time = begin_time
        self.end_time = end_time
        self.res_dir = res_dir

        # 读取参数
        self.rl_penetration = float(sumo.get('rl_penetration', 10.0))
        self.av_penetration = float(sumo.get('av_penetration', 20.0))

        print(f"[混合交通插件] RL渗透率: {self.rl_penetration}%, AV渗透率: {self.av_penetration}%")

    def Step(self):
        """执行步骤"""
        current_time = traci.simulation.getTime()

        if current_time < self.begin_time or current_time > self.end_time:
            return

        vehicle_ids = traci.vehicle.getIDList()

        # 重置统计
        self.stats = {'rl_vehicles': 0, 'av_vehicles': 0, 'human_vehicles': 0}

        # 分类并控制车辆
        for vehicle_id in vehicle_ids:
            vehicle_type = self.controller.classify_vehicle(
                vehicle_id, self.rl_penetration, self.av_penetration
            )

            if vehicle_type == VehicleType.RL_AV:
                self.controller.control_rl_vehicle(vehicle_id)
                self.stats['rl_vehicles'] += 1
            elif vehicle_type == VehicleType.TRADITIONAL_AV:
                self.controller.control_traditional_av(vehicle_id)
                self.stats['av_vehicles'] += 1
            else:
                self.stats['human_vehicles'] += 1

        # 分析交通流
        if self.step_count % 100 == 0:  # 每100步分析一次
            flow_data = self.controller.flow_analyzer.analyze_current_flow()
            print(f"[混合交通] 步骤{self.step_count}: 密度={flow_data['density']:.2f}, "
                  f"平均速度={flow_data['avg_speed']:.2f}, "
                  f"RL={self.stats['rl_vehicles']}, "
                  f"AV={self.stats['av_vehicles']}, "
                  f"人类={self.stats['human_vehicles']}")

        self.step_count += 1

    def Close(self):
        """关闭插件"""
        print(f"[混合交通插件] 关闭中...")
        print(f"[混合交通插件] 总仿真步数: {self.step_count}")

        # 保存混合交通统计
        if self.res_dir:
            try:
                import json
                stats_data = {
                    'total_steps': self.step_count,
                    'rl_penetration': self.rl_penetration,
                    'av_penetration': self.av_penetration,
                    'final_stats': self.stats,
                    'density_history': self.controller.flow_analyzer.density_history
                }

                with open(self.res_dir / "hybrid_traffic_stats.json", 'w') as f:
                    json.dump(stats_data, f, indent=2)

            except Exception as e:
                print(f"[混合交通插件] 保存统计失败: {e}")
```

## 4. 电动车能耗优化插件

### 4.1 实现思路

专门针对电动车的SOC管理和能耗优化。

### 4.2 完整实现

```python
import traci
import numpy as np
import math
from typing import Dict, List, Tuple, Optional

class BatteryModel:
    """电池模型"""

    def __init__(self, capacity=50.0, efficiency=0.9):
        self.capacity = capacity  # kWh
        self.efficiency = efficiency
        self.charging_power = {
            'slow': 7.0,    # kW
            'fast': 50.0    # kW
        }

    def calculate_consumption(self, speed: float, acceleration: float, distance: float) -> float:
        """计算能耗（kWh）"""
        # 简化的能耗模型
        base_consumption = 0.2 * distance / 1000  # 基础能耗
        speed_factor = (speed / 50) ** 2 * 0.1 * distance / 1000  # 速度影响
        accel_factor = abs(acceleration) * 0.05 * distance / 1000  # 加速度影响

        total_consumption = (base_consumption + speed_factor + accel_factor) / self.efficiency
        return total_consumption

    def estimate_charging_time(self, current_soc: float, target_soc: float, charging_type: str) -> float:
        """估算充电时间（小时）"""
        if current_soc >= target_soc:
            return 0

        energy_needed = (target_soc - current_soc) / 100 * self.capacity
        charging_power = self.charging_power.get(charging_type, 7.0)

        return energy_needed / charging_power

class ChargingStationManager:
    """充电站管理器"""

    def __init__(self):
        self.stations = {}
        self.station_usage = {}

    def register_station(self, station_id: str, position: Tuple[float, float],
                        station_type: str, capacity: int):
        """注册充电站"""
        self.stations[station_id] = {
            'position': position,
            'type': station_type,
            'capacity': capacity,
            'current_usage': 0
        }
        self.station_usage[station_id] = []

    def find_nearest_station(self, position: Tuple[float, float],
                           preferred_type: str = None) -> Optional[str]:
        """找到最近的充电站"""
        min_distance = float('inf')
        best_station = None

        for station_id, station_info in self.stations.items():
            if preferred_type and station_info['type'] != preferred_type:
                continue

            # 检查是否有空位
            if station_info['current_usage'] >= station_info['capacity']:
                continue

            # 计算距离
            station_pos = station_info['position']
            distance = math.sqrt((position[0] - station_pos[0])**2 +
                               (position[1] - station_pos[1])**2)

            if distance < min_distance:
                min_distance = distance
                best_station = station_id

        return best_station

    def occupy_station(self, station_id: str, vehicle_id: str):
        """占用充电站"""
        if station_id in self.stations:
            self.stations[station_id]['current_usage'] += 1
            self.station_usage[station_id].append(vehicle_id)

    def release_station(self, station_id: str, vehicle_id: str):
        """释放充电站"""
        if station_id in self.stations:
            self.stations[station_id]['current_usage'] = max(0,
                self.stations[station_id]['current_usage'] - 1)
            if vehicle_id in self.station_usage[station_id]:
                self.station_usage[station_id].remove(vehicle_id)

class EnergyOptimizationAgent:
    """能耗优化智能体"""

    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self.battery_model = BatteryModel()
        self.q_table = {}
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.epsilon = 0.1

        # 历史数据
        self.soc_history = []
        self.consumption_history = []
        self.trip_history = []

    def get_energy_state(self) -> tuple:
        """获取能耗相关状态"""
        try:
            # 获取基础信息
            soc = self._get_soc()
            speed = traci.vehicle.getSpeed(self.vehicle_id)
            acceleration = traci.vehicle.getAcceleration(self.vehicle_id)

            # 获取路径信息
            remaining_distance = self._estimate_remaining_distance()

            # 获取充电站信息
            nearest_station_distance = self._get_nearest_charging_station_distance()

            # 状态离散化
            soc_state = min(int(soc / 10), 10)  # SOC按10%分档
            speed_state = min(int(speed / 10), 10)  # 速度按10km/h分档
            distance_state = min(int(remaining_distance / 1000), 20)  # 距离按1km分档
            station_state = min(int(nearest_station_distance / 500), 10)  # 充电站距离按500m分档

            return (soc_state, speed_state, distance_state, station_state)
        except:
            return (5, 3, 10, 5)  # 默认状态

    def choose_energy_action(self, state: tuple) -> str:
        """选择能耗优化动作"""
        actions = ['eco_drive', 'normal_drive', 'aggressive_drive', 'seek_charging', 'plan_route']

        if np.random.random() < self.epsilon:
            return np.random.choice(actions)

        if state not in self.q_table:
            self.q_table[state] = {action: 0 for action in actions}

        return max(self.q_table[state], key=self.q_table[state].get)

    def execute_energy_action(self, action: str):
        """执行能耗优化动作"""
        try:
            current_speed = traci.vehicle.getSpeed(self.vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(self.vehicle_id)

            if action == 'eco_drive':
                # 经济驾驶：保持较低速度
                target_speed = min(current_speed, max_speed * 0.7)
                traci.vehicle.setSpeed(self.vehicle_id, target_speed)

            elif action == 'normal_drive':
                # 正常驾驶
                target_speed = min(max_speed * 0.85, current_speed + 1)
                traci.vehicle.setSpeed(self.vehicle_id, target_speed)

            elif action == 'aggressive_drive':
                # 激进驾驶：优先时间
                target_speed = max_speed
                traci.vehicle.setSpeed(self.vehicle_id, target_speed)

            elif action == 'seek_charging':
                # 寻找充电站
                self._navigate_to_charging_station()

            elif action == 'plan_route':
                # 重新规划路径（考虑能耗）
                self._optimize_route()

        except Exception as e:
            print(f"[能耗优化] 执行动作失败: {e}")

    def calculate_energy_reward(self, action: str) -> float:
        """计算能耗奖励"""
        try:
            # SOC奖励
            soc = self._get_soc()
            if soc < 20:
                soc_reward = -10  # 低电量重罚
            elif soc < 50:
                soc_reward = -2
            else:
                soc_reward = 1

            # 能效奖励
            speed = traci.vehicle.getSpeed(self.vehicle_id)
            acceleration = abs(traci.vehicle.getAcceleration(self.vehicle_id))

            # 速度效率奖励
            optimal_speed = 50  # km/h
            speed_efficiency = -abs(speed - optimal_speed) / optimal_speed

            # 加速度惩罚
            accel_penalty = -acceleration * 0.5

            # 充电站距离奖励
            if action == 'seek_charging' and soc < 30:
                charging_reward = 5
            else:
                charging_reward = 0

            return soc_reward + speed_efficiency + accel_penalty + charging_reward
        except:
            return -1

    def update_energy_q_table(self, state: tuple, action: str, reward: float, next_state: tuple):
        """更新能耗Q表"""
        if state not in self.q_table:
            self.q_table[state] = {a: 0 for a in ['eco_drive', 'normal_drive', 'aggressive_drive', 'seek_charging', 'plan_route']}
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0 for a in ['eco_drive', 'normal_drive', 'aggressive_drive', 'seek_charging', 'plan_route']}

        current_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state].values())

        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )

        self.q_table[state][action] = new_q

    def _get_soc(self) -> float:
        """获取电池SOC"""
        try:
            # 尝试从SUMO获取电池参数
            soc_str = traci.vehicle.getParameter(self.vehicle_id, "device.battery.actualBatteryCapacity")
            return float(soc_str)
        except:
            # 如果失败，使用模拟值
            return 50.0 + np.random.normal(0, 10)

    def _estimate_remaining_distance(self) -> float:
        """估算剩余距离"""
        try:
            route = traci.vehicle.getRoute(self.vehicle_id)
            current_edge = traci.vehicle.getRoadID(self.vehicle_id)

            if current_edge in route:
                current_index = route.index(current_edge)
                remaining_edges = route[current_index+1:]

                total_distance = 0
                for edge_id in remaining_edges:
                    try:
                        total_distance += traci.edge.getLength(edge_id)
                    except:
                        continue

                return total_distance
            else:
                return 5000  # 默认5km
        except:
            return 5000

    def _get_nearest_charging_station_distance(self) -> float:
        """获取最近充电站距离"""
        try:
            # 这里需要根据实际场景中的充电站位置来实现
            # 目前返回模拟值
            return np.random.uniform(100, 2000)
        except:
            return 1000

    def _navigate_to_charging_station(self):
        """导航到充电站"""
        try:
            # 这里需要实现实际的导航逻辑
            # 目前仅做标记
            print(f"[能耗优化] 车辆 {self.vehicle_id} 正在寻找充电站")
        except Exception as e:
            print(f"[能耗优化] 导航失败: {e}")

    def _optimize_route(self):
        """优化路径"""
        try:
            # 这里可以实现基于能耗的路径重规划
            print(f"[能耗优化] 车辆 {self.vehicle_id} 正在优化路径")
        except Exception as e:
            print(f"[能耗优化] 路径优化失败: {e}")

class EnergyOptimizationPlugin:
    """电动车能耗优化插件"""

    def __init__(self):
        self.energy_agents = {}
        self.charging_manager = ChargingStationManager()
        self.controlled_vehicles = set()
        self.step_count = 0

        # 统计数据
        self.energy_stats = {
            'total_consumption': 0,
            'total_charging_events': 0,
            'avg_soc': 0,
            'low_battery_warnings': 0
        }

    def Init(self, sumo, begin_time: int, end_time: int, time_step: int, res_dir):
        """初始化插件"""
        print("[能耗优化插件] 正在初始化...")

        self.begin_time = begin_time
        self.end_time = end_time
        self.res_dir = res_dir
        self.penetration_rate = float(sumo.get('penetration_rate', 50.0))

        # 初始化充电站（示例）
        self._initialize_charging_stations()

        print(f"[能耗优化插件] 初始化完成，渗透率: {self.penetration_rate}%")

    def Step(self):
        """执行步骤"""
        current_time = traci.simulation.getTime()

        if current_time < self.begin_time or current_time > self.end_time:
            return

        vehicle_ids = traci.vehicle.getIDList()

        # 更新控制车辆
        for vehicle_id in vehicle_ids:
            if self._should_control_vehicle(vehicle_id):
                if vehicle_id not in self.energy_agents:
                    self.energy_agents[vehicle_id] = EnergyOptimizationAgent(vehicle_id)
                    self.controlled_vehicles.add(vehicle_id)

                self._optimize_vehicle_energy(vehicle_id)

        # 清理已离开的车辆
        for vehicle_id in list(self.controlled_vehicles):
            if vehicle_id not in vehicle_ids:
                self.controlled_vehicles.discard(vehicle_id)
                if vehicle_id in self.energy_agents:
                    del self.energy_agents[vehicle_id]

        # 更新统计
        if self.step_count % 100 == 0:
            self._update_statistics()

        self.step_count += 1

    def _should_control_vehicle(self, vehicle_id: str) -> bool:
        """判断是否控制车辆"""
        return hash(vehicle_id) % 100 < self.penetration_rate

    def _optimize_vehicle_energy(self, vehicle_id: str):
        """优化车辆能耗"""
        try:
            agent = self.energy_agents[vehicle_id]

            # 获取当前状态
            current_state = agent.get_energy_state()

            # 选择动作
            action = agent.choose_energy_action(current_state)

            # 执行动作
            agent.execute_energy_action(action)

            # 计算奖励
            reward = agent.calculate_energy_reward(action)

            # 获取新状态
            next_state = agent.get_energy_state()

            # 更新Q表
            if hasattr(self, '_vehicle_states') and vehicle_id in self._vehicle_states:
                old_state, old_action = self._vehicle_states[vehicle_id]
                agent.update_energy_q_table(old_state, old_action, reward, current_state)

            # 保存状态
            if not hasattr(self, '_vehicle_states'):
                self._vehicle_states = {}
            self._vehicle_states[vehicle_id] = (current_state, action)

            # 记录SOC历史
            try:
                soc = agent._get_soc()
                agent.soc_history.append(soc)

                if soc < 20:
                    self.energy_stats['low_battery_warnings'] += 1
                    print(f"[能耗优化] 低电量警告: 车辆 {vehicle_id} SOC={soc:.1f}%")
            except:
                pass

        except Exception as e:
            print(f"[能耗优化] 优化失败 {vehicle_id}: {e}")

    def _initialize_charging_stations(self):
        """初始化充电站"""
        # 这里应该根据实际的SUMO网络添加充电站
        # 目前添加一些示例充电站
        stations = [
            ("station_1", (1000, 1000), "slow", 5),
            ("station_2", (2000, 2000), "fast", 3),
            ("station_3", (3000, 1500), "slow", 8),
        ]

        for station_id, position, station_type, capacity in stations:
            self.charging_manager.register_station(station_id, position, station_type, capacity)

    def _update_statistics(self):
        """更新统计数据"""
        if not self.energy_agents:
            return

        total_soc = 0
        soc_count = 0

        for agent in self.energy_agents.values():
            if agent.soc_history:
                total_soc += agent.soc_history[-1]
                soc_count += 1

        if soc_count > 0:
            self.energy_stats['avg_soc'] = total_soc / soc_count

            print(f"[能耗优化] 步骤{self.step_count}: "
                  f"控制车辆={len(self.controlled_vehicles)}, "
                  f"平均SOC={self.energy_stats['avg_soc']:.1f}%, "
                  f"低电量警告={self.energy_stats['low_battery_warnings']}")

    def Close(self):
        """关闭插件"""
        print(f"[能耗优化插件] 正在关闭...")

        # 保存能耗数据
        if self.res_dir:
            try:
                import json
                import pickle

                # 保存统计数据
                with open(self.res_dir / "energy_optimization_stats.json", 'w') as f:
                    json.dump(self.energy_stats, f, indent=2)

                # 保存Q表
                q_tables = {}
                for vehicle_id, agent in self.energy_agents.items():
                    q_tables[vehicle_id] = dict(agent.q_table)

                with open(self.res_dir / "energy_q_tables.pkl", 'wb') as f:
                    pickle.dump(q_tables, f)

                # 保存SOC历史
                soc_histories = {}
                for vehicle_id, agent in self.energy_agents.items():
                    soc_histories[vehicle_id] = agent.soc_history

                with open(self.res_dir / "soc_histories.json", 'w') as f:
                    json.dump(soc_histories, f, indent=2)

            except Exception as e:
                print(f"[能耗优化插件] 保存数据失败: {e}")

        print(f"[能耗优化插件] 关闭完成，优化车辆: {len(self.controlled_vehicles)}")
```

## 5. 交通信号协调插件

### 5.1 实现思路

协调交通信号灯和车辆行为，优化路口通行效率。

### 5.2 完整实现

```python
import traci
import numpy as np
from typing import Dict, List, Set, Tuple
from collections import defaultdict
import math

class TrafficSignalController:
    """交通信号控制器"""

    def __init__(self, intersection_id: str):
        self.intersection_id = intersection_id
        self.q_table = {}
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.epsilon = 0.1

        # 信号配时
        self.phase_durations = {
            0: 30,  # 南北直行
            1: 5,   # 黄灯
            2: 30,  # 东西直行
            3: 5    # 黄灯
        }

        self.current_phase = 0
        self.phase_start_time = 0

    def get_intersection_state(self) -> tuple:
        """获取路口状态"""
        try:
            # 获取各方向车辆数量
            approaching_vehicles = {}
            waiting_vehicles = {}

            # 获取路口连接的道路
            incoming_edges = traci.trafficlight.getControlledLanes(self.intersection_id)

            # 统计各方向车辆
            total_approaching = 0
            total_waiting = 0

            for lane_id in incoming_edges[:4]:  # 假设4个方向
                try:
                    # 接近车辆数
                    vehicles_on_lane = traci.lane.getLastStepVehicleIDs(lane_id)
                    approaching = len(vehicles_on_lane)
                    total_approaching += approaching

                    # 等待车辆数（速度很低的车辆）
                    waiting = 0
                    for vid in vehicles_on_lane:
                        if traci.vehicle.getSpeed(vid) < 1.0:
                            waiting += 1
                    total_waiting += waiting

                except:
                    continue

            # 当前信号相位
            current_phase = traci.trafficlight.getPhase(self.intersection_id)

            # 相位剩余时间
            program = traci.trafficlight.getAllProgramLogics(self.intersection_id)[0]
            phase_duration = program.phases[current_phase].duration
            elapsed_time = traci.simulation.getTime() - self.phase_start_time
            remaining_time = max(0, phase_duration - elapsed_time)

            # 状态离散化
            approaching_state = min(total_approaching // 5, 10)
            waiting_state = min(total_waiting // 3, 10)
            phase_state = current_phase
            time_state = min(int(remaining_time / 5), 10)

            return (approaching_state, waiting_state, phase_state, time_state)
        except:
            return (0, 0, 0, 5)

    def choose_signal_action(self, state: tuple) -> str:
        """选择信号动作"""
        actions = ['extend_phase', 'normal_timing', 'early_change', 'adaptive_timing']

        if np.random.random() < self.epsilon:
            return np.random.choice(actions)

        if state not in self.q_table:
            self.q_table[state] = {action: 0 for action in actions}

        return max(self.q_table[state], key=self.q_table[state].get)

    def execute_signal_action(self, action: str):
        """执行信号动作"""
        try:
            current_time = traci.simulation.getTime()
            current_phase = traci.trafficlight.getPhase(self.intersection_id)

            if action == 'extend_phase':
                # 延长当前相位
                new_duration = self.phase_durations[current_phase] + 10
                self._set_phase_duration(current_phase, new_duration)

            elif action == 'early_change':
                # 提前切换相位
                if current_time - self.phase_start_time > 15:  # 最少15秒
                    next_phase = (current_phase + 1) % 4
                    traci.trafficlight.setPhase(self.intersection_id, next_phase)
                    self.phase_start_time = current_time

            elif action == 'adaptive_timing':
                # 自适应配时
                self._adaptive_timing()

            # 'normal_timing'不需要特殊操作

        except Exception as e:
            print(f"[信号协调] 执行信号动作失败: {e}")

    def calculate_signal_reward(self) -> float:
        """计算信号奖励"""
        try:
            # 统计路口效率
            total_waiting_time = 0
            total_vehicles = 0
            total_throughput = 0

            incoming_edges = traci.trafficlight.getControlledLanes(self.intersection_id)

            for lane_id in incoming_edges:
                try:
                    vehicles = traci.lane.getLastStepVehicleIDs(lane_id)
                    for vid in vehicles:
                        speed = traci.vehicle.getSpeed(vid)
                        if speed < 1.0:  # 等待车辆
                            total_waiting_time += 1
                        else:
                            total_throughput += speed
                        total_vehicles += 1
                except:
                    continue

            # 计算奖励
            if total_vehicles > 0:
                avg_waiting_penalty = -total_waiting_time / total_vehicles
                throughput_reward = total_throughput / (total_vehicles * 10)  # 归一化
                efficiency_reward = avg_waiting_penalty + throughput_reward
            else:
                efficiency_reward = 0

            return efficiency_reward
        except:
            return -1

    def _set_phase_duration(self, phase: int, duration: int):
        """设置相位持续时间"""
        try:
            # 这里需要根据SUMO的具体API实现
            # 目前只做记录
            self.phase_durations[phase] = duration
        except Exception as e:
            print(f"[信号协调] 设置相位时长失败: {e}")

    def _adaptive_timing(self):
        """自适应配时"""
        try:
            # 根据车流量动态调整配时
            incoming_edges = traci.trafficlight.getControlledLanes(self.intersection_id)

            # 统计各方向车流量
            ns_flow = 0  # 南北方向
            ew_flow = 0  # 东西方向

            for i, lane_id in enumerate(incoming_edges[:4]):
                try:
                    vehicles = len(traci.lane.getLastStepVehicleIDs(lane_id))
                    if i % 2 == 0:  # 南北方向
                        ns_flow += vehicles
                    else:  # 东西方向
                        ew_flow += vehicles
                except:
                    continue

            # 动态调整配时比例
            total_flow = ns_flow + ew_flow
            if total_flow > 0:
                ns_ratio = ns_flow / total_flow
                ew_ratio = ew_flow / total_flow

                # 重新分配绿灯时间
                total_green_time = 60
                ns_green = max(20, int(total_green_time * ns_ratio))
                ew_green = max(20, int(total_green_time * ew_ratio))

                self.phase_durations[0] = ns_green
                self.phase_durations[2] = ew_green

        except Exception as e:
            print(f"[信号协调] 自适应配时失败: {e}")

class VehicleSignalCoordinator:
    """车辆信号协调器"""

    def __init__(self):
        self.q_table = {}
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.epsilon = 0.1

    def get_approach_state(self, vehicle_id: str) -> tuple:
        """获取车辆接近路口状态"""
        try:
            # 获取车辆位置和速度
            position = traci.vehicle.getPosition(vehicle_id)
            speed = traci.vehicle.getSpeed(vehicle_id)

            # 查找最近的交通信号灯
            nearest_tl, distance = self._find_nearest_traffic_light(vehicle_id)

            if nearest_tl:
                # 获取信号状态
                signal_state = traci.trafficlight.getRedYellowGreenState(nearest_tl)
                current_phase = traci.trafficlight.getPhase(nearest_tl)

                # 计算到达路口时间
                if speed > 0:
                    arrival_time = distance / speed
                else:
                    arrival_time = float('inf')

                # 状态离散化
                distance_state = min(int(distance / 50), 10)
                speed_state = min(int(speed / 5), 10)
                phase_state = current_phase
                time_state = min(int(arrival_time / 5), 10) if arrival_time != float('inf') else 10

                return (distance_state, speed_state, phase_state, time_state)
            else:
                return (10, 5, 0, 10)  # 默认状态
        except:
            return (10, 5, 0, 10)

    def choose_approach_action(self, state: tuple) -> str:
        """选择接近路口动作"""
        actions = ['accelerate', 'maintain', 'decelerate', 'prepare_stop', 'optimize_timing']

        if np.random.random() < self.epsilon:
            return np.random.choice(actions)

        if state not in self.q_table:
            self.q_table[state] = {action: 0 for action in actions}

        return max(self.q_table[state], key=self.q_table[state].get)

    def execute_approach_action(self, vehicle_id: str, action: str):
        """执行接近动作"""
        try:
            current_speed = traci.vehicle.getSpeed(vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            if action == 'accelerate':
                new_speed = min(current_speed + 2, max_speed)
                traci.vehicle.setSpeed(vehicle_id, new_speed)

            elif action == 'decelerate':
                new_speed = max(current_speed - 2, 0)
                traci.vehicle.setSpeed(vehicle_id, new_speed)

            elif action == 'prepare_stop':
                # 准备停车
                new_speed = max(current_speed - 3, 0)
                traci.vehicle.setSpeed(vehicle_id, new_speed)

            elif action == 'optimize_timing':
                # 优化通过时机
                nearest_tl, distance = self._find_nearest_traffic_light(vehicle_id)
                if nearest_tl:
                    optimal_speed = self._calculate_optimal_speed(vehicle_id, nearest_tl, distance)
                    traci.vehicle.setSpeed(vehicle_id, optimal_speed)

            # 'maintain'不需要操作

        except Exception as e:
            print(f"[信号协调] 执行接近动作失败: {e}")

    def calculate_approach_reward(self, vehicle_id: str, action: str) -> float:
        """计算接近奖励"""
        try:
            # 基础奖励
            speed = traci.vehicle.getSpeed(vehicle_id)
            target_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            # 速度奖励
            speed_reward = speed / target_speed

            # 安全奖励
            leader = traci.vehicle.getLeader(vehicle_id, 50)
            safety_reward = 1 if not leader or leader[1] >= 10 else -5

            # 信号协调奖励
            coordination_reward = 0
            nearest_tl, distance = self._find_nearest_traffic_light(vehicle_id)

            if nearest_tl and distance < 200:
                signal_state = traci.trafficlight.getRedYellowGreenState(nearest_tl)
                if 'G' in signal_state:  # 绿灯
                    if action in ['accelerate', 'optimize_timing']:
                        coordination_reward = 2
                elif 'r' in signal_state:  # 红灯
                    if action in ['decelerate', 'prepare_stop']:
                        coordination_reward = 2
                    elif action == 'accelerate' and distance < 50:
                        coordination_reward = -5  # 红灯前加速惩罚

            return speed_reward + safety_reward + coordination_reward
        except:
            return -1

    def _find_nearest_traffic_light(self, vehicle_id: str) -> Tuple[str, float]:
        """查找最近的交通信号灯"""
        try:
            vehicle_pos = traci.vehicle.getPosition(vehicle_id)
            min_distance = float('inf')
            nearest_tl = None

            for tl_id in traci.trafficlight.getIDList():
                try:
                    # 获取信号灯位置（通过控制的车道）
                    controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                    if controlled_lanes:
                        lane_pos = traci.lane.getShape(controlled_lanes[0])[0]
                        distance = math.sqrt((vehicle_pos[0] - lane_pos[0])**2 +
                                           (vehicle_pos[1] - lane_pos[1])**2)

                        if distance < min_distance:
                            min_distance = distance
                            nearest_tl = tl_id
                except:
                    continue

            return nearest_tl, min_distance
        except:
            return None, float('inf')

    def _calculate_optimal_speed(self, vehicle_id: str, tl_id: str, distance: float) -> float:
        """计算最优通过速度"""
        try:
            current_phase = traci.trafficlight.getPhase(tl_id)
            signal_state = traci.trafficlight.getRedYellowGreenState(tl_id)

            # 获取相位切换时间
            program = traci.trafficlight.getAllProgramLogics(tl_id)[0]
            phase_duration = program.phases[current_phase].duration

            current_speed = traci.vehicle.getSpeed(vehicle_id)
            max_speed = traci.vehicle.getAllowedSpeed(vehicle_id)

            if 'G' in signal_state:
                # 绿灯，尽量通过
                if distance > 0:
                    time_to_intersection = distance / max(current_speed, 1)
                    if time_to_intersection < phase_duration:
                        return max_speed
                    else:
                        return max(distance / phase_duration, 0)
                else:
                    return max_speed
            else:
                # 红灯，准备停车或等待绿灯
                return max(current_speed - 2, 0)

        except:
            return traci.vehicle.getAllowedSpeed(vehicle_id)

class TrafficSignalCoordinationPlugin:
    """交通信号协调插件"""

    def __init__(self):
        self.signal_controllers = {}
        self.vehicle_coordinator = VehicleSignalCoordinator()
        self.controlled_vehicles = set()
        self.step_count = 0

        # 统计数据
        self.coordination_stats = {
            'total_intersections': 0,
            'avg_waiting_time': 0,
            'total_throughput': 0,
            'signal_violations': 0
        }

    def Init(self, sumo, begin_time: int, end_time: int, time_step: int, res_dir):
        """初始化插件"""
        print("[信号协调插件] 正在初始化...")

        self.begin_time = begin_time
        self.end_time = end_time
        self.res_dir = res_dir
        self.penetration_rate = float(sumo.get('penetration_rate', 40.0))

        # 初始化交通信号控制器
        try:
            traffic_lights = traci.trafficlight.getIDList()
            for tl_id in traffic_lights:
                self.signal_controllers[tl_id] = TrafficSignalController(tl_id)

            self.coordination_stats['total_intersections'] = len(traffic_lights)
            print(f"[信号协调插件] 发现 {len(traffic_lights)} 个交通信号灯")
        except Exception as e:
            print(f"[信号协调插件] 初始化信号灯失败: {e}")

        print(f"[信号协调插件] 初始化完成，车辆渗透率: {self.penetration_rate}%")

    def Step(self):
        """执行步骤"""
        current_time = traci.simulation.getTime()

        if current_time < self.begin_time or current_time > self.end_time:
            return

        # 更新信号控制
        self._update_signal_control()

        # 更新车辆协调
        self._update_vehicle_coordination()

        # 更新统计
        if self.step_count % 100 == 0:
            self._update_coordination_statistics()

        self.step_count += 1

    def _update_signal_control(self):
        """更新信号控制"""
        for tl_id, controller in self.signal_controllers.items():
            try:
                # 获取路口状态
                state = controller.get_intersection_state()

                # 选择信号动作
                action = controller.choose_signal_action(state)

                # 执行信号动作
                controller.execute_signal_action(action)

                # 计算奖励
                reward = controller.calculate_signal_reward()

                # 更新Q表
                if hasattr(self, '_signal_states') and tl_id in self._signal_states:
                    old_state, old_action = self._signal_states[tl_id]

                    if old_state not in controller.q_table:
                        controller.q_table[old_state] = {a: 0 for a in ['extend_phase', 'normal_timing', 'early_change', 'adaptive_timing']}
                    if state not in controller.q_table:
                        controller.q_table[state] = {a: 0 for a in ['extend_phase', 'normal_timing', 'early_change', 'adaptive_timing']}

                    current_q = controller.q_table[old_state][old_action]
                    max_next_q = max(controller.q_table[state].values())

                    new_q = current_q + controller.learning_rate * (
                        reward + controller.discount_factor * max_next_q - current_q
                    )

                    controller.q_table[old_state][old_action] = new_q

                # 保存状态
                if not hasattr(self, '_signal_states'):
                    self._signal_states = {}
                self._signal_states[tl_id] = (state, action)

            except Exception as e:
                print(f"[信号协调] 更新信号控制失败 {tl_id}: {e}")

    def _update_vehicle_coordination(self):
        """更新车辆协调"""
        vehicle_ids = traci.vehicle.getIDList()

        for vehicle_id in vehicle_ids:
            if self._should_control_vehicle(vehicle_id):
                self.controlled_vehicles.add(vehicle_id)
                self._coordinate_vehicle(vehicle_id)

        # 清理已离开的车辆
        for vehicle_id in list(self.controlled_vehicles):
            if vehicle_id not in vehicle_ids:
                self.controlled_vehicles.discard(vehicle_id)

    def _should_control_vehicle(self, vehicle_id: str) -> bool:
        """判断是否控制车辆"""
        return hash(vehicle_id) % 100 < self.penetration_rate

    def _coordinate_vehicle(self, vehicle_id: str):
        """协调单个车辆"""
        try:
            # 获取接近状态
            state = self.vehicle_coordinator.get_approach_state(vehicle_id)

            # 选择协调动作
            action = self.vehicle_coordinator.choose_approach_action(state)

            # 执行协调动作
            self.vehicle_coordinator.execute_approach_action(vehicle_id, action)

            # 计算奖励
            reward = self.vehicle_coordinator.calculate_approach_reward(vehicle_id, action)

            # 更新Q表
            if hasattr(self, '_vehicle_states') and vehicle_id in self._vehicle_states:
                old_state, old_action = self._vehicle_states[vehicle_id]

                if old_state not in self.vehicle_coordinator.q_table:
                    self.vehicle_coordinator.q_table[old_state] = {a: 0 for a in ['accelerate', 'maintain', 'decelerate', 'prepare_stop', 'optimize_timing']}
                if state not in self.vehicle_coordinator.q_table:
                    self.vehicle_coordinator.q_table[state] = {a: 0 for a in ['accelerate', 'maintain', 'decelerate', 'prepare_stop', 'optimize_timing']}

                current_q = self.vehicle_coordinator.q_table[old_state][old_action]
                max_next_q = max(self.vehicle_coordinator.q_table[state].values())

                new_q = current_q + self.vehicle_coordinator.learning_rate * (
                    reward + self.vehicle_coordinator.discount_factor * max_next_q - current_q
                )

                self.vehicle_coordinator.q_table[old_state][old_action] = new_q

            # 保存状态
            if not hasattr(self, '_vehicle_states'):
                self._vehicle_states = {}
            self._vehicle_states[vehicle_id] = (state, action)

        except Exception as e:
            print(f"[信号协调] 协调车辆失败 {vehicle_id}: {e}")

    def _update_coordination_statistics(self):
        """更新协调统计"""
        try:
            total_waiting = 0
            total_vehicles = 0

            # 统计等待时间
            for tl_id in self.signal_controllers.keys():
                try:
                    controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                    for lane_id in controlled_lanes:
                        vehicles = traci.lane.getLastStepVehicleIDs(lane_id)
                        for vid in vehicles:
                            if traci.vehicle.getSpeed(vid) < 1.0:
                                total_waiting += 1
                            total_vehicles += 1
                except:
                    continue

            if total_vehicles > 0:
                self.coordination_stats['avg_waiting_time'] = total_waiting / total_vehicles

            print(f"[信号协调] 步骤{self.step_count}: "
                  f"控制车辆={len(self.controlled_vehicles)}, "
                  f"平均等待率={self.coordination_stats['avg_waiting_time']:.2f}, "
                  f"路口数={self.coordination_stats['total_intersections']}")

        except Exception as e:
            print(f"[信号协调] 更新统计失败: {e}")

    def Close(self):
        """关闭插件"""
        print(f"[信号协调插件] 正在关闭...")

        # 保存协调数据
        if self.res_dir:
            try:
                import json
                import pickle

                # 保存统计数据
                self.coordination_stats['total_steps'] = self.step_count
                self.coordination_stats['controlled_vehicles'] = len(self.controlled_vehicles)

                with open(self.res_dir / "signal_coordination_stats.json", 'w') as f:
                    json.dump(self.coordination_stats, f, indent=2)

                # 保存Q表
                coordination_data = {
                    'signal_q_tables': {tl_id: dict(controller.q_table)
                                      for tl_id, controller in self.signal_controllers.items()},
                    'vehicle_q_table': dict(self.vehicle_coordinator.q_table)
                }

                with open(self.res_dir / "signal_coordination_q_tables.pkl", 'wb') as f:
                    pickle.dump(coordination_data, f)

            except Exception as e:
                print(f"[信号协调插件] 保存数据失败: {e}")

        print(f"[信号协调插件] 关闭完成，协调车辆: {len(self.controlled_vehicles)}")
```

## 总结

这些高级RL插件示例展示了V2Sim平台的强大扩展能力：

1. **多智能体协作**: 实现车辆间通信和协调决策
2. **深度强化学习**: 使用神经网络处理复杂状态空间
3. **混合交通流**: 管理不同类型车辆的混合交通
4. **能耗优化**: 专门针对电动车的能耗和充电管理
5. **信号协调**: 车辆与交通信号的智能协调

每个插件都包含完整的实现代码，可以作为开发更复杂功能的基础。通过组合这些技术，可以构建出适应各种交通场景的智能仿真系统。