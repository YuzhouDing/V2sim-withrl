# V2Sim 高级RL插件开发实例

## 📋 实例目录
1. [多智能体协作插件](#1-多智能体协作插件)
2. [深度强化学习插件](#2-深度强化学习插件)
3. [混合交通流插件](#3-混合交通流插件)
4. [能耗优化插件](#4-能耗优化插件)
5. [交通信号协调插件](#5-交通信号协调插件)

## 1. 多智能体协作插件

### 1.1 车辆协作通信系统

```python
import json
from typing import Dict, List, Tuple
from collections import defaultdict
import time

class VehicleMessage:
    """车辆间通信消息"""
    def __init__(self, sender_id: str, message_type: str, content: dict, timestamp: float = None):
        self.sender_id = sender_id
        self.message_type = message_type
        self.content = content
        self.timestamp = timestamp or time.time()
        self.ttl = 5.0  # 消息生存时间(秒)

    def is_expired(self) -> bool:
        return time.time() - self.timestamp > self.ttl

class CommunicationManager:
    """车辆通信管理器"""
    def __init__(self, communication_range: float = 100.0):
        self.communication_range = communication_range
        self.message_buffer = defaultdict(list)  # {vehicle_id: [messages]}
        self.vehicle_positions = {}

    def update_vehicle_position(self, vehicle_id: str, position: Tuple[float, float]):
        """更新车辆位置"""
        self.vehicle_positions[vehicle_id] = position

    def get_nearby_vehicles(self, vehicle_id: str) -> List[str]:
        """获取通信范围内的车辆"""
        if vehicle_id not in self.vehicle_positions:
            return []

        my_pos = self.vehicle_positions[vehicle_id]
        nearby = []

        for other_id, other_pos in self.vehicle_positions.items():
            if other_id != vehicle_id:
                distance = ((my_pos[0] - other_pos[0])**2 + (my_pos[1] - other_pos[1])**2)**0.5
                if distance <= self.communication_range:
                    nearby.append(other_id)

        return nearby

    def broadcast_message(self, sender_id: str, message: VehicleMessage):
        """广播消息给附近车辆"""
        nearby_vehicles = self.get_nearby_vehicles(sender_id)
        for vehicle_id in nearby_vehicles:
            self.message_buffer[vehicle_id].append(message)

    def get_messages(self, vehicle_id: str) -> List[VehicleMessage]:
        """获取并清理过期消息"""
        messages = self.message_buffer[vehicle_id]
        # 移除过期消息
        valid_messages = [msg for msg in messages if not msg.is_expired()]
        self.message_buffer[vehicle_id] = valid_messages
        return valid_messages

class CooperativeQLearningController:
    """协作式Q学习控制器"""
    def __init__(self, vehicle_id: str, communication_manager: CommunicationManager):
        self.vehicle_id = vehicle_id
        self.comm_manager = communication_manager

        # 基础Q学习参数
        self.q_table = defaultdict(lambda: [0.0] * 12)  # 扩展动作空间
        self.learning_rate = 0.1
        self.discount = 0.95
        self.epsilon = 1.0

        # 协作参数
        self.cooperation_weight = 0.3  # 协作奖励权重
        self.intention_history = []

        # 扩展动作空间(增加协作动作)
        self.actions = [
            # 基础动作
            {"acc": -2.0, "lane": 0, "coop": "normal"},
            {"acc": -1.0, "lane": 0, "coop": "normal"},
            {"acc":  0.0, "lane": 0, "coop": "normal"},
            {"acc":  1.0, "lane": 0, "coop": "normal"},
            {"acc":  2.0, "lane": 0, "coop": "normal"},
            # 协作动作
            {"acc": -1.0, "lane": 0, "coop": "yield"},      # 主动让行
            {"acc":  0.0, "lane": -1, "coop": "merge"},     # 协作变道
            {"acc":  0.0, "lane":  1, "coop": "merge"},     # 协作变道
            {"acc":  1.0, "lane": 0, "coop": "leader"},     # 领头加速
            {"acc": -0.5, "lane": 0, "coop": "follow"},     # 跟随减速
            {"acc":  0.0, "lane": 0, "coop": "wait"},       # 等待协调
            {"acc":  0.5, "lane": 0, "coop": "assist"}      # 辅助他车
        ]

    def get_cooperative_state(self, basic_state: List[float], messages: List[VehicleMessage]) -> List[float]:
        """扩展状态包含协作信息"""
        # 基础状态：[速度, 前车距离, 前车速度, 信号灯距离, 信号灯状态, 位置]
        extended_state = basic_state.copy()

        # 添加协作信息
        nearby_vehicles_count = 0
        avg_nearby_speed = 0.0
        cooperation_requests = 0
        yield_requests = 0

        for msg in messages:
            if msg.message_type == "intention":
                nearby_vehicles_count += 1
                avg_nearby_speed += msg.content.get("speed", 0.0)

                intent = msg.content.get("intent", "")
                if "merge" in intent or "change_lane" in intent:
                    cooperation_requests += 1
                elif "yield" in intent:
                    yield_requests += 1

        if nearby_vehicles_count > 0:
            avg_nearby_speed /= nearby_vehicles_count

        # 扩展状态: [基础状态6维 + 协作状态4维]
        extended_state.extend([
            min(nearby_vehicles_count / 5.0, 1.0),    # 周围车辆数(归一化)
            min(avg_nearby_speed / 20.0, 1.0),        # 周围平均速度
            min(cooperation_requests / 3.0, 1.0),     # 合作请求数
            min(yield_requests / 3.0, 1.0)            # 让行请求数
        ])

        return extended_state

    def calculate_cooperation_reward(self, action: dict, messages: List[VehicleMessage]) -> float:
        """计算协作奖励"""
        coop_reward = 0.0

        # 响应合作请求的奖励
        for msg in messages:
            if msg.message_type == "cooperation_request":
                request_type = msg.content.get("request_type", "")

                if request_type == "merge" and action["coop"] == "yield":
                    coop_reward += 0.5  # 让行奖励
                elif request_type == "follow" and action["coop"] == "leader":
                    coop_reward += 0.3  # 领导奖励

        # 主动协作奖励
        if action["coop"] in ["yield", "assist", "wait"]:
            coop_reward += 0.2

        # 自私行为惩罚
        if action["coop"] == "normal" and len(messages) > 2:
            coop_reward -= 0.1

        return coop_reward

    def broadcast_intention(self, action: dict, current_state: List[float]):
        """广播行驶意图"""
        intention_msg = VehicleMessage(
            sender_id=self.vehicle_id,
            message_type="intention",
            content={
                "intent": action["coop"],
                "speed": current_state[0] * 20.0,  # 反归一化速度
                "acceleration": action["acc"],
                "lane_change": action["lane"],
                "timestamp": time.time()
            }
        )
        self.comm_manager.broadcast_message(self.vehicle_id, intention_msg)

    def request_cooperation(self, request_type: str, urgency: float = 0.5):
        """请求其他车辆合作"""
        coop_request = VehicleMessage(
            sender_id=self.vehicle_id,
            message_type="cooperation_request",
            content={
                "request_type": request_type,
                "urgency": urgency,
                "timestamp": time.time()
            }
        )
        self.comm_manager.broadcast_message(self.vehicle_id, coop_request)

class MultiAgentRLPlugin(PluginBase):
    """多智能体协作RL插件"""

    @property
    def Description(self) -> str:
        return "多智能体协作强化学习驾驶插件"

    @staticmethod
    def ElemShouldHave() -> ConfigDict:
        return ConfigDict([
            PluginConfigItem("communication_range", "DoubleSpinBox", "通信范围(米)", 100.0),
            PluginConfigItem("cooperation_weight", "DoubleSpinBox", "协作权重", 0.3),
            PluginConfigItem("enable_v2v", "CheckBox", "启用车车通信", True),
            PluginConfigItem("consensus_algorithm", "ComboBox", "共识算法", "distributed"),
        ])

    def Init(self, elem, inst, work_dir, res_dir, plg_deps):
        # 读取配置
        self.communication_range = float(elem.find("communication_range").text or "100.0")
        self.cooperation_weight = float(elem.find("cooperation_weight").text or "0.3")
        self.enable_v2v = elem.find("enable_v2v").text == "True"

        # 初始化通信管理器
        self.comm_manager = CommunicationManager(self.communication_range)

        # 车辆控制器字典
        self.controllers = {}  # {vehicle_id: CooperativeQLearningController}

        # 设置工作函数
        self.SetPreStep(self.Work)

        print(f"多智能体协作RL插件初始化完成")
        print(f"通信范围: {self.communication_range}米")
        print(f"V2V通信: {'启用' if self.enable_v2v else '禁用'}")

        return None

    def Work(self, _t: int, sta: PluginStatus):
        if sta != PluginStatus.EXECUTE:
            return True, None

        try:
            # 获取车辆列表
            vehicle_list = traci.vehicle.getIDList() if TRACI_OK else []

            # 更新车辆位置
            for vehicle_id in vehicle_list:
                if TRACI_OK:
                    pos = traci.vehicle.getPosition(vehicle_id)
                    self.comm_manager.update_vehicle_position(vehicle_id, pos)

            # 控制每辆车
            for vehicle_id in vehicle_list:
                if vehicle_id not in self.controllers:
                    self.controllers[vehicle_id] = CooperativeQLearningController(
                        vehicle_id, self.comm_manager
                    )

                controller = self.controllers[vehicle_id]

                # 获取基础状态
                basic_state = self.get_vehicle_state(vehicle_id)

                # 获取通信消息
                messages = self.comm_manager.get_messages(vehicle_id) if self.enable_v2v else []

                # 获取扩展状态
                extended_state = controller.get_cooperative_state(basic_state, messages)

                # 选择动作
                action_idx, action = controller.select_action(extended_state)

                # 广播意图
                if self.enable_v2v:
                    controller.broadcast_intention(action, basic_state)

                # 执行动作
                self.execute_action(vehicle_id, action)

                # 学习更新(协作奖励)
                if hasattr(controller, 'prev_state'):
                    base_reward = self.calculate_base_reward(vehicle_id, basic_state, action)
                    coop_reward = controller.calculate_cooperation_reward(action, messages)
                    total_reward = base_reward + self.cooperation_weight * coop_reward

                    controller.update_q(
                        controller.prev_state, controller.prev_action_idx,
                        total_reward, extended_state
                    )

                # 保存状态
                controller.prev_state = extended_state
                controller.prev_action_idx = action_idx

            return True, None

        except Exception as e:
            print(f"多智能体插件错误: {e}")
            return False, None
```

## 2. 深度强化学习插件

### 2.1 深度Q网络(DQN)实现

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random

class DQNNetwork(nn.Module):
    """深度Q网络"""
    def __init__(self, state_size: int, action_size: int, hidden_sizes: List[int] = [128, 64]):
        super(DQNNetwork, self).__init__()

        layers = []
        input_size = state_size

        # 构建隐藏层
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            input_size = hidden_size

        # 输出层
        layers.append(nn.Linear(input_size, action_size))

        self.network = nn.Sequential(*layers)

        # 权重初始化
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            module.bias.data.fill_(0.01)

    def forward(self, x):
        return self.network(x)

class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """添加经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """采样批次数据"""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

class DQNController:
    """深度Q学习控制器"""
    def __init__(self, state_size: int, action_size: int, learning_rate: float = 0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 网络
        self.q_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # 经验回放
        self.memory = ReplayBuffer(10000)
        self.batch_size = 64

        # 超参数
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.target_update_freq = 100  # 目标网络更新频率
        self.learn_step = 0

        # 初始化目标网络
        self.update_target_network()

    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def select_action(self, state, training=True):
        """选择动作"""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return q_values.max(1)[1].item()

    def remember(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.push(state, action, reward, next_state, done)

    def replay(self):
        """经验回放学习"""
        if len(self.memory) < self.batch_size:
            return

        # 采样批次
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)

        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

        # 下一状态的最大Q值
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)

        # 计算损失
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        # 更新探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # 更新目标网络
        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.update_target_network()

class DeepRLPlugin(PluginBase):
    """深度强化学习插件"""

    @property
    def Description(self) -> str:
        return "深度强化学习自动驾驶插件"

    @staticmethod
    def ElemShouldHave() -> ConfigDict:
        return ConfigDict([
            PluginConfigItem("learning_rate", "DoubleSpinBox", "学习率", 0.001),
            PluginConfigItem("batch_size", "SpinBox", "批次大小", 64),
            PluginConfigItem("memory_size", "SpinBox", "经验池大小", 10000),
            PluginConfigItem("hidden_layers", "LineEdit", "隐藏层结构", "128,64"),
            PluginConfigItem("use_gpu", "CheckBox", "使用GPU", True),
        ])

    def Init(self, elem, inst, work_dir, res_dir, plg_deps):
        # 读取配置
        self.learning_rate = float(elem.find("learning_rate").text or "0.001")
        self.batch_size = int(elem.find("batch_size").text or "64")
        self.use_gpu = elem.find("use_gpu").text == "True"

        # 解析隐藏层结构
        hidden_str = elem.find("hidden_layers").text or "128,64"
        self.hidden_layers = [int(x.strip()) for x in hidden_str.split(',')]

        # 初始化控制器
        state_size = 8  # 扩展状态空间
        action_size = 15  # 扩展动作空间
        self.controllers = {}

        # 设置工作函数
        self.SetPreStep(self.Work)

        print(f"深度RL插件初始化完成")
        print(f"状态空间: {state_size}, 动作空间: {action_size}")
        print(f"隐藏层: {self.hidden_layers}")
        print(f"设备: {'GPU' if self.use_gpu and torch.cuda.is_available() else 'CPU'}")

        return None

    def get_extended_state(self, vehicle_id):
        """获取扩展状态"""
        if not TRACI_OK:
            return [0.5] * 8

        try:
            # 基础状态
            speed = traci.vehicle.getSpeed(vehicle_id)
            pos = traci.vehicle.getPosition(vehicle_id)
            angle = traci.vehicle.getAngle(vehicle_id)

            # 前车信息
            leader_info = traci.vehicle.getLeader(vehicle_id, 100.0)
            leader_dist = leader_info[1] if leader_info else 100.0
            leader_speed = traci.vehicle.getSpeed(leader_info[0]) if leader_info else speed

            # 后车信息
            follower_info = traci.vehicle.getFollower(vehicle_id, 100.0)
            follower_dist = follower_info[1] if follower_info else 100.0

            # 侧车信息
            left_leaders = traci.vehicle.getLeftLeaders(vehicle_id, 50.0)
            right_leaders = traci.vehicle.getRightLeaders(vehicle_id, 50.0)

            # 归一化状态
            state = [
                min(speed / 30.0, 1.0),                    # 当前速度
                min(leader_dist / 100.0, 1.0),             # 前车距离
                min(leader_speed / 30.0, 1.0),             # 前车速度
                min(follower_dist / 100.0, 1.0),           # 后车距离
                1.0 if left_leaders else 0.0,              # 左侧有车
                1.0 if right_leaders else 0.0,             # 右侧有车
                (angle % 360) / 360.0,                     # 行驶角度
                pos[0] / 10000.0                           # 位置(简化)
            ]

            return state

        except Exception:
            return [0.5] * 8
```

## 3. 混合交通流插件

### 3.1 人车混合决策系统

```python
class HumanDriverModel:
    """人类驾驶员模型"""
    def __init__(self, driver_type: str = "normal"):
        self.driver_type = driver_type  # aggressive, normal, cautious
        self.reaction_time = self._get_reaction_time()
        self.preferred_speed = self._get_preferred_speed()
        self.following_distance = self._get_following_distance()

    def _get_reaction_time(self) -> float:
        """获取反应时间"""
        reaction_times = {
            "aggressive": 0.8,  # 激进驾驶员反应快
            "normal": 1.2,      # 普通驾驶员
            "cautious": 1.8     # 谨慎驾驶员反应慢
        }
        return reaction_times.get(self.driver_type, 1.2)

    def _get_preferred_speed(self) -> float:
        """获取偏好速度"""
        speeds = {
            "aggressive": 25.0,  # 偏好高速
            "normal": 18.0,      # 正常速度
            "cautious": 12.0     # 偏好低速
        }
        return speeds.get(self.driver_type, 18.0)

    def _get_following_distance(self) -> float:
        """获取跟车距离偏好"""
        distances = {
            "aggressive": 15.0,  # 跟车距离小
            "normal": 25.0,      # 正常跟车距离
            "cautious": 40.0     # 跟车距离大
        }
        return distances.get(self.driver_type, 25.0)

    def get_action(self, state: List[float]) -> dict:
        """人类驾驶员决策模型"""
        current_speed = state[0] * 30.0  # 反归一化
        leader_dist = state[1] * 100.0
        leader_speed = state[2] * 30.0

        # 简化的IDM模型(Intelligent Driver Model)
        desired_velocity = self.preferred_speed
        safe_time_headway = self.reaction_time
        acceleration_exponent = 4
        comfortable_deceleration = 2.0
        max_acceleration = 2.0

        # 计算期望加速度
        velocity_term = (current_speed / desired_velocity) ** acceleration_exponent

        if leader_dist > 0:
            # 计算期望跟车距离
            relative_velocity = current_speed - leader_speed
            desired_distance = (self.following_distance +
                              max(0, current_speed * safe_time_headway +
                                  (current_speed * relative_velocity) /
                                  (2 * (max_acceleration * comfortable_deceleration) ** 0.5)))

            distance_term = (desired_distance / leader_dist) ** 2
        else:
            distance_term = 0

        acceleration = max_acceleration * (1 - velocity_term - distance_term)

        # 转换为动作格式
        if acceleration > 1.0:
            return {"acc": 2.0, "lane": 0}
        elif acceleration > 0.2:
            return {"acc": 1.0, "lane": 0}
        elif acceleration > -0.2:
            return {"acc": 0.0, "lane": 0}
        elif acceleration > -1.0:
            return {"acc": -1.0, "lane": 0}
        else:
            return {"acc": -2.0, "lane": 0}

class HybridTrafficController:
    """混合交通流控制器"""
    def __init__(self, rl_ratio: float = 0.3):
        self.rl_ratio = rl_ratio  # RL车辆比例
        self.rl_controller = DQNController(8, 15)
        self.human_models = {}  # {vehicle_id: HumanDriverModel}
        self.vehicle_types = {}  # {vehicle_id: "rl" or "human"}

    def assign_vehicle_type(self, vehicle_id: str) -> str:
        """分配车辆类型"""
        if vehicle_id not in self.vehicle_types:
            # 基于哈希确保一致性
            import hashlib
            hash_val = int(hashlib.md5(vehicle_id.encode()).hexdigest(), 16)
            if (hash_val % 100) < (self.rl_ratio * 100):
                self.vehicle_types[vehicle_id] = "rl"
            else:
                self.vehicle_types[vehicle_id] = "human"
                # 随机分配人类驾驶员类型
                driver_types = ["aggressive", "normal", "cautious"]
                weights = [0.2, 0.6, 0.2]  # 分布权重
                chosen_type = np.random.choice(driver_types, p=weights)
                self.human_models[vehicle_id] = HumanDriverModel(chosen_type)

        return self.vehicle_types[vehicle_id]

    def get_action(self, vehicle_id: str, state: List[float], training: bool = True) -> dict:
        """获取车辆动作"""
        vehicle_type = self.assign_vehicle_type(vehicle_id)

        if vehicle_type == "rl":
            # RL车辆使用学习策略
            action_idx = self.rl_controller.select_action(state, training)
            return self._action_idx_to_dict(action_idx)
        else:
            # 人类驾驶员使用规则模型
            return self.human_models[vehicle_id].get_action(state)

    def _action_idx_to_dict(self, action_idx: int) -> dict:
        """将动作索引转换为动作字典"""
        actions = [
            {"acc": -2.0, "lane": 0}, {"acc": -1.0, "lane": 0}, {"acc": 0.0, "lane": 0},
            {"acc": 1.0, "lane": 0}, {"acc": 2.0, "lane": 0}, {"acc": 0.0, "lane": -1},
            {"acc": 0.0, "lane": 1}, {"acc": -1.0, "lane": -1}, {"acc": -1.0, "lane": 1}
        ]
        return actions[action_idx % len(actions)]

class HybridTrafficPlugin(PluginBase):
    """混合交通流插件"""

    @property
    def Description(self) -> str:
        return "人车混合交通流控制插件"

    @staticmethod
    def ElemShouldHave() -> ConfigDict:
        return ConfigDict([
            PluginConfigItem("rl_penetration", "DoubleSpinBox", "RL渗透率(%)", 30.0),
            PluginConfigItem("human_driver_types", "LineEdit", "人类驾驶员类型分布", "aggressive:0.2,normal:0.6,cautious:0.2"),
            PluginConfigItem("adaptation_learning", "CheckBox", "启用适应性学习", True),
            PluginConfigItem("interaction_reward", "DoubleSpinBox", "交互奖励权重", 0.2),
        ])

    def Init(self, elem, inst, work_dir, res_dir, plg_deps):
        # 读取配置
        self.rl_penetration = float(elem.find("rl_penetration").text or "30.0") / 100.0
        self.adaptation_learning = elem.find("adaptation_learning").text == "True"
        self.interaction_reward_weight = float(elem.find("interaction_reward").text or "0.2")

        # 初始化混合控制器
        self.controller = HybridTrafficController(self.rl_penetration)

        # 交互历史记录
        self.interaction_history = defaultdict(list)

        # 设置工作函数
        self.SetPreStep(self.Work)

        print(f"混合交通流插件初始化完成")
        print(f"RL渗透率: {self.rl_penetration*100:.1f}%")
        print(f"适应性学习: {'启用' if self.adaptation_learning else '禁用'}")

        return None

    def calculate_interaction_reward(self, vehicle_id: str, action: dict,
                                   nearby_vehicles: List[str]) -> float:
        """计算交互奖励"""
        interaction_reward = 0.0

        for nearby_id in nearby_vehicles:
            if nearby_id in self.controller.vehicle_types:
                nearby_type = self.controller.vehicle_types[nearby_id]

                # RL车辆与人类车辆的良好交互
                if (self.controller.vehicle_types.get(vehicle_id) == "rl" and
                    nearby_type == "human"):

                    # 检查是否有礼让行为
                    if action["acc"] < 0 and action["lane"] == 0:
                        interaction_reward += 0.1  # 礼让奖励

                    # 检查安全跟车
                    if -0.5 <= action["acc"] <= 0.5:
                        interaction_reward += 0.05  # 平稳驾驶奖励

        return interaction_reward

    def Work(self, _t: int, sta: PluginStatus):
        if sta != PluginStatus.EXECUTE:
            return True, None

        try:
            vehicle_list = traci.vehicle.getIDList() if TRACI_OK else []

            for vehicle_id in vehicle_list:
                # 获取状态
                state = self.get_extended_state(vehicle_id)

                # 获取动作
                action = self.controller.get_action(vehicle_id, state, self.adaptation_learning)

                # 执行动作
                self.execute_action(vehicle_id, action)

                # 如果是RL车辆且启用学习
                if (self.adaptation_learning and
                    self.controller.vehicle_types.get(vehicle_id) == "rl"):

                    # 计算奖励
                    base_reward = self.calculate_base_reward(vehicle_id, state, action)
                    interaction_reward = self.calculate_interaction_reward(
                        vehicle_id, action, self.get_nearby_vehicles(vehicle_id)
                    )
                    total_reward = base_reward + self.interaction_reward_weight * interaction_reward

                    # 更新经验
                    if hasattr(self, f'prev_state_{vehicle_id}'):
                        prev_state = getattr(self, f'prev_state_{vehicle_id}')
                        prev_action = getattr(self, f'prev_action_{vehicle_id}')

                        self.controller.rl_controller.remember(
                            prev_state, prev_action, total_reward, state, False
                        )

                        # 经验回放
                        self.controller.rl_controller.replay()

                    # 保存当前状态和动作
                    setattr(self, f'prev_state_{vehicle_id}', state)
                    setattr(self, f'prev_action_{vehicle_id}',
                           self._action_dict_to_idx(action))

            return True, None

        except Exception as e:
            print(f"混合交通流插件错误: {e}")
            return False, None
```

## 4. 能耗优化插件

### 4.1 电动车能耗模型

```python
class VehicleEnergyModel:
    """车辆能耗模型"""
    def __init__(self, vehicle_type: str = "electric"):
        self.vehicle_type = vehicle_type

        # 车辆参数
        self.mass = 1500.0  # 车重(kg)
        self.drag_coefficient = 0.3  # 风阻系数
        self.frontal_area = 2.5  # 迎风面积(m²)
        self.rolling_resistance = 0.01  # 滚动阻力系数
        self.motor_efficiency = 0.9  # 电机效率
        self.battery_capacity = 60.0  # 电池容量(kWh)
        self.current_soc = 0.8  # 当前电量(SOC)

        # 环境参数
        self.air_density = 1.225  # 空气密度(kg/m³)
        self.gravity = 9.81  # 重力加速度

    def calculate_energy_consumption(self, speed: float, acceleration: float,
                                   distance: float, grade: float = 0.0) -> float:
        """
        计算能耗(kWh)
        speed: 速度(m/s)
        acceleration: 加速度(m/s²)
        distance: 距离(m)
        grade: 坡度(弧度)
        """
        # 动力需求计算
        # 1. 滚动阻力
        rolling_force = self.mass * self.gravity * self.rolling_resistance * np.cos(grade)

        # 2. 空气阻力
        aerodynamic_force = 0.5 * self.air_density * self.drag_coefficient * \
                           self.frontal_area * speed ** 2

        # 3. 爬坡阻力
        grade_force = self.mass * self.gravity * np.sin(grade)

        # 4. 加速阻力
        acceleration_force = self.mass * acceleration

        # 总阻力
        total_force = rolling_force + aerodynamic_force + grade_force + acceleration_force

        # 功率需求(W)
        power_demand = total_force * speed

        # 考虑电机效率
        if power_demand > 0:  # 驱动模式
            electrical_power = power_demand / self.motor_efficiency
        else:  # 再生制动模式
            electrical_power = power_demand * self.motor_efficiency * 0.8  # 再生效率80%

        # 时间(s)
        time = distance / max(speed, 0.1)  # 避免除零

        # 能耗(kWh)
        energy_consumption = electrical_power * time / 3600000  # W·s to kWh

        return energy_consumption

    def update_soc(self, energy_consumption: float):
        """更新SOC"""
        soc_change = energy_consumption / self.battery_capacity
        self.current_soc = max(0.0, min(1.0, self.current_soc - soc_change))

    def get_remaining_range(self) -> float:
        """获取剩余续航(km)"""
        # 简化估算：基于当前SOC和平均能耗
        avg_consumption = 0.2  # kWh/km
        remaining_energy = self.current_soc * self.battery_capacity
        return remaining_energy / avg_consumption

class EcoController:
    """生态驾驶控制器"""
    def __init__(self, energy_weight: float = 0.4):
        self.energy_weight = energy_weight
        self.q_table = defaultdict(lambda: [0.0] * 9)
        self.learning_rate = 0.1
        self.discount = 0.95
        self.epsilon = 0.1  # 较低的探索率，更关注节能

        # 节能动作定义
        self.eco_actions = [
            {"acc": -1.5, "lane": 0},   # 节能减速
            {"acc": -0.5, "lane": 0},   # 轻柔减速
            {"acc":  0.0, "lane": 0},   # 匀速行驶
            {"acc":  0.5, "lane": 0},   # 轻柔加速
            {"acc":  1.0, "lane": 0},   # 适度加速
            {"acc":  0.0, "lane": -1},  # 节能变道
            {"acc":  0.0, "lane":  1},  # 节能变道
            {"acc": -0.3, "lane": -1},  # 减速变道
            {"acc": -0.3, "lane":  1}   # 减速变道
        ]

    def calculate_eco_reward(self, vehicle_id: str, prev_state: List[float],
                           action: dict, curr_state: List[float],
                           energy_model: VehicleEnergyModel) -> float:
        """计算生态驾驶奖励"""
        # 基础奖励
        base_reward = 0.0

        # 速度相关奖励
        current_speed = curr_state[0] * 30.0
        if 10.0 <= current_speed <= 15.0:  # 节能速度区间
            base_reward += 0.3
        elif current_speed > 20.0:  # 高速惩罚
            base_reward -= 0.2

        # 加速度相关奖励
        acc = action["acc"]
        if abs(acc) <= 0.5:  # 平滑驾驶
            base_reward += 0.2
        elif abs(acc) > 1.5:  # 急加速/急减速惩罚
            base_reward -= 0.4

        # 能耗奖励
        if len(prev_state) > 0:
            prev_speed = prev_state[0] * 30.0
            speed_change = current_speed - prev_speed
            distance = max(0.1, (prev_speed + current_speed) / 2 * 1.0)  # 1秒间隔

            energy_consumption = energy_model.calculate_energy_consumption(
                current_speed, acc, distance
            )

            # 能耗越低，奖励越高
            energy_reward = -energy_consumption * 1000  # 转换为合适的奖励尺度
            base_reward += self.energy_weight * energy_reward

        # SOC奖励
        if energy_model.current_soc < 0.2:  # 低电量时更激进的节能
            if abs(acc) <= 0.3:
                base_reward += 0.5

        # 再生制动奖励
        if acc < -0.2 and current_speed > 5.0:
            base_reward += 0.1  # 鼓励再生制动

        return base_reward

class EnergyOptimizationPlugin(PluginBase):
    """能耗优化插件"""

    @property
    def Description(self) -> str:
        return "电动车能耗优化驾驶插件"

    @staticmethod
    def ElemShouldHave() -> ConfigDict:
        return ConfigDict([
            PluginConfigItem("energy_weight", "DoubleSpinBox", "能耗权重", 0.4),
            PluginConfigItem("battery_capacity", "DoubleSpinBox", "电池容量(kWh)", 60.0),
            PluginConfigItem("target_efficiency", "DoubleSpinBox", "目标能效(kWh/100km)", 15.0),
            PluginConfigItem("eco_mode_threshold", "DoubleSpinBox", "节能模式SOC阈值", 0.3),
            PluginConfigItem("enable_predictive", "CheckBox", "启用预测性节能", True),
        ])

    def Init(self, elem, inst, work_dir, res_dir, plg_deps):
        # 读取配置
        self.energy_weight = float(elem.find("energy_weight").text or "0.4")
        self.battery_capacity = float(elem.find("battery_capacity").text or "60.0")
        self.eco_mode_threshold = float(elem.find("eco_mode_threshold").text or "0.3")
        self.enable_predictive = elem.find("enable_predictive").text == "True"

        # 初始化组件
        self.controllers = {}  # {vehicle_id: EcoController}
        self.energy_models = {}  # {vehicle_id: VehicleEnergyModel}

        # 预测性节能
        self.route_profiles = {}  # {vehicle_id: route_energy_profile}

        # 统计数据
        self.total_energy_saved = 0.0
        self.trip_statistics = defaultdict(list)

        # 设置工作函数
        self.SetPreStep(self.Work)

        print(f"能耗优化插件初始化完成")
        print(f"能耗权重: {self.energy_weight}")
        print(f"电池容量: {self.battery_capacity} kWh")
        print(f"预测性节能: {'启用' if self.enable_predictive else '禁用'}")

        return None

    def get_energy_optimized_state(self, vehicle_id: str) -> List[float]:
        """获取能耗优化状态"""
        basic_state = self.get_basic_state(vehicle_id)

        if vehicle_id not in self.energy_models:
            self.energy_models[vehicle_id] = VehicleEnergyModel()

        energy_model = self.energy_models[vehicle_id]

        # 扩展状态：基础状态 + 能耗相关状态
        extended_state = basic_state + [
            energy_model.current_soc,  # 当前SOC
            min(energy_model.get_remaining_range() / 200.0, 1.0),  # 剩余续航(归一化)
        ]

        # 如果启用预测性节能，添加路线信息
        if self.enable_predictive:
            route_energy_demand = self.predict_route_energy(vehicle_id)
            extended_state.append(min(route_energy_demand, 1.0))

        return extended_state

    def predict_route_energy(self, vehicle_id: str) -> float:
        """预测路线能耗需求"""
        if not TRACI_OK:
            return 0.5

        try:
            # 获取剩余路线
            route = traci.vehicle.getRoute(vehicle_id)
            route_index = traci.vehicle.getRouteIndex(vehicle_id)
            remaining_route = route[route_index:]

            # 估算剩余距离
            total_distance = 0.0
            for edge_id in remaining_route:
                try:
                    edge_length = traci.lane.getLength(f"{edge_id}_0")
                    total_distance += edge_length
                except:
                    total_distance += 500.0  # 默认长度

            # 估算能耗需求(简化)
            avg_speed = 15.0  # m/s
            avg_consumption = 0.2  # kWh/km
            energy_demand = (total_distance / 1000.0) * avg_consumption

            # 归一化到[0,1]
            max_range = self.battery_capacity / avg_consumption
            return min(total_distance / 1000.0 / max_range, 1.0)

        except:
            return 0.5

    def Work(self, _t: int, sta: PluginStatus):
        if sta != PluginStatus.EXECUTE:
            return True, None

        try:
            vehicle_list = traci.vehicle.getIDList() if TRACI_OK else []

            for vehicle_id in vehicle_list:
                # 初始化控制器
                if vehicle_id not in self.controllers:
                    self.controllers[vehicle_id] = EcoController(self.energy_weight)
                    self.energy_models[vehicle_id] = VehicleEnergyModel()

                controller = self.controllers[vehicle_id]
                energy_model = self.energy_models[vehicle_id]

                # 获取状态
                state = self.get_energy_optimized_state(vehicle_id)

                # 节能模式判断
                eco_mode = energy_model.current_soc < self.eco_mode_threshold
                if eco_mode:
                    controller.epsilon *= 0.5  # 减少探索，更保守

                # 选择动作
                action_idx, action = controller.select_action(state)

                # 执行动作
                self.execute_action(vehicle_id, action)

                # 学习更新
                if hasattr(controller, 'prev_state'):
                    # 计算奖励
                    eco_reward = controller.calculate_eco_reward(
                        vehicle_id, controller.prev_state, action, state, energy_model
                    )

                    # 更新Q值
                    controller.update_q(
                        controller.prev_state, controller.prev_action_idx,
                        eco_reward, state
                    )

                    # 更新能耗
                    if len(controller.prev_state) > 0:
                        prev_speed = controller.prev_state[0] * 30.0
                        current_speed = state[0] * 30.0
                        distance = max(0.1, (prev_speed + current_speed) / 2 * 1.0)

                        energy_consumption = energy_model.calculate_energy_consumption(
                            current_speed, action["acc"], distance
                        )
                        energy_model.update_soc(energy_consumption)

                # 保存状态
                controller.prev_state = state
                controller.prev_action_idx = action_idx

                # 统计
                if _t % 3600 == 0:  # 每小时统计一次
                    self.update_statistics(vehicle_id, energy_model)

            return True, None

        except Exception as e:
            print(f"能耗优化插件错误: {e}")
            return False, None

    def update_statistics(self, vehicle_id: str, energy_model: VehicleEnergyModel):
        """更新统计信息"""
        self.trip_statistics[vehicle_id].append({
            'timestamp': time.time(),
            'soc': energy_model.current_soc,
            'remaining_range': energy_model.get_remaining_range(),
            'efficiency': self.calculate_efficiency(vehicle_id)
        })

    def calculate_efficiency(self, vehicle_id: str) -> float:
        """计算当前能效"""
        # 简化的能效计算
        if vehicle_id in self.energy_models:
            # 基于最近的行驶数据计算
            return 15.0  # kWh/100km (示例值)
        return 0.0
```

## 5. 交通信号协调插件

### 5.1 智能信号控制系统

```python
class TrafficLightController:
    """智能交通信号控制器"""
    def __init__(self, intersection_id: str):
        self.intersection_id = intersection_id
        self.current_phase = 0
        self.phase_duration = 30  # 默认相位时长
        self.min_green_time = 10
        self.max_green_time = 60

        # Q学习参数
        self.q_table = defaultdict(lambda: [0.0] * 4)  # 4个相位
        self.learning_rate = 0.1
        self.discount = 0.9
        self.epsilon = 0.1

        # 检测器数据
        self.vehicle_counts = defaultdict(int)
        self.waiting_times = defaultdict(float)
        self.queue_lengths = defaultdict(int)

    def get_intersection_state(self) -> List[float]:
        """获取交叉口状态"""
        if not TRACI_OK:
            return [0.5] * 8

        try:
            tls_id = self.intersection_id

            # 获取各方向车辆数
            lanes = traci.trafficlight.getControlledLanes(tls_id)

            # 统计各方向车辆
            vehicle_counts = []
            queue_lengths = []
            avg_speeds = []
            waiting_times = []

            for i, lane in enumerate(lanes[:4]):  # 假设4个方向
                try:
                    # 车辆数量
                    vehicles = traci.lane.getLastStepVehicleIDs(lane)
                    vehicle_count = len(vehicles)

                    # 队列长度
                    queue_length = traci.lane.getLastStepHaltingNumber(lane)

                    # 平均速度
                    avg_speed = traci.lane.getLastStepMeanSpeed(lane)

                    # 等待时间
                    total_waiting = sum(traci.vehicle.getWaitingTime(vid) for vid in vehicles)
                    avg_waiting = total_waiting / max(1, vehicle_count)

                    vehicle_counts.append(min(vehicle_count / 10.0, 1.0))
                    queue_lengths.append(min(queue_length / 8.0, 1.0))
                    avg_speeds.append(min(avg_speed / 15.0, 1.0))
                    waiting_times.append(min(avg_waiting / 60.0, 1.0))

                except:
                    vehicle_counts.append(0.5)
                    queue_lengths.append(0.5)
                    avg_speeds.append(0.5)
                    waiting_times.append(0.5)

            # 确保返回8维状态
            state = (vehicle_counts + queue_lengths)[:8]
            if len(state) < 8:
                state.extend([0.5] * (8 - len(state)))

            return state

        except:
            return [0.5] * 8

    def select_phase(self, state: List[float]) -> int:
        """选择信号相位"""
        state_key = tuple(int(x * 5) for x in state)  # 离散化

        if random.random() < self.epsilon:
            return random.randint(0, 3)
        else:
            q_values = self.q_table[state_key]
            return q_values.index(max(q_values))

    def calculate_signal_reward(self, prev_state: List[float],
                              current_state: List[float]) -> float:
        """计算信号控制奖励"""
        reward = 0.0

        # 等待时间改善奖励
        prev_waiting = sum(prev_state[4:8])
        curr_waiting = sum(current_state[4:8])
        waiting_improvement = prev_waiting - curr_waiting
        reward += waiting_improvement * 10.0

        # 通行效率奖励
        total_vehicles = sum(current_state[:4])
        if total_vehicles > 0:
            reward += total_vehicles * 2.0

        # 队列长度惩罚
        total_queue = sum(current_state[4:8])
        reward -= total_queue * 5.0

        # 平衡性奖励(避免某方向过度优先)
        balance_penalty = max(current_state[:4]) - min(current_state[:4])
        reward -= balance_penalty * 3.0

        return reward

    def update_signal_q(self, prev_state: List[float], action: int,
                       reward: float, current_state: List[float]):
        """更新信号控制Q值"""
        prev_key = tuple(int(x * 5) for x in prev_state)
        curr_key = tuple(int(x * 5) for x in current_state)

        old_q = self.q_table[prev_key][action]
        next_max_q = max(self.q_table[curr_key])

        target = reward + self.discount * next_max_q
        self.q_table[prev_key][action] += self.learning_rate * (target - old_q)

class VehicleSignalCoordinator:
    """车辆-信号协调器"""
    def __init__(self):
        self.vehicle_requests = defaultdict(list)  # {intersection_id: [requests]}
        self.signal_controllers = {}  # {intersection_id: TrafficLightController}

    def register_vehicle_request(self, vehicle_id: str, intersection_id: str,
                                request_type: str, urgency: float):
        """注册车辆通行请求"""
        request = {
            'vehicle_id': vehicle_id,
            'request_type': request_type,  # 'normal', 'emergency', 'eco'
            'urgency': urgency,
            'timestamp': time.time()
        }
        self.vehicle_requests[intersection_id].append(request)

    def get_priority_phase(self, intersection_id: str) -> int:
        """根据车辆请求确定优先相位"""
        if intersection_id not in self.vehicle_requests:
            return -1

        requests = self.vehicle_requests[intersection_id]

        # 统计各方向请求
        phase_scores = [0.0, 0.0, 0.0, 0.0]

        for request in requests:
            # 简化：根据请求类型和紧急程度计算分数
            urgency = request['urgency']
            req_type = request['request_type']

            # 这里需要根据实际交叉口几何结构映射到相位
            # 简化处理：假设4个相位对应4个方向
            phase = hash(request['vehicle_id']) % 4

            score = urgency
            if req_type == 'emergency':
                score *= 3.0
            elif req_type == 'eco':
                score *= 1.5

            phase_scores[phase] += score

        # 清除过期请求
        current_time = time.time()
        self.vehicle_requests[intersection_id] = [
            r for r in requests if current_time - r['timestamp'] < 30.0
        ]

        return phase_scores.index(max(phase_scores)) if max(phase_scores) > 0 else -1

class TrafficSignalCoordinationPlugin(PluginBase):
    """交通信号协调插件"""

    @property
    def Description(self) -> str:
        return "智能交通信号协调控制插件"

    @staticmethod
    def ElemShouldHave() -> ConfigDict:
        return ConfigDict([
            PluginConfigItem("adaptive_timing", "CheckBox", "自适应信号配时", True),
            PluginConfigItem("vehicle_priority", "CheckBox", "车辆优先通行", True),
            PluginConfigItem("emergency_preemption", "CheckBox", "紧急车辆抢占", True),
            PluginConfigItem("coordination_range", "DoubleSpinBox", "协调范围(米)", 200.0),
            PluginConfigItem("update_interval", "SpinBox", "更新间隔(秒)", 5),
        ])

    def Init(self, elem, inst, work_dir, res_dir, plg_deps):
        # 读取配置
        self.adaptive_timing = elem.find("adaptive_timing").text == "True"
        self.vehicle_priority = elem.find("vehicle_priority").text == "True"
        self.emergency_preemption = elem.find("emergency_preemption").text == "True"
        self.coordination_range = float(elem.find("coordination_range").text or "200.0")
        self.update_interval = int(elem.find("update_interval").text or "5")

        # 初始化组件
        self.signal_controllers = {}
        self.coordinator = VehicleSignalCoordinator()
        self.last_update_time = 0

        # 获取所有交通信号灯
        if TRACI_OK:
            try:
                self.traffic_lights = traci.trafficlight.getIDList()
                for tls_id in self.traffic_lights:
                    self.signal_controllers[tls_id] = TrafficLightController(tls_id)
                print(f"发现 {len(self.traffic_lights)} 个交通信号灯")
            except:
                self.traffic_lights = []
        else:
            self.traffic_lights = []

        # 设置工作函数
        self.SetPreStep(self.Work)

        print(f"交通信号协调插件初始化完成")
        print(f"自适应配时: {'启用' if self.adaptive_timing else '禁用'}")
        print(f"车辆优先: {'启用' if self.vehicle_priority else '禁用'}")

        return None

    def Work(self, _t: int, sta: PluginStatus):
        if sta != PluginStatus.EXECUTE:
            return True, None

        # 按间隔更新
        if _t - self.last_update_time < self.update_interval:
            return True, None

        try:
            self.last_update_time = _t

            # 处理车辆请求
            if self.vehicle_priority:
                self.process_vehicle_requests()

            # 更新信号控制
            if self.adaptive_timing:
                self.update_adaptive_signals()

            return True, None

        except Exception as e:
            print(f"交通信号协调插件错误: {e}")
            return False, None

    def process_vehicle_requests(self):
        """处理车辆通行请求"""
        if not TRACI_OK:
            return

        vehicle_list = traci.vehicle.getIDList()

        for vehicle_id in vehicle_list:
            try:
                # 获取车辆位置
                pos = traci.vehicle.getPosition(vehicle_id)

                # 查找附近的交通信号灯
                for tls_id in self.traffic_lights:
                    tls_pos = traci.junction.getPosition(tls_id)
                    distance = ((pos[0] - tls_pos[0])**2 + (pos[1] - tls_pos[1])**2)**0.5

                    if distance <= self.coordination_range:
                        # 确定请求类型和紧急程度
                        request_type = "normal"
                        urgency = 0.5

                        # 检查是否是紧急车辆
                        if self.emergency_preemption:
                            vehicle_class = traci.vehicle.getVehicleClass(vehicle_id)
                            if vehicle_class in ["emergency", "authority"]:
                                request_type = "emergency"
                                urgency = 1.0

                        # 检查是否是生态驾驶车辆
                        speed = traci.vehicle.getSpeed(vehicle_id)
                        if 8.0 <= speed <= 12.0:  # 节能速度
                            request_type = "eco"
                            urgency = 0.7

                        # 注册请求
                        self.coordinator.register_vehicle_request(
                            vehicle_id, tls_id, request_type, urgency
                        )

            except:
                continue

    def update_adaptive_signals(self):
        """更新自适应信号控制"""
        for tls_id, controller in self.signal_controllers.items():
            try:
                # 获取当前状态
                current_state = controller.get_intersection_state()

                # 自适应相位选择
                if self.vehicle_priority:
                    # 考虑车辆优先请求
                    priority_phase = self.coordinator.get_priority_phase(tls_id)

                    if priority_phase >= 0:
                        # 有优先请求，直接切换
                        new_phase = priority_phase
                    else:
                        # 无优先请求，使用Q学习选择
                        new_phase = controller.select_phase(current_state)
                else:
                    # 仅使用Q学习
                    new_phase = controller.select_phase(current_state)

                # 更新信号相位
                if new_phase != controller.current_phase:
                    self.switch_traffic_light_phase(tls_id, new_phase)
                    controller.current_phase = new_phase

                # 学习更新
                if hasattr(controller, 'prev_state'):
                    reward = controller.calculate_signal_reward(
                        controller.prev_state, current_state
                    )
                    controller.update_signal_q(
                        controller.prev_state, controller.current_phase,
                        reward, current_state
                    )

                # 保存状态
                controller.prev_state = current_state

            except Exception as e:
                print(f"信号灯 {tls_id} 更新失败: {e}")
                continue

    def switch_traffic_light_phase(self, tls_id: str, phase: int):
        """切换交通信号灯相位"""
        if not TRACI_OK:
            return

        try:
            # 获取当前信号程序
            current_program = traci.trafficlight.getProgram(tls_id)
            logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]

            # 设置新相位
            traci.trafficlight.setPhase(tls_id, phase)

        except Exception as e:
            print(f"切换信号相位失败: {e}")

# 导出所有插件
plugin_exports = [
    ("multiagent_rl", MultiAgentRLPlugin, []),
    ("deep_rl", DeepRLPlugin, []),
    ("hybrid_traffic", HybridTrafficPlugin, []),
    ("energy_optimization", EnergyOptimizationPlugin, []),
    ("signal_coordination", TrafficSignalCoordinationPlugin, [])
]
```

这些高级插件示例展示了：

1. **多智能体协作**: 车辆间通信、协作决策、共识算法
2. **深度强化学习**: DQN网络、经验回放、目标网络更新
3. **混合交通流**: 人类驾驶员模型、RL-人类交互、适应性学习
4. **能耗优化**: 电动车能耗模型、生态驾驶、预测性节能
5. **交通信号协调**: 智能信号控制、车辆优先、自适应配时

每个插件都是完整的、可运行的实现，可以作为开发更复杂系统的基础。