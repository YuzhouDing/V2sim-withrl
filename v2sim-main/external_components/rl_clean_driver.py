"""
RL plugin for AI vehicle controlling(no pre training) on v2sim platform
Yuzhou Ding 
2025/9/15
"""
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Any, Tuple, List, Dict
import random
import math
import pickle
from collections import defaultdict

from v2sim import CustomLocaleLib, TrafficInst
from v2sim.plugins import *
from v2sim.statistics import *

# SUMO接口
try:
    from v2sim.traffic.inst import traci
    TRACI_OK = True
except ImportError:
    TRACI_OK = False

# 本地化
_locale = CustomLocaleLib(["zh_CN", "en"])
_locale.SetLanguageLib("zh_CN",
    DESCRIPTION = "强化学习驾驶插件",
    INIT_SUCCESS = "RL插件初始化成功",
    VEHICLE_CONTROL = "RL控制器接管车辆: {0}",
    TRAINING_ON = "Q学习训练模式已启用",
    MODEL_SAVE = "模型已保存: {0}",
    MODEL_LOAD = "模型已加载: {0}"
)
_locale.SetLanguageLib("en",
    DESCRIPTION = "Clean RL Autonomous Driver Plugin",
    INIT_SUCCESS = "Clean RL Plugin initialized successfully",
    VEHICLE_CONTROL = "RL Controller taking control of vehicle: {0}",
    TRAINING_ON = "Q-Learning training mode enabled",
    MODEL_SAVE = "Model saved: {0}",
    MODEL_LOAD = "Model loaded: {0}"
)

class QLearningController:
    """Q学习控制器 -"""

    def __init__(self, learning_rate=0.1, discount=0.95, epsilon=1.0):
        # 超参数
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

        # Q表和访问计数
        self.q_table = defaultdict(lambda: [0.0] * 9)  # 9个动作
        self.visit_count = defaultdict(int)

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
        self.total_reward = 0.0
        self.action_count = 0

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

    def select_action(self, state_vector, training=True):
        """选择动作"""
        state_key = self.get_state_key(state_vector)
        self.visit_count[state_key] += 1

        if training and random.random() < self.epsilon:
            # 探索
            action_idx = random.randrange(9)
        else:
            # 利用
            q_values = self.q_table[state_key]
            max_q = max(q_values)
            # 随机选择最大Q值的动作（处理平局）
            best_actions = [i for i, q in enumerate(q_values) if q == max_q]
            action_idx = random.choice(best_actions)

        self.action_count += 1
        return action_idx, self.actions[action_idx]

    def update_q(self, state, action_idx, reward, next_state, done=False):
        """更新Q值"""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)

        old_q = self.q_table[state_key][action_idx]

        if done:
            target = reward
        else:
            next_max_q = max(self.q_table[next_state_key])
            target = reward + self.discount * next_max_q

        # Q学习更新
        self.q_table[state_key][action_idx] += self.learning_rate * (target - old_q)

        # 更新探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.total_reward += reward

class VehicleManager:
    """车辆管理器"""

    def __init__(self, controller):
        self.controller = controller
        self.controlled_vehicles = set()
        self.vehicle_states = {}
        self.vehicle_actions = {}

    def get_vehicle_state(self, vehicle_id):
        """获取车辆状态"""
        if not TRACI_OK:
            print(f"警告: TRACI不可用，返回默认状态给车辆 {vehicle_id}")
            return [0.5] * 6  # 默认中性状态

        try:
            # 基本信息
            speed = traci.vehicle.getSpeed(vehicle_id)
            pos = traci.vehicle.getPosition(vehicle_id)

            # 前车信息
            leader_info = traci.vehicle.getLeader(vehicle_id, 50.0)
            leader_dist = leader_info[1] if leader_info else 50.0
            leader_speed = traci.vehicle.getSpeed(leader_info[0]) if leader_info else speed

            # 交通灯
            tls_info = traci.vehicle.getNextTLS(vehicle_id)
            tls_dist = tls_info[0][2] if tls_info else 100.0
            tls_green = 1.0 if (tls_info and tls_info[0][3] == 'G') else 0.0

            # 归一化状态
            state = [
                min(speed / 20.0, 1.0),        # 速度
                min(leader_dist / 50.0, 1.0),  # 前车距离
                min(leader_speed / 20.0, 1.0), # 前车速度
                min(tls_dist / 100.0, 1.0),    # 信号灯距离
                tls_green,                      # 绿灯状态
                pos[0] / 1000.0                 # 位置（简化）
            ]

            return state

        except Exception:
            return [0.5, 1.0, 0.5, 1.0, 1.0, 0.0]

    def calculate_reward(self, prev_state, action, curr_state):
        """计算奖励"""
        reward = 0.0

        # 速度奖励 - 鼓励合理速度
        speed = curr_state[0] * 20.0
        if 8.0 <= speed <= 15.0:
            reward += 0.5
        elif speed < 3.0:
            reward -= 0.3

        # 安全奖励 - 保持安全距离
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

        # 遵守交通规则
        tls_dist = curr_state[3] * 100.0
        is_green = curr_state[4] > 0.5
        if not is_green and tls_dist < 20.0 and speed > 5.0:
            reward -= 0.5

        return reward

    def apply_action(self, vehicle_id, action):
        """执行动作"""
        if not TRACI_OK:
            print(f"警告: TRACI不可用，无法控制车辆 {vehicle_id}")
            return

        try:
            # 速度控制 - 使用更强制的控制方法
            current_speed = traci.vehicle.getSpeed(vehicle_id)
            new_speed = max(0.0, min(20.0, current_speed + action["acc"]))

            # 使用setSpeedMode和setSpeed的组合来确保控制生效
            traci.vehicle.setSpeedMode(vehicle_id, 0)  # 关闭所有安全检查，完全手动控制
            traci.vehicle.setSpeed(vehicle_id, new_speed)

            # 每100步输出一次详细控制信息
            if hasattr(self, '_debug_counter'):
                self._debug_counter += 1
            else:
                self._debug_counter = 1

            if self._debug_counter % 100 == 0:
                print(f"控制车辆 {vehicle_id}: {current_speed:.1f} -> {new_speed:.1f} m/s, 动作: {action}")

            # 变道控制（保守）
            if action["lane"] != 0 and random.random() < 0.05:  # 5%概率变道
                try:
                    lane = traci.vehicle.getLaneIndex(vehicle_id)
                    target_lane = lane + action["lane"]
                    if target_lane >= 0:
                        traci.vehicle.changeLane(vehicle_id, target_lane, 5.0)
                        if self._debug_counter % 100 == 0:
                            print(f"车辆 {vehicle_id} 变道: {lane} -> {target_lane}")
                except:
                    pass

        except Exception as e:
            print(f"动作执行失败: {e}")

class RLCleanDriverPlugin(PluginBase):
    """清洁版强化学习驾驶插件主类"""

    @property
    def Description(self) -> str:
        return _locale["DESCRIPTION"]

    @staticmethod
    def ElemShouldHave() -> ConfigDict:
        return ConfigDict([
            PluginConfigItem("enable_training", "CheckBox", "启用训练", True),
            PluginConfigItem("control_all_vehicles", "CheckBox", "控制所有车辆", True),
            PluginConfigItem("penetration_rate", "DoubleSpinBox", "自动驾驶渗透率(%)", 100.0),
            PluginConfigItem("target_vehicle_list", "LineEdit", "目标车辆ID列表", ""),
            PluginConfigItem("model_filename", "LineEdit", "模型文件名", "rl_clean.pkl"),
            PluginConfigItem("save_frequency", "SpinBox", "保存频率(秒)", 1800),
            PluginConfigItem("q_learning_rate", "DoubleSpinBox", "学习率", 0.1),
        ])

    def Init(self, elem: ET.Element, inst: TrafficInst, work_dir: Path, res_dir: Path, plg_deps: 'List[PluginBase]') -> object:
        """初始化插件"""

        # 读取配置
        self.enable_training = elem.find("enable_training").text == "True" if elem.find("enable_training") is not None else True
        self.control_all_vehicles = elem.find("control_all_vehicles").text == "True" if elem.find("control_all_vehicles") is not None else True
        self.penetration_rate = float(elem.find("penetration_rate").text) if elem.find("penetration_rate") is not None else 100.0
        self.target_vehicle_list = elem.find("target_vehicle_list").text if elem.find("target_vehicle_list") is not None else ""
        self.model_filename = elem.find("model_filename").text if elem.find("model_filename") is not None else "rl_clean.pkl"
        self.save_frequency = int(elem.find("save_frequency").text) if elem.find("save_frequency") is not None else 1800
        self.q_learning_rate = float(elem.find("q_learning_rate").text) if elem.find("q_learning_rate") is not None else 0.1

        # 初始化组件
        self.controller = QLearningController(learning_rate=self.q_learning_rate)
        self.vehicle_manager = VehicleManager(self.controller)

        # 解析目标车辆
        if self.target_vehicle_list.strip():
            self.target_vehicles = [v.strip() for v in self.target_vehicle_list.split(',')]
        else:
            self.target_vehicles = []

        # 渗透率相关
        self.selected_vehicles = set()  # 被选中用于RL控制的车辆
        self.all_vehicles_seen = set()  # 所有出现过的车辆

        # 状态跟踪
        self.prev_states = {}
        self.prev_actions = {}
        self.step_counter = 0
        self.last_save_step = 0

        # 文件路径
        self.work_dir = work_dir
        self.model_path = work_dir / self.model_filename

        # 加载模型
        if self.model_path.exists():
            self.load_model()

        # 设置处理器
        self.SetPreStep(self.Work)

        print(_locale["INIT_SUCCESS"])
        print(f"TRACI状态: {'可用' if TRACI_OK else '不可用'}")
        print(f"渗透率设置: {self.penetration_rate}%")
        print(f"控制所有车辆: {self.control_all_vehicles}")
        if self.enable_training:
            print(_locale["TRAINING_ON"])

        return None

    def _save_state(self) -> object:
        """保存插件状态"""
        current_penetration = 0.0
        if len(self.all_vehicles_seen) > 0:
            current_penetration = len(self.selected_vehicles) / len(self.all_vehicles_seen) * 100.0

        return {
            'step_counter': self.step_counter,
            'controlled_count': len(self.vehicle_manager.controlled_vehicles),
            'total_reward': self.controller.total_reward,
            'epsilon': self.controller.epsilon,
            'current_penetration_rate': current_penetration,
            'selected_vehicles_count': len(self.selected_vehicles),
            'total_vehicles_seen': len(self.all_vehicles_seen)
        }

    def _load_state(self, state: object) -> None:
        """加载插件状态"""
        if state:
            self.step_counter = state.get('step_counter', 0)
            self.controller.total_reward = state.get('total_reward', 0.0)
            self.controller.epsilon = state.get('epsilon', 1.0)

    def should_control(self, vehicle_id):
        """判断是否控制车辆 - 支持渗透率控制"""
        # 如果不是控制所有车辆模式，使用目标车辆列表
        if not self.control_all_vehicles:
            return vehicle_id in self.target_vehicles

        # 渗透率为100%时控制所有车辆
        if self.penetration_rate >= 100.0:
            return True

        # 记录所有出现的车辆
        self.all_vehicles_seen.add(vehicle_id)

        # 如果车辆已经在选中列表中，继续控制
        if vehicle_id in self.selected_vehicles:
            return True

        # 如果车辆不在选中列表中，检查是否需要添加
        if vehicle_id not in self.selected_vehicles:
            # 计算当前选中的车辆比例
            total_vehicles = len(self.all_vehicles_seen)
            selected_vehicles = len(self.selected_vehicles)
            current_rate = (selected_vehicles / total_vehicles * 100.0) if total_vehicles > 0 else 0.0

            # 如果当前比例低于目标渗透率，随机决定是否选中这辆车
            if current_rate < self.penetration_rate:
                # 使用车辆ID的哈希值作为随机种子，确保一致性
                import hashlib
                hash_value = int(hashlib.md5(vehicle_id.encode()).hexdigest(), 16)
                vehicle_random = (hash_value % 1000) / 10.0  # 0-99.9

                # 动态调整选择概率，使总体渗透率接近目标值
                needed_rate = self.penetration_rate - current_rate
                selection_probability = min(needed_rate * 2, 99.9)  # 最大99.9%

                if vehicle_random < selection_probability:
                    self.selected_vehicles.add(vehicle_id)
                    return True

        return False

    def save_model(self):
        """保存模型"""
        try:
            model_data = {
                'q_table': dict(self.controller.q_table),
                'epsilon': self.controller.epsilon,
                'total_reward': self.controller.total_reward,
                'action_count': self.controller.action_count
            }

            with open(self.model_path, 'wb') as f:
                pickle.dump(model_data, f)

            print(_locale["MODEL_SAVE"].format(self.model_path))
            return True
        except Exception as e:
            print(f"模型保存失败: {e}")
            return False

    def load_model(self):
        """加载模型"""
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)

            # 恢复Q表
            for state_key, q_values in model_data.get('q_table', {}).items():
                self.controller.q_table[state_key] = q_values

            self.controller.epsilon = model_data.get('epsilon', 0.1)
            self.controller.total_reward = model_data.get('total_reward', 0.0)
            self.controller.action_count = model_data.get('action_count', 0)

            print(_locale["MODEL_LOAD"].format(self.model_path))
            return True
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False

    def Work(self, _t: int, /, sta: PluginStatus) -> Tuple[bool, None]:
        """主工作函数"""
        if self.step_counter == 0:  # 第一次调用时输出状态信息
            print(f"插件Work函数首次被调用 - 时间: {_t}, 状态: {sta}")

        if sta != PluginStatus.EXECUTE:
            if self.step_counter < 10:  # 前10次调用时输出状态
                print(f"插件状态非EXECUTE: 时间{_t}, 状态: {sta}")
            return True, None

        try:
            self.step_counter += 1

            # 获取车辆列表
            if TRACI_OK:
                vehicle_list = traci.vehicle.getIDList()
            else:
                vehicle_list = []
                if self.step_counter % 1000 == 0:  # 每1000步提醒一次
                    print("警告: TRACI不可用，插件无法获取车辆列表")

            # 第一次运行时输出车辆数量
            if self.step_counter == 1:
                print(f"插件开始运行，发现 {len(vehicle_list)} 辆车")
            elif self.step_counter % 1800 == 0:  # 每30分钟输出一次
                print(f"步数: {self.step_counter}, 当前车辆数: {len(vehicle_list)}")

            controlled_count = 0
            for vehicle_id in vehicle_list:
                if not self.should_control(vehicle_id):
                    continue

                controlled_count += 1

                # 标记控制
                if vehicle_id not in self.vehicle_manager.controlled_vehicles:
                    self.vehicle_manager.controlled_vehicles.add(vehicle_id)
                    print(_locale["VEHICLE_CONTROL"].format(vehicle_id))

                # 获取状态
                current_state = self.vehicle_manager.get_vehicle_state(vehicle_id)

                # 学习更新
                if self.enable_training and vehicle_id in self.prev_states:
                    prev_state = self.prev_states[vehicle_id]
                    prev_action_idx, prev_action = self.prev_actions[vehicle_id]

                    reward = self.vehicle_manager.calculate_reward(
                        prev_state, prev_action, current_state
                    )

                    self.controller.update_q(
                        prev_state, prev_action_idx, reward, current_state
                    )

                # 选择动作
                action_idx, action = self.controller.select_action(
                    current_state, self.enable_training
                )

                # 执行动作
                self.vehicle_manager.apply_action(vehicle_id, action)

                # 保存状态
                self.prev_states[vehicle_id] = current_state
                self.prev_actions[vehicle_id] = (action_idx, action)

            # 实时统计这一步的控制情况
            if self.step_counter == 1 or self.step_counter % 1800 == 0:
                current_penetration = 0.0
                if len(self.all_vehicles_seen) > 0:
                    current_penetration = len(self.selected_vehicles) / len(self.all_vehicles_seen) * 100.0
                print(f"步数 {self.step_counter}: 本步控制 {controlled_count}/{len(vehicle_list)} 辆车")
                print(f"渗透率状态 - 目标: {self.penetration_rate:.1f}%, 实际: {current_penetration:.1f}%, "
                        f"总控制车辆: {len(self.selected_vehicles)}/{len(self.all_vehicles_seen)}")

            if (self.enable_training and
                self.step_counter - self.last_save_step >= self.save_frequency):
                self.save_model()
                self.last_save_step = self.step_counter

            return True, None

        except Exception as e:
            print(f"插件运行错误: {e}")
            return False, None

class RLCleanStatistics(StaBase):
    """清洁版RL统计项"""

    @property
    def Description(self) -> str:
        return "清洁版RL驾驶统计"

    def __init__(self, name: str, path: str, items: List[str], tinst: TrafficInst,
                plugins: Dict[str, PluginBase], precision: Dict[str, int]={}, compress: bool=True):
        super().__init__(name, path, items, tinst, plugins, precision, compress)

        self.rl_plugin = None
        for plugin in plugins.values():
            if isinstance(plugin, RLCleanDriverPlugin):
                self.rl_plugin = plugin
                break

    def GetData(self, inst: TrafficInst, plugins: Dict[str, PluginBase]) -> Iterable[Any]:
        """获取数据"""
        if self.rl_plugin is None:
            return [0, 0, 0.0, 1.0]

        return [
            len(self.rl_plugin.vehicle_manager.controlled_vehicles),  # 控制车辆数
            self.rl_plugin.step_counter,                             # 步数
            self.rl_plugin.controller.total_reward,                  # 总奖励
            self.rl_plugin.controller.epsilon                        # 探索率
        ]

"""
导出设置
"""
plugin_exports = ("rl_clean", RLCleanDriverPlugin, [])
sta_exports = ("rl_clean_stats", RLCleanStatistics)