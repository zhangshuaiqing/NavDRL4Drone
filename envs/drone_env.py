"""
无人机深度强化学习环境模型
基于OpenAI Gym接口设计
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


class DroneNavigationEnv(gym.Env):
    """
    无人机自主导航环境
    该环境模拟无人机在2D空间中的导航任务，包括障碍物避免和目标点到达
    """
    
    def __init__(self, 
                 map_size=10.0, 
                 target_radius=0.5,
                 drone_size=0.3,
                 max_steps=1000,
                 initial_pos=None,
                 target_pos=None,
                 obstacles=None):
        super(DroneNavigationEnv, self).__init__()
        
        # 环境参数
        self.map_size = map_size  # 地图大小 (正方形)
        self.target_radius = target_radius  # 目标点半径
        self.drone_size = drone_size  # 无人机大小
        self.max_steps = max_steps  # 最大步数
        self.initial_pos = initial_pos if initial_pos is not None else np.array([1.0, 1.0])
        self.target_pos = target_pos if target_pos is not None else np.array([map_size-1, map_size-1])
        
        # 障碍物设置 (默认为4个角落的障碍物)
        if obstacles is None:
            self.obstacles = [
                {'pos': np.array([3.0, 3.0]), 'size': 1.0},
                {'pos': np.array([7.0, 2.0]), 'size': 1.5},
                {'pos': np.array([2.0, 7.0]), 'size': 1.2},
                {'pos': np.array([6.0, 6.0]), 'size': 0.8}
            ]
        else:
            self.obstacles = obstacles
            
        # 动作空间: [vx, vy] - 无人机在x和y方向上的速度
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        # 观测空间: [x, y, vx, vy, target_x, target_y] + 障碍物信息
        obs_dim = 4 + 2 + 2 * len(self.obstacles)  # 位置、速度、目标位置、障碍物位置
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # 初始化无人机状态
        self.reset()
        
    def reset(self):
        """重置环境状态"""
        self.drone_pos = self.initial_pos.copy()
        self.drone_vel = np.array([0.0, 0.0])
        self.current_step = 0
        self.done = False
        
        return self._get_observation()
    
    def _get_observation(self):
        """获取当前观测值"""
        # 基本状态: 位置和速度
        obs = np.concatenate([
            self.drone_pos,
            self.drone_vel,
            self.target_pos - self.drone_pos  # 相对目标位置
        ])
        
        # 添加障碍物相对位置
        for obs_info in self.obstacles:
            obs = np.concatenate([obs, obs_info['pos'] - self.drone_pos])
            
        return obs
    
    def step(self, action):
        """执行一步动作"""
        if self.done:
            raise ValueError("环境已结束，请先调用reset()")
        
        # 更新无人机速度和位置
        self.drone_vel = action  # 直接使用动作作为速度
        self.drone_pos += self.drone_vel * 0.1  # 时间步长0.1
        
        # 确保无人机在地图范围内
        self.drone_pos = np.clip(self.drone_pos, 0, self.map_size)
        
        # 检查碰撞
        reward = 0
        collision = False
        
        # 检查与障碍物的碰撞
        for obs_info in self.obstacles:
            dist_to_obs = np.linalg.norm(self.drone_pos - obs_info['pos'])
            if dist_to_obs <= (self.drone_size + obs_info['size'] / 2):
                collision = True
                reward -= 10  # 碰撞惩罚
                break
        
        # 计算与目标的距离奖励
        dist_to_target = np.linalg.norm(self.drone_pos - self.target_pos)
        
        # 如果到达目标
        if dist_to_target <= self.target_radius:
            reward += 100  # 到达目标奖励
            self.done = True
        elif collision:
            reward -= 10  # 碰撞惩罚
            self.done = True
        else:
            # 距离奖励：越接近目标奖励越高
            reward += max(0, (self.map_size - dist_to_target) / self.map_size)
        
        # 步数过多则结束
        self.current_step += 1
        if self.current_step >= self.max_steps:
            self.done = True
            reward -= 5  # 超时惩罚
        
        # 准备返回值
        observation = self._get_observation()
        info = {
            'distance_to_target': dist_to_target,
            'collision': collision,
            'step': self.current_step
        }
        
        return observation, reward, self.done, info
    
    def render(self, mode='human'):
        """渲染环境状态"""
        if mode == 'human':
            plt.ion()  # 开启交互模式
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
            
            # 绘制边界
            ax.set_xlim(0, self.map_size)
            ax.set_ylim(0, self.map_size)
            ax.set_aspect('equal')
            
            # 绘制障碍物
            for obs_info in self.obstacles:
                square = Rectangle(
                    (obs_info['pos'][0] - obs_info['size']/2, obs_info['pos'][1] - obs_info['size']/2),
                    obs_info['size'], obs_info['size'],
                    linewidth=1, color='red', fill=True
                )
                ax.add_patch(square)
            
            # 绘制目标点
            target_circle = plt.Circle(
                (self.target_pos[0], self.target_pos[1]),
                self.target_radius,
                color='green', fill=True, alpha=0.5
            )
            ax.add_patch(target_circle)
            
            # 绘制无人机
            drone_circle = plt.Circle(
                (self.drone_pos[0], self.drone_pos[1]),
                self.drone_size,
                color='blue', fill=False, linewidth=2
            )
            ax.add_patch(drone_circle)
            
            # 绘制无人机速度向量
            ax.arrow(
                self.drone_pos[0], self.drone_pos[1],
                self.drone_vel[0]*0.5, self.drone_vel[1]*0.5,
                head_width=0.1, head_length=0.1, fc='blue', ec='blue'
            )
            
            plt.title(f'Drone Navigation Environment - Step: {self.current_step}')
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.draw()
            plt.pause(0.001)  # 短暂停留以便更新
            plt.close(fig)  # 关闭图形以避免内存泄漏


# 简单测试函数
def test_environment():
    """测试环境是否正常工作"""
    env = DroneNavigationEnv()
    obs = env.reset()
    print(f"初始观测: {obs}")
    
    # 随机动作测试
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        print(f"步骤 {i}: 动作={action}, 奖励={reward}, 完成={done}, 信息={info}")
        if done:
            break
    
    env.render()
    print("环境测试完成")


if __name__ == "__main__":
    test_environment()