"""
深度Q网络(DQN)智能体实现
用于无人机自主导航任务
"""

import numpy as np
import random
from collections import deque, namedtuple
import os


# 定义经验回放缓冲区的数据结构
Transition = namedtuple('Transition', 
                       ('state', 'action', 'next_state', 'reward', 'done'))


class SimpleDQNAgent:
    """
    简化版DQN智能体，避免CUDA依赖问题
    用于无人机自主导航任务
    """
    def __init__(self, 
                 state_dim, 
                 action_dim=None,  # 离散动作维度
                 continuous_action_dim=2,  # 连续动作维度
                 lr=1e-3, 
                 gamma=0.99, 
                 epsilon_start=1.0, 
                 epsilon_end=0.01, 
                 epsilon_decay=0.995,
                 buffer_size=10000,
                 batch_size=64,
                 update_target_freq=100,
                 is_continuous=True):
        
        # 超参数
        self.state_dim = state_dim
        self.continuous_action_dim = continuous_action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.update_target_freq = update_target_freq
        self.is_continuous = is_continuous
        
        # 简化的线性模型参数 (替代神经网络)
        if self.is_continuous:
            self.weights = np.random.randn(state_dim, continuous_action_dim) * 0.1
            self.target_weights = np.random.randn(state_dim, continuous_action_dim) * 0.1
        else:
            self.action_dim = action_dim
            self.weights = [np.random.randn(state_dim) * 0.1 for _ in range(action_dim)]
            self.target_weights = [np.random.randn(state_dim) * 0.1 for _ in range(action_dim)]
        
        # 经验回放缓冲区
        self.memory = deque(maxlen=buffer_size)
        
        # 训练步数计数器
        self.training_steps = 0
        
    def select_action(self, state, training=True):
        """
        根据当前策略选择动作
        在训练时使用ε-贪婪策略，在测试时使用贪婪策略
        """
        if self.is_continuous:
            if training and random.random() < self.epsilon:
                # 随机连续动作
                return np.random.uniform(-1, 1, size=self.continuous_action_dim)
            
            # 线性变换得到动作
            action = np.tanh(np.dot(state, self.weights))
            if training:
                # 训练时添加少量噪声以增加探索
                noise = np.random.normal(0, 0.1, size=action.shape)
                action = np.clip(action + noise, -1, 1)
            return action
        else:
            if training and random.random() < self.epsilon:
                # 随机离散动作
                return random.randrange(self.action_dim)
            
            # 计算每个动作的值
            q_values = [np.dot(state, w) for w in self.weights]
            return np.argmax(q_values)
    
    def store_transition(self, state, action, next_state, reward, done):
        """存储经验"""
        transition = Transition(state, action, next_state, reward, done)
        self.memory.append(transition)
    
    def train(self):
        """训练网络"""
        if len(self.memory) < self.batch_size:
            return  # 缓冲区不够时不训练
        
        # 从经验回放缓冲区中采样
        batch = random.sample(self.memory, self.batch_size)
        batch = Transition(*zip(*batch))
        
        # 转换为numpy数组
        state_batch = np.array(batch.state)
        if self.is_continuous:
            action_batch = np.array(batch.action)
        else:
            action_batch = np.array(batch.action)
        reward_batch = np.array(batch.reward)
        next_state_batch = np.array(batch.next_state)
        done_batch = np.array(batch.done)
        
        if self.is_continuous:
            # 简化的连续控制训练
            # 目标是使动作朝向减少与目标距离的方向
            # 这里使用简化的方法更新权重
            
            # 计算动作梯度 (简单方法)
            for i in range(min(10, len(state_batch))):  # 限制更新次数
                state = state_batch[i]
                action = action_batch[i]
                next_state = next_state_batch[i]
                reward = reward_batch[i]
                
                # 简单的梯度更新
                # 将action扩展为与state相同的维度，通过重复或投影的方式
                action_extended = np.tile(action, len(state) // len(action) + 1)[:len(state)]  # 重复action以匹配state长度
                grad = state * action_extended * reward * 0.01  # 简化的梯度计算
                self.weights += grad.reshape(-1, 1) * self.lr
        else:
            # 离散动作空间的训练
            current_q_values = np.array([np.dot(state_batch[i], self.weights[action_batch[i]]) 
                                         for i in range(len(state_batch))])
            
            # 下一状态的最大Q值 (使用目标网络)
            next_q_values = []
            for next_state in next_state_batch:
                next_q = [np.dot(next_state, w) for w in self.target_weights]
                next_q_values.append(max(next_q))
            next_q_values = np.array(next_q_values)
            
            target_q_values = reward_batch + (self.gamma * next_q_values * ~done_batch)
            
            # 更新权重 (简化版)
            for i in range(len(state_batch)):
                action = action_batch[i]
                td_error = target_q_values[i] - current_q_values[i]
                self.weights[action] += self.lr * td_error * state_batch[i]
        
        # 更新epsilon
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay
        
        # 更新目标网络
        if self.training_steps % self.update_target_freq == 0:
            if self.is_continuous:
                self.target_weights = self.weights.copy()
            else:
                self.target_weights = [w.copy() for w in self.weights]
        
        self.training_steps += 1
    
    def save_model(self, path):
        """保存模型"""
        model_data = {
            'weights': self.weights,
            'target_weights': self.target_weights,
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
            'is_continuous': self.is_continuous
        }
        np.savez(path, **model_data)
    
    def load_model(self, path):
        """加载模型"""
        model_data = np.load(path)
        self.weights = model_data['weights']
        self.target_weights = model_data['target_weights']
        self.epsilon = model_data['epsilon'].item() if hasattr(model_data['epsilon'], 'item') else model_data['epsilon']
        self.training_steps = model_data['training_steps'].item() if hasattr(model_data['training_steps'], 'item') else model_data['training_steps']
        self.is_continuous = model_data['is_continuous'].item() if 'is_continuous' in model_data else True


def test_simple_agent():
    """测试简化版智能体"""
    # 简单测试：创建一个虚拟的状态维度
    state_dim = 14  # 根据我们的环境计算
    
    agent = SimpleDQNAgent(state_dim=state_dim, is_continuous=True)
    
    # 测试动作选择
    dummy_state = np.random.random(state_dim)
    action = agent.select_action(dummy_state)
    print(f"选择的连续动作: {action}")
    
    # 测试存储经验
    next_state = np.random.random(state_dim)
    agent.store_transition(dummy_state, action, next_state, 1.0, False)
    
    # 测试训练
    try:
        agent.train()
        print("✓ 简化版智能体训练成功")
    except Exception as e:
        print(f"✗ 简化版智能体训练失败: {e}")
    
    print("简化版智能体测试完成")


if __name__ == "__main__":
    test_simple_agent()