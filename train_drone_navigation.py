"""
无人机深度强化学习导航算法训练脚本
集成环境和算法，进行完整的训练流程
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime

# 添加项目路径
sys.path.append('/workspace')

from envs.drone_env import DroneNavigationEnv
from algorithms.dqn_agent import SimpleDQNAgent


def train_drone_navigation(episodes=1000, max_steps_per_episode=500, save_freq=100):
    """
    训练无人机导航算法
    """
    # 创建环境
    env = DroneNavigationEnv(
        map_size=10.0,
        target_radius=0.5,
        drone_size=0.3,
        max_steps=max_steps_per_episode
    )
    
    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]  # 连续动作空间
    
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    
    # 创建智能体
    agent = SimpleDQNAgent(
        state_dim=state_dim,
        continuous_action_dim=action_dim,
        lr=1e-2,  # 稍微增加学习率以补偿简化模型
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        buffer_size=5000,  # 减少缓冲区大小以适应简化模型
        batch_size=32,
        update_target_freq=50,
        is_continuous=True
    )
    
    # 训练统计
    episode_rewards = []
    episode_lengths = []
    success_rates = []
    collision_rates = []
    
    print("开始训练无人机导航算法...")
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done and steps < max_steps_per_episode:
            # 智能体选择动作
            action = agent.select_action(state, training=True)
            
            # 环境执行动作
            next_state, reward, done, info = env.step(action)
            
            # 存储经验
            agent.store_transition(state, action, next_state, reward, done)
            
            # 训练智能体
            agent.train()
            
            # 更新状态
            state = next_state
            total_reward += reward
            steps += 1
        
        # 记录统计信息
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        # 计算成功率和碰撞率
        if info.get('collision', False):
            collision_rates.append(1 if len(collision_rates) == 0 else 
                                  (collision_rates[-1] * len(collision_rates) + 1) / (len(collision_rates) + 1))
            success_rates.append(0 if len(success_rates) == 0 else 
                                (success_rates[-1] * len(success_rates)) / (len(success_rates) + 1))
        elif done and info.get('distance_to_target', float('inf')) <= env.target_radius:
            success_rates.append(1 if len(success_rates) == 0 else 
                                (success_rates[-1] * len(success_rates) + 1) / (len(success_rates) + 1))
            collision_rates.append(0 if len(collision_rates) == 0 else 
                                  (collision_rates[-1] * len(collision_rates)) / (len(collision_rates) + 1))
        else:
            # 超时未完成
            success_rates.append(0 if len(success_rates) == 0 else 
                                (success_rates[-1] * len(success_rates)) / (len(success_rates) + 1))
            collision_rates.append(0 if len(collision_rates) == 0 else 
                                  (collision_rates[-1] * len(collision_rates)) / (len(collision_rates) + 1))
        
        # 打印训练进度
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 50 else np.mean(episode_rewards)
            avg_length = np.mean(episode_lengths[-50:]) if len(episode_lengths) >= 50 else np.mean(episode_lengths)
            current_success_rate = success_rates[-1] if success_rates else 0
            current_collision_rate = collision_rates[-1] if collision_rates else 0
            print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, Avg Length: {avg_length:.2f}, "
                  f"Epsilon: {agent.epsilon:.3f}, Success Rate: {current_success_rate:.2f}, "
                  f"Collision Rate: {current_collision_rate:.2f}")
    
        # 保存模型
        if episode > 0 and episode % save_freq == 0:
            model_dir = "/workspace/models"
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f"drone_navigation_model_ep_{episode}.npz")
            agent.save_model(model_path)
            print(f"模型已保存到: {model_path}")
    
    # 保存最终模型
    final_model_path = "/workspace/models/final_drone_navigation_model.npz"
    os.makedirs("/workspace/models", exist_ok=True)
    agent.save_model(final_model_path)
    print(f"最终模型已保存到: {final_model_path}")
    
    # 绘制训练曲线
    plot_training_curves(episode_rewards, episode_lengths, success_rates, collision_rates)
    
    return agent, episode_rewards


def plot_training_curves(rewards, lengths, success_rates, collision_rates):
    """
    绘制训练曲线
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    episodes = range(len(rewards))
    
    # 奖励曲线
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
    # 平滑奖励曲线
    smooth_rewards = []
    window = min(50, len(rewards))
    for i in range(len(rewards)):
        start_idx = max(0, i - window)
        smooth_rewards.append(np.mean(rewards[start_idx:i+1]))
    ax1.plot(episodes, smooth_rewards, color='red', label='Smoothed Reward')
    ax1.set_title('Episode Rewards')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 步数曲线
    ax2.plot(episodes, lengths, alpha=0.3, color='green', label='Episode Length')
    # 平滑步数曲线
    smooth_lengths = []
    for i in range(len(lengths)):
        start_idx = max(0, i - window)
        smooth_lengths.append(np.mean(lengths[start_idx:i+1]))
    ax2.plot(episodes, smooth_lengths, color='orange', label='Smoothed Length')
    ax2.set_title('Episode Lengths')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 成功率曲线
    ax3.plot(episodes, success_rates, color='purple')
    ax3.set_title('Success Rate')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Success Rate')
    ax3.grid(True, alpha=0.3)
    
    # 碰撞率曲线
    ax4.plot(episodes, collision_rates, color='brown')
    ax4.set_title('Collision Rate')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Collision Rate')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = f"/workspace/training_curves_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"训练曲线已保存到: {plot_path}")
    
    plt.show()


def test_trained_agent(model_path=None):
    """
    测试训练好的智能体
    """
    # 创建环境
    env = DroneNavigationEnv(
        map_size=10.0,
        target_radius=0.5,
        drone_size=0.3,
        max_steps=500
    )
    
    # 获取状态维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # 创建智能体
    agent = SimpleDQNAgent(state_dim=state_dim, continuous_action_dim=action_dim, is_continuous=True)
    
    # 加载模型（如果提供了路径）
    if model_path and os.path.exists(model_path):
        agent.load_model(model_path)
        print(f"模型已从 {model_path} 加载")
    else:
        print("使用随机初始化的模型进行测试")
    
    # 测试几轮
    num_tests = 5
    success_count = 0
    collision_count = 0
    total_rewards = []
    
    for i in range(num_tests):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        print(f"\n测试回合 {i+1}:")
        print(f"初始位置: {env.drone_pos}, 目标位置: {env.target_pos}")
        
        while not done and steps < 500:
            # 智能体选择动作（不进行训练）
            action = agent.select_action(state, training=False)
            
            # 环境执行动作
            next_state, reward, done, info = env.step(action)
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done:
                if info.get('distance_to_target', float('inf')) <= env.target_radius:
                    success_count += 1
                    print(f"成功到达目标! 距离: {info['distance_to_target']:.2f}, 总奖励: {total_reward:.2f}")
                elif info.get('collision', False):
                    collision_count += 1
                    print(f"发生碰撞! 总奖励: {total_reward:.2f}")
                else:
                    print(f"超时未到达目标，距离: {info['distance_to_target']:.2f}, 总奖励: {total_reward:.2f}")
                break
        
        if steps >= 500:
            print(f"达到最大步数限制，距离目标: {info.get('distance_to_target', float('inf')):.2f}")
        
        total_rewards.append(total_reward)
    
    success_rate = success_count / num_tests
    collision_rate = collision_count / num_tests
    avg_reward = np.mean(total_rewards)
    
    print(f"\n测试完成:")
    print(f"成功率: {success_rate:.2%} ({success_count}/{num_tests})")
    print(f"碰撞率: {collision_rate:.2%} ({collision_count}/{num_tests})")
    print(f"平均奖励: {avg_reward:.2f}")
    print(f"奖励范围: {min(total_rewards):.2f} ~ {max(total_rewards):.2f}")


def main():
    """
    主函数
    """
    print("无人机深度强化学习导航算法研究")
    print("=" * 50)
    
    choice = input("选择操作模式 (1: 训练, 2: 测试): ").strip()
    
    if choice == "1":
        print("开始训练模式...")
        episodes = int(input("输入训练回合数 (默认100): ") or "100")
        max_steps = int(input("输入每回合最大步数 (默认200): ") or "200")
        
        train_drone_navigation(episodes=episodes, max_steps_per_episode=max_steps)
        
    elif choice == "2":
        print("开始测试模式...")
        model_path = input("输入模型路径 (留空使用随机模型): ").strip()
        if model_path == "":
            model_path = None
            
        test_trained_agent(model_path)
    
    else:
        print("无效选择，运行完整训练流程...")
        train_drone_navigation()


if __name__ == "__main__":
    main()