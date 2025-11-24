"""
演示无人机深度强化学习导航算法的完整流程
包含环境可视化和训练过程
"""
import numpy as np
import sys
import os
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.append('.')

from envs.drone_env import DroneNavigationEnv
from algorithms.dqn_agent import SimpleDQNAgent
from configs.drone_config import ENV_CONFIG, ALGORITHM_CONFIG, TRAINING_CONFIG

def demo_training_with_visualization():
    """演示带可视化的训练过程"""
    print("开始演示无人机深度强化学习导航算法...")
    print(f"环境配置: {ENV_CONFIG}")
    print(f"算法配置: {ALGORITHM_CONFIG}")
    
    # 创建环境
    env = DroneNavigationEnv(
        map_size=ENV_CONFIG['map_size'],
        target_radius=ENV_CONFIG['target_radius']
    )
    
    # 创建智能体
    agent = SimpleDQNAgent(
        state_dim=env.observation_space.shape[0],
        continuous_action_dim=ALGORITHM_CONFIG['action_dim'],
        lr=ALGORITHM_CONFIG['lr'],
        gamma=ALGORITHM_CONFIG['gamma'],
        epsilon_start=ALGORITHM_CONFIG['epsilon_start'],
        epsilon_end=ALGORITHM_CONFIG['epsilon_end'],
        epsilon_decay=ALGORITHM_CONFIG['epsilon_decay'],
        batch_size=ALGORITHM_CONFIG['batch_size'],
        is_continuous=True
    )
    
    print(f"环境状态维度: {env.observation_space.shape}")
    print(f"环境动作维度: {env.action_space.shape}")
    
    # 设置可视化
    env.render_mode = 'human'
    
    # 训练参数
    episodes = 5  # 减少训练轮数以加快演示
    max_steps_per_episode = 50
    
    # 记录训练过程
    episode_rewards = []
    episode_lengths = []
    
    print(f"\n开始训练，共 {episodes} 轮...")
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        step_count = 0
        
        print(f"\n第 {episode+1}/{episodes} 轮开始")
        
        for step in range(max_steps_per_episode):
            # 智能体选择动作
            action = agent.select_action(state, training=True)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            truncated = False  # 兼容性设置
            
            # 存储经验
            agent.store_transition(state, action, next_state, reward, done)
            
            # 训练智能体
            agent.train()
            
            # 渲染环境（每5步渲染一次以减少图形窗口）
            if step % 5 == 0:
                env.render()
            
            state = next_state
            total_reward += reward
            step_count += 1
            
            if done or truncated:
                print(f"  轮次 {episode+1} 在步骤 {step+1} 结束，总奖励: {total_reward:.2f}")
                break
        
        # 记录本轮结果
        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        
        print(f"  轮次 {episode+1} 完成 - 总奖励: {total_reward:.2f}, 步数: {step_count}, ε: {agent.epsilon:.3f}")
    
    # 训练完成后的统计
    print(f"\n训练完成!")
    print(f"平均奖励: {np.mean(episode_rewards):.2f}")
    print(f"平均步数: {np.mean(episode_lengths):.2f}")
    
    # 绘制奖励曲线
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards)
    plt.title('每轮奖励')
    plt.xlabel('轮次')
    plt.ylabel('奖励')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(episode_lengths)
    plt.title('每轮步数')
    plt.xlabel('轮次')
    plt.ylabel('步数')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 保存训练好的模型
    model_path = os.path.join('models', 'drone_navigation_model.npz')
    os.makedirs('models', exist_ok=True)
    agent.save_model(model_path)
    print(f"模型已保存至: {model_path}")
    
    env.close()
    return agent, episode_rewards, episode_lengths

def demo_test_with_visualization(agent):
    """演示测试过程"""
    print("\n开始测试训练好的智能体...")
    
    # 创建新环境用于测试
    env = DroneNavigationEnv()
    env.render_mode = 'human'
    
    # 加载智能体（如果需要）
    if agent is None:
        agent = SimpleDQNAgent(
            state_dim=env.observation_space.shape[0],
            continuous_action_dim=2,
            is_continuous=True
        )
        model_path = os.path.join('models', 'drone_navigation_model.npz')
        if os.path.exists(model_path):
            agent.load_model(model_path)
            print(f"已加载模型: {model_path}")
    
    # 测试几轮
    test_episodes = 3
    total_rewards = []
    
    for episode in range(test_episodes):
        state = env.reset()
        total_reward = 0
        step = 0
        
        print(f"\n测试轮次 {episode+1}/{test_episodes}")
        
        while step < 100:  # 最多100步
            # 智能体选择动作（不进行探索）
            action = agent.select_action(state, training=False)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            truncated = False
            
            # 渲染环境
            env.render()
            
            state = next_state
            total_reward += reward
            step += 1
            
            print(f"  步骤 {step}, 动作: [{action[0]:.2f}, {action[1]:.2f}], 奖励: {reward:.2f}")
            
            if done or truncated:
                print(f"  轮次 {episode+1} 结束，总奖励: {total_reward:.2f}")
                break
        
        total_rewards.append(total_reward)
    
    print(f"\n测试完成!")
    print(f"平均测试奖励: {np.mean(total_rewards):.2f}")
    print(f"各轮奖励: {[f'{r:.2f}' for r in total_rewards]}")
    
    env.close()
    return total_rewards

if __name__ == "__main__":
    print("无人机深度强化学习导航算法演示")
    print("="*50)
    
    # 运行训练演示
    trained_agent, train_rewards, train_lengths = demo_training_with_visualization()
    
    # 运行测试演示
    test_rewards = demo_test_with_visualization(trained_agent)
    
    print("\n演示完成！")
    print("项目结构说明：")
    print("- envs/: 包含无人机导航环境模型")
    print("- algorithms/: 包含DQN算法实现") 
    print("- configs/: 包含配置参数")
    print("- models/: 训练好的模型保存位置")
    print("- notebooks/: 实验分析笔记本")
    print("- 项目支持可视化功能，便于观察无人机导航过程")