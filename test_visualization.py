"""
测试无人机环境的可视化功能
"""
import numpy as np
import sys
import os
sys.path.append('.')

from envs.drone_env import DroneNavigationEnv
from algorithms.dqn_agent import SimpleDQNAgent
import time

def test_environment_visualization():
    """测试环境可视化功能"""
    print("开始测试环境可视化功能...")
    
    # 创建环境实例
    env = DroneNavigationEnv()
    
    # 重置环境
    state = env.reset()
    print(f"初始状态: {state}")
    
    # 开启渲染模式
    env.render_mode = 'human'  # 启用可视化
    
    # 执行一些随机动作并可视化
    print("开始可视化测试...")
    for step in range(20):
        # 随机选择动作
        action = env.action_space.sample()
        print(f"步骤 {step+1}, 动作: {action}")
        
        # 执行动作
        next_state, reward, done, info = env.step(action)
        truncated = False  # 为兼容性添加truncated变量
        print(f"状态: {next_state}, 奖励: {reward}, 完成: {done}")
        
        # 渲染环境
        env.render()
        
        if done:
            print("任务完成，重置环境")
            state = env.reset()
        
        # 添加短暂延迟以便观察
        time.sleep(0.5)
        
        if step == 19:  # 结束测试
            break
    
    # 关闭渲染
    env.close()
    print("环境可视化测试完成")

def test_agent_with_visualization():
    """测试智能体与环境的交互及可视化"""
    print("\n开始测试智能体与环境的交互...")
    
    # 创建环境和智能体
    env = DroneNavigationEnv()
    state = env.reset()
    
    # 创建智能体
    agent = SimpleDQNAgent(state_dim=env.observation_space.shape[0], is_continuous=True)
    
    # 开启渲染模式
    env.render_mode = 'human'
    
    print(f"环境状态维度: {env.observation_space.shape}")
    print(f"环境动作维度: {env.action_space.shape}")
    
    total_reward = 0
    
    # 运行一些步骤
    for episode in range(2):  # 2个episode
        state = env.reset()
        episode_reward = 0
        
        print(f"\n开始第 {episode+1} 轮...")
        
        for step in range(10):  # 每轮10步
            # 智能体选择动作
            action = agent.select_action(state, training=False)  # 不在训练模式下
            print(f"步骤 {step+1}: 动作 {action}")
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            truncated = False  # 为兼容性添加truncated变量
            env.render()  # 可视化
            
            # 存储经验（虽然这里不训练）
            agent.store_transition(state, action, next_state, reward, done)
            
            state = next_state
            episode_reward += reward
            
            if done or truncated:
                print(f"Episode {episode+1} 结束，总奖励: {episode_reward}")
                break
            
            time.sleep(0.3)  # 慢速播放以便观察
        
        total_reward += episode_reward
    
    env.close()
    print(f"智能体交互测试完成，总奖励: {total_reward}")

if __name__ == "__main__":
    test_environment_visualization()
    test_agent_with_visualization()
    print("\n所有可视化测试完成！")