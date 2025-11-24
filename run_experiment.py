#!/usr/bin/env python3
"""
无人机深度强化学习导航算法运行脚本
用于启动训练、测试或分析流程
"""

import sys
import os
sys.path.append('/workspace')

def main():
    print("无人机深度强化学习导航算法研究平台")
    print("=" * 50)
    
    print("\n项目模块检查:")
    
    # 检查环境模块
    try:
        from envs.drone_env import DroneNavigationEnv
        print("✓ 环境模块加载成功")
    except ImportError as e:
        print(f"✗ 环境模块加载失败: {e}")
    
    # 检查算法模块
    try:
        from algorithms.dqn_agent import SimpleDQNAgent
        print("✓ 算法模块加载成功")
    except ImportError as e:
        print(f"✗ 算法模块加载失败: {e}")
    
    # 检查配置模块
    try:
        from configs.drone_config import get_config_summary
        print("✓ 配置模块加载成功")
    except ImportError as e:
        print(f"✗ 配置模块加载失败: {e}")
    
    print("\n可用功能:")
    print("1. 环境测试 - 测试无人机环境是否正常工作")
    print("2. 算法测试 - 测试DQN算法基本功能")
    print("3. 完整训练 - 运行完整的训练流程")
    print("4. 模型测试 - 测试已训练模型的性能")
    
    choice = input("\n请选择要执行的功能 (1-4): ").strip()
    
    if choice == "1":
        print("\n正在测试环境...")
        test_environment()
    elif choice == "2":
        print("\n正在测试算法...")
        test_algorithm()
    elif choice == "3":
        print("\n开始完整训练...")
        from train_drone_navigation import train_drone_navigation
        episodes = int(input("输入训练回合数 (默认100): ") or "100")
        train_drone_navigation(episodes=episodes, max_steps_per_episode=200, save_freq=50)
    elif choice == "4":
        print("\n正在测试模型...")
        from train_drone_navigation import test_trained_agent
        model_path = input("输入模型路径 (留空使用随机模型): ").strip()
        if model_path == "":
            model_path = None
        test_trained_agent(model_path)
    else:
        print("无效选择，显示帮助信息...")
        show_help()


def test_environment():
    """测试环境功能"""
    from envs.drone_env import DroneNavigationEnv
    
    print("创建无人机导航环境...")
    env = DroneNavigationEnv()
    
    print(f"动作空间: {env.action_space}")
    print(f"观测空间: {env.observation_space}")
    
    print("重置环境...")
    obs = env.reset()
    print(f"初始观测维度: {obs.shape}")
    
    print("执行随机动作测试...")
    for i in range(5):
        action = env.action_space.sample()
        next_obs, reward, done, info = env.step(action)
        print(f"步骤 {i+1}: 动作={action}, 奖励={reward:.2f}, 完成={done}")
        if done:
            print("环境提前结束，重新开始...")
            env.reset()
    
    print("✓ 环境测试完成")


def test_algorithm():
    """测试算法功能"""
    from algorithms.dqn_agent import SimpleDQNAgent
    import numpy as np
    
    print("创建简化版DQN智能体...")
    # 无人机环境的观测空间是14维
    # 位置(2) + 速度(2) + 目标相对位置(2) + 4个障碍物相对位置(8) = 14维
    agent = SimpleDQNAgent(state_dim=14, continuous_action_dim=2, is_continuous=True)
    
    print(f"智能体创建成功")
    print(f"初始epsilon: {agent.epsilon}")
    
    # 测试动作选择
    dummy_state = np.random.random(14)
    action = agent.select_action(dummy_state, training=True)
    print(f"随机动作示例: {action}")
    
    # 测试经验存储
    next_state = np.random.random(14)
    agent.store_transition(dummy_state, action, next_state, 1.0, False)
    print("✓ 经验存储测试完成")
    
    # 测试训练步骤
    try:
        agent.train()
        print("✓ 训练步骤测试完成")
    except Exception as e:
        print(f"训练步骤测试失败（这在初始阶段是正常的）: {e}")
    
    print("✓ 算法测试完成")


def show_help():
    """显示帮助信息"""
    print("\n无人机深度强化学习导航算法研究平台")
    print("=====================================")
    print("\n项目结构:")
    print("├── envs/                 # 自定义环境模型")
    print("│   └── drone_env.py      # 无人机导航环境")
    print("├── algorithms/           # 强化学习算法实现") 
    print("│   └── dqn_agent.py      # DQN算法实现")
    print("├── configs/              # 配置文件")
    print("│   └── drone_config.py   # 算法配置")
    print("├── notebooks/            # 实验分析笔记本")
    print("│   └── experiment_analysis.ipynb")
    print("├── train_drone_navigation.py  # 训练主脚本")
    print("└── run_experiment.py     # 运行入口脚本")
    
    print("\n使用说明:")
    print("1. 环境测试: 验证无人机环境是否正常工作")
    print("2. 算法测试: 验证DQN算法基本功能")
    print("3. 完整训练: 运行完整的强化学习训练流程")
    print("4. 模型测试: 测试已训练模型在环境中的表现")
    
    print("\n下一步计划:")
    print("- 实现更复杂的无人机动力学模型")
    print("- 集成高保真物理仿真引擎")
    print("- 实现更先进的强化学习算法（如PPO、SAC等）")
    print("- 进行真实环境的部署和测试")


if __name__ == "__main__":
    main()