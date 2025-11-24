"""
无人机深度强化学习导航算法配置文件
包含环境参数、算法参数等所有可配置项
"""

# 环境配置
ENV_CONFIG = {
    'map_size': 10.0,           # 地图大小 (正方形边长)
    'target_radius': 0.5,       # 目标点半径
    'drone_size': 0.3,          # 无人机大小
    'max_steps': 500,           # 每回合最大步数
    'initial_pos': [1.0, 1.0],  # 初始位置 [x, y]
    'target_pos': [9.0, 9.0],   # 目标位置 [x, y]
    'obstacles': [              # 障碍物列表
        {'pos': [3.0, 3.0], 'size': 1.0},
        {'pos': [7.0, 2.0], 'size': 1.5},
        {'pos': [2.0, 7.0], 'size': 1.2},
        {'pos': [6.0, 6.0], 'size': 0.8}
    ]
}

# 算法配置 (DQN)
ALGORITHM_CONFIG = {
    'state_dim': None,          # 状态维度 (运行时自动计算)
    'action_dim': 2,            # 动作维度 (x, y速度)
    'lr': 1e-3,                 # 学习率
    'gamma': 0.99,              # 折扣因子
    'epsilon_start': 1.0,       # 初始探索率
    'epsilon_end': 0.01,        # 最终探索率
    'epsilon_decay': 0.995,     # 探索率衰减
    'buffer_size': 10000,       # 经验回放缓冲区大小
    'batch_size': 64,           # 批次大小
    'update_target_freq': 100,  # 目标网络更新频率
    'hidden_dim': 128           # 神经网络隐藏层维度
}

# 训练配置
TRAINING_CONFIG = {
    'episodes': 1000,           # 训练回合数
    'max_steps_per_episode': 500, # 每回合最大步数
    'save_freq': 100,           # 模型保存频率
    'log_freq': 50,             # 日志输出频率
    'test_freq': 200,           # 测试频率
    'render_freq': 1000         # 渲染频率 (仅在测试时)
}

# 测试配置
TESTING_CONFIG = {
    'num_test_episodes': 10,    # 测试回合数
    'render_test': True,        # 是否渲染测试过程
    'max_test_steps': 500       # 测试时最大步数
}

# 路径配置
PATH_CONFIG = {
    'model_dir': '/workspace/models',
    'results_dir': '/workspace/results',
    'plots_dir': '/workspace/plots',
    'logs_dir': '/workspace/logs'
}

# 仿真引擎配置 (预留接口)
SIMULATOR_CONFIG = {
    'use_physics_sim': False,   # 是否使用物理仿真
    'physics_engine': 'pybullet', # 物理引擎类型
    'real_time_render': False,  # 是否实时渲染
    'simulation_step': 0.01     # 仿真步长
}


def update_env_config(**kwargs):
    """更新环境配置"""
    for key, value in kwargs.items():
        if key in ENV_CONFIG:
            ENV_CONFIG[key] = value
        else:
            print(f"警告: 未知的环境配置项 '{key}'")


def update_algorithm_config(**kwargs):
    """更新算法配置"""
    for key, value in kwargs.items():
        if key in ALGORITHM_CONFIG:
            ALGORITHM_CONFIG[key] = value
        else:
            print(f"警告: 未知的算法配置项 '{key}'")


def update_training_config(**kwargs):
    """更新训练配置"""
    for key, value in kwargs.items():
        if key in TRAINING_CONFIG:
            TRAINING_CONFIG[key] = value
        else:
            print(f"警告: 未知的训练配置项 '{key}'")


def get_config_summary():
    """获取配置摘要"""
    summary = {
        'Environment': {
            'Map Size': ENV_CONFIG['map_size'],
            'Target Radius': ENV_CONFIG['target_radius'],
            'Max Steps': ENV_CONFIG['max_steps'],
            'Number of Obstacles': len(ENV_CONFIG['obstacles'])
        },
        'Algorithm': {
            'Learning Rate': ALGORITHM_CONFIG['lr'],
            'Discount Factor': ALGORITHM_CONFIG['gamma'],
            'Buffer Size': ALGORITHM_CONFIG['buffer_size'],
            'Batch Size': ALGORITHM_CONFIG['batch_size']
        },
        'Training': {
            'Episodes': TRAINING_CONFIG['episodes'],
            'Max Steps per Episode': TRAINING_CONFIG['max_steps_per_episode'],
            'Save Frequency': TRAINING_CONFIG['save_freq']
        }
    }
    return summary


if __name__ == "__main__":
    # 打印配置摘要
    config_summary = get_config_summary()
    print("无人机导航算法配置摘要:")
    print("=" * 40)
    for category, params in config_summary.items():
        print(f"\n{category}:")
        for param, value in params.items():
            print(f"  {param}: {value}")