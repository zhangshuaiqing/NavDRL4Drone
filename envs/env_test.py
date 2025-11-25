import numpy as np
import matplotlib.pyplot as plt
import time
from env2d import DualScenarioNavEnv
import sys

def test_greedy_policy(scenario="dense_circles", seed=42):
    """使用贪心策略测试环境"""
    print(f"\n{'='*60}")
    print(f"GREEDY POLICY TEST: {scenario.upper()}")
    print(f"{'='*60}")
    
    # 创建环境
    env = DualScenarioNavEnv(scenario=scenario, render_mode="human")
    obs, info = env.reset(seed=seed)
    
    print(f"Start position: {env.start}")
    print(f"Goal position: {env.goal}")
    print(f"Number of obstacles: {len(env.obstacles)}")
    print(f"World size: {env.world_size}m x {env.world_size}m")
    
    total_reward = 0
    step = 0
    max_steps = env.max_steps
    
    while step < max_steps:
        # 贪心策略：始终向目标点移动
        goal_dir = env.goal - env.pos
        if np.linalg.norm(goal_dir) > 0:
            goal_dir_normalized = goal_dir / np.linalg.norm(goal_dir)
            action = goal_dir_normalized[:2]  # 只取x,y分量
        else:
            action = np.zeros(2)
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        
        # 打印步骤信息
        print(f"Step {step:3d} | Pos: ({env.pos[0]:6.2f}, {env.pos[1]:6.2f}) | "
              f"Dist: {info['distance_to_goal']:6.2f} | "
              f"Min Obs Dist: {info['min_obstacle_distance']:6.2f} | "
              f"Reward: {reward:6.2f} | "
              f"Success: {info['success']} | Collision: {info['collision']}")
        
        # 渲染环境
        env.render()
        
        # 检查终止条件
        if terminated or truncated:
            break
        
        # 为观察减慢速度
        time.sleep(0.1)
    
    # 计算最终指标
    metrics = env.get_metrics()
    success = metrics["success"]
    path_length = metrics["path_length"]
    spl = metrics["SPL"]
    collision = metrics["collision"]
    
    print(f"\n{'='*60}")
    print("TEST RESULTS:")
    print(f"Total Steps: {step}/{max_steps}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Final Position: ({env.pos[0]:.2f}, {env.pos[1]:.2f})")
    print(f"Distance to Goal: {np.linalg.norm(env.pos - env.goal):.2f}m")
    print(f"{'✅ SUCCESS' if success else '❌ FAILURE'}")
    print(f"{'❌ COLLISION' if collision else '✅ NO COLLISION'}")
    print(f"Path Length: {path_length:.2f}m")
    print(f"Optimal Path Length: {env.get_optimal_path_length():.2f}m")
    print(f"SPL (Success weighted by Path Length): {spl:.3f}")
    print(f"{'='*60}")
    
    # 使用安全的文件名
    safe_scenario = scenario.replace('_', '-')
    filename = f'greedy_test_{safe_scenario}_success_{success}_collision_{collision}.png'
    
    # 保存最终状态截图
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n📊 Screenshot saved as '{filename}'")
    
    env.close()
    return metrics

def test_both_scenarios():
    """测试两种场景"""
    results = {}
    
    for scenario in ["dense_circles", "maze_rectangles"]:
        metrics = test_greedy_policy(scenario=scenario, seed=42)
        results[scenario] = metrics
        
        # 场景间暂停
        print("\nPausing before next scenario...")
        time.sleep(2)
    
    # 总结
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY:")
    print(f"{'='*60}")
    for scenario, metrics in results.items():
        print(f"{scenario.replace('_', ' ').title()}:")
        print(f"  Success: {'✅ YES' if metrics['success'] else '❌ NO'}")
        print(f"  Collision: {'✅ NO' if not metrics['collision'] else '❌ YES'}")
        print(f"  SPL: {metrics['SPL']:.3f}")
        print(f"  Path Length: {metrics['path_length']:.2f}m")
    
    return results

def interactive_test(scenario="dense_circles"):
    """交互式测试：使用正确的事件处理"""
    print(f"\n{'='*60}")
    print(f"INTERACTIVE TEST: {scenario.upper()}")
    print("Use arrow keys to control the drone:")
    print("↑: Forward  ↓: Backward  ←: Left  →: Right")
    print("Press 'q' or 'ESC' to quit")
    print(f"{'='*60}")
    
    env = DualScenarioNavEnv(scenario=scenario, render_mode="human")
    obs, info = env.reset(seed=42)
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 10))
    plt.ion()
    
    # 全局变量
    current_action = np.zeros(2)
    running = True
    
    def on_key_press(event):
        """处理键盘事件"""
        nonlocal current_action, running
        
        if event is None or event.key is None:
            return
        
        # 重置动作
        current_action = np.zeros(2)
        
        # 处理方向键
        if event.key == 'up' or event.key == 'w':
            current_action = [0.0, 1.0]  # 向前
            sys.stdout.write("\rDirection: FORWARD    ")
            sys.stdout.flush()
        elif event.key == 'down' or event.key == 's':
            current_action = [0.0, -1.0]  # 向后
            sys.stdout.write("\rDirection: BACKWARD   ")
            sys.stdout.flush()
        elif event.key == 'left' or event.key == 'a':
            current_action = [-1.0, 0.0]  # 向左
            sys.stdout.write("\rDirection: LEFT      ")
            sys.stdout.flush()
        elif event.key == 'right' or event.key == 'd':
            current_action = [1.0, 0.0]   # 向右
            sys.stdout.write("\rDirection: RIGHT     ")
            sys.stdout.flush()
        elif event.key.lower() == 'q' or event.key == 'escape':
            running = False
            sys.stdout.write("\nQuitting...")
            sys.stdout.flush()
    
    # 正确连接事件
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    
    step = 0
    total_reward = 0
    
    try:
        while running and step < env.max_steps:
            # 执行当前动作
            obs, reward, terminated, truncated, info = env.step(current_action)
            total_reward += reward
            step += 1
            
            # 渲染环境
            env.render()
            
            # 打印状态信息
            status = (
                f"\rStep {step:3d} | Pos: ({env.pos[0]:6.2f}, {env.pos[1]:6.2f}) | "
                f"Dist: {info['distance_to_goal']:6.2f} | "
                f"Min Obs Dist: {info['min_obstacle_distance']:6.2f} | "
                f"Reward: {reward:6.2f}"
            )
            sys.stdout.write(status)
            sys.stdout.flush()
            
            # 检查终止条件
            if terminated or truncated:
                sys.stdout.write("\nEpisode terminated!")
                sys.stdout.flush()
                break
            
            # 处理 matplotlib 事件
            plt.pause(0.01)
            
            # 限制速度
            time.sleep(0.05)
    
    except KeyboardInterrupt:
        sys.stdout.write("\nInterrupted by user")
        sys.stdout.flush()
    finally:
        sys.stdout.write(f"\n\n{'='*60}\n")
        sys.stdout.write("INTERACTIVE TEST COMPLETED\n")
        sys.stdout.write(f"Total Steps: {step}\n")
        sys.stdout.write(f"Total Reward: {total_reward:.2f}\n")
        sys.stdout.write(f"Final Position: ({env.pos[0]:.2f}, {env.pos[1]:.2f})\n")
        sys.stdout.write(f"{'='*60}\n")
        
        # 保存最终截图
        filename = f'interactive_test_{scenario}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        sys.stdout.write(f"📸 Screenshot saved as '{filename}'\n")
        
        env.close()
        plt.close(fig)

if __name__ == "__main__":
    # 选择测试模式
    print("Select test mode:")
    print("1. Greedy policy test for dense circles")
    print("2. Greedy policy test for maze rectangles")
    print("3. Test both scenarios")
    print("4. Interactive test (dense circles)")
    print("5. Interactive test (maze rectangles)")
    print("6. Exit")
    
    while True:
        choice = input("\nEnter choice (1-6): ").strip()
        
        if choice == '1':
            test_greedy_policy("dense_circles")
            break
        elif choice == '2':
            test_greedy_policy("maze_rectangles")
            break
        elif choice == '3':
            test_both_scenarios()
            break
        elif choice == '4':
            interactive_test("dense_circles")
            break
        elif choice == '5':
            interactive_test("maze_rectangles")
            break
        elif choice == '6':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please enter 1-6.")