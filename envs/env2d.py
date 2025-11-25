import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
from matplotlib.lines import Line2D
import math

class Obstacle:
    """障碍物基类，定义统一接口"""
    def __init__(self, position, id=None):
        self.position = np.array(position)
        self.id = id if id is not None else f"obs_{np.random.randint(1000)}"
    
    def contains_point(self, point):
        """检查点是否在障碍物内部（子类实现）"""
        raise NotImplementedError
    
    def get_boundary_points(self, resolution=10):
        """获取障碍物边界点（用于可视化）"""
        raise NotImplementedError
    
    def min_distance_to_point(self, point):
        """计算到点的最小距离（用于安全奖励）"""
        raise NotImplementedError

class CircularObstacle(Obstacle):
    """圆形障碍物，适用于稠密障碍物场景"""
    def __init__(self, position, radius):
        super().__init__(position)
        self.radius = radius
    
    def contains_point(self, point):
        """点是否在圆形障碍物内"""
        return np.linalg.norm(point - self.position) < self.radius
    
    def get_boundary_points(self, resolution=36):
        """获取圆形边界点"""
        angles = np.linspace(0, 2*np.pi, resolution)
        return np.column_stack([
            self.position[0] + self.radius * np.cos(angles),
            self.position[1] + self.radius * np.sin(angles)
        ])
    
    def min_distance_to_point(self, point):
        """到圆形障碍物的最小距离"""
        center_dist = np.linalg.norm(point - self.position)
        return max(center_dist - self.radius, 0.0)
    
    def __str__(self):
        return f"CircularObstacle(pos={self.position}, radius={self.radius:.2f})"

class RectangularObstacle(Obstacle):
    """矩形障碍物，适用于迷宫场景"""
    def __init__(self, center, width, height, angle=0.0):
        """
        Args:
            center: 矩形中心 [x, y]
            width: 宽度 (x方向)
            height: 高度 (y方向) 
            angle: 旋转角度（弧度），0=无旋转
        """
        super().__init__(center)
        self.center = np.array(center)
        self.width = width
        self.height = height
        self.angle = angle
        
        # 预计算旋转矩阵
        self.rotation_matrix = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])
        self.inv_rotation_matrix = self.rotation_matrix.T  # 逆矩阵=转置
    
    def _point_to_local_coords(self, point):
        """将全局点转换为局部坐标系（以矩形中心为原点，无旋转）"""
        # 1. 平移到中心
        translated = np.array(point) - self.center
        
        # 2. 旋转到局部坐标系
        local_point = self.inv_rotation_matrix @ translated
        
        return local_point
    
    def contains_point(self, point):
        """✅ 矩形障碍物碰撞检测核心逻辑"""
        local_point = self._point_to_local_coords(point)
        
        # 检查是否在矩形边界内
        half_width = self.width / 2
        half_height = self.height / 2
        
        return (
            -half_width <= local_point[0] <= half_width and
            -half_height <= local_point[1] <= half_height
        )
    
    def min_distance_to_point(self, point):
        """计算到矩形障碍物的最小距离"""
        local_point = self._point_to_local_coords(point)
        half_w, half_h = self.width/2, self.height/2
        
        # 计算到矩形边界的距离
        dx = max(abs(local_point[0]) - half_w, 0)
        dy = max(abs(local_point[1]) - half_h, 0)
        
        # 欧氏距离
        return np.sqrt(dx*dx + dy*dy)
    
    def get_boundary_points(self, resolution=10):
        """获取矩形边界点（考虑旋转）"""
        # 局部坐标系中的四个角点
        corners_local = np.array([
            [-self.width/2, -self.height/2],
            [ self.width/2, -self.height/2],
            [ self.width/2,  self.height/2],
            [-self.width/2,  self.height/2],
            [-self.width/2, -self.height/2]  # 闭合
        ])
        
        # 旋转和平移到全局坐标系
        corners_global = (self.rotation_matrix @ corners_local.T).T + self.center
        
        return corners_global
    
    def __str__(self):
        return f"RectangularObstacle(center={self.center}, width={self.width:.2f}, height={self.height:.2f}, angle={self.angle:.2f})"

class DualScenarioNavEnv(gym.Env):
    """支持圆形和矩形障碍物的导航环境"""
    
    SCENARIO_TYPES = {
        "dense_circles": {
            "description": "dense cicles environment",
            "obstacle_type": "circle",
            "num_obstacles": 12,
            "obstacle_params": {"radius_range": [0.4, 0.9]}
        },
        "maze_rectangles": {
            "description": "maze rectangle environment", 
            "obstacle_type": "rectangle",
            "num_obstacles": 4,
            "obstacle_params": {
                "width_range": [1.0, 3.0],
                "height_range": [1.0, 3.0],
                "angle_range": [0, np.pi/4]
            }
        }
    }
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    
    def __init__(self, scenario="dense_circles", render_mode=None):
        super().__init__()
        self.scenario = scenario
        self.render_mode = render_mode
        
        # 验证场景类型
        if scenario not in self.SCENARIO_TYPES:
            raise ValueError(f"Invalid scenario type: {scenario}. Choose from {list(self.SCENARIO_TYPES.keys())}")
        
        # 场景参数
        self.params = self.SCENARIO_TYPES[scenario]
        self.world_size = 20.0
        self.dt = 0.1
        self.max_steps = 2000
        
        # 状态和动作空间
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )  # [x,y,vx,vy,goal_x,goal_y,min_obs_dist,step_ratio]
        
        # 初始化环境
        self.reset()
        
        # 用于渲染
        self.fig = None
        self.ax = None
    
    def _generate_obstacles(self):
        """根据场景类型生成障碍物"""
        self.obstacles = []
        
        if self.params["obstacle_type"] == "circle":
            # 生成圆形障碍物（稠密场景）
            for i in range(self.params["num_obstacles"]):
                # 随机位置（避开起点和目标区域）
                while True:
                    x = np.random.uniform(-self.world_size/3, self.world_size/3)
                    y = np.random.uniform(-self.world_size/3, self.world_size/3)
                    if np.linalg.norm([x,y]) > 2.0:  # 避开中心
                        # 检查与其他障碍物的距离
                        too_close = False
                        for obs in self.obstacles:
                            if np.linalg.norm([x,y] - obs.position) < obs.radius + 0.8:
                                too_close = True
                                break
                        if not too_close:
                            break
                
                radius = np.random.uniform(
                    self.params["obstacle_params"]["radius_range"][0],
                    self.params["obstacle_params"]["radius_range"][1]
                )
                
                self.obstacles.append(CircularObstacle([x, y], radius))
        
        elif self.params["obstacle_type"] == "rectangle":
            # 生成矩形障碍物（迷宫场景）- 预定义布局确保可通行性
            maze_layout = [
                # (center_x, center_y, width, height, angle)
                (0, 5.5, 5.0, 1.0, np.pi/4),     # 顶部横墙
                (0, -5.5, 5.0, 1.0, 0),    # 底部横墙
                (5.5, 0, 1.0, 5.0, np.pi/6),     # 右侧竖墙
                (-5.5, 0, 1.0, 5.0, 0),    # 左侧竖墙
                # (0, 2, 3.0, 1.0, 0),        # 中间横墙（上）
                # (0, -2, 3.0, 1.0, 0),       # 中间横墙（下）
                # (2.5, 0, 1.0, 3.0, 0),      # 右侧竖墙（中间）
                # (-2.5, 0, 1.0, 3.0, 0)      # 左侧竖墙（中间）
            ]
            
            for i, layout in enumerate(maze_layout):
                center_x, center_y, width, height, angle = layout
                self.obstacles.append(
                    RectangularObstacle(
                        [center_x, center_y],
                        width,
                        height,
                        angle
                    )
                )
    
    def _min_obstacle_distance(self):
        """计算到最近障碍物的距离（支持多类型）"""
        if not self.obstacles:
            return float('inf')
        
        min_dist = float('inf')
        for obs in self.obstacles:
            dist = obs.min_distance_to_point(self.pos)
            if dist < min_dist:
                min_dist = dist
        return min_dist
    
    def _check_collision(self):
        """✅ 通用碰撞检测（支持圆形和矩形）"""
        for obs in self.obstacles:
            if obs.contains_point(self.pos):
                return True
        return False
    
    def _get_obs(self):
        """构造观测向量"""
        min_obs_dist = self._min_obstacle_distance()
        step_ratio = self.steps / self.max_steps
        goal_relative = self.goal - self.pos
        
        return np.concatenate([
            self.pos,           # [x, y]
            self.vel,           # [vx, vy]
            goal_relative,      # [goal_x - x, goal_y - y]
            [min_obs_dist],     # min obstacle distance
            [step_ratio]        # normalized step count
        ])
    
    def _get_info(self):
        """返回额外信息"""
        return {
            "position": self.pos.copy(),
            "velocity": self.vel.copy(),
            "distance_to_goal": np.linalg.norm(self.pos - self.goal),
            "min_obstacle_distance": self._min_obstacle_distance(),
            "success": False,
            "collision": False
        }
    
    def reset(self, seed=None, options=None):
        """重置环境"""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # 设置起点和目标
        if self.scenario == "dense_circles":
            self.start = np.array([-6.0, np.random.uniform(-3, 3)])
            self.goal = np.array([6.0, np.random.uniform(-3, 3)])
        else:  # maze_rectangles
            self.start = np.array([-6.0, 0.0])
            self.goal = np.array([6.0, 0.0])
        
        # 生成障碍物
        self._generate_obstacles()
        
        # 重置状态
        self.pos = self.start.copy()
        self.vel = np.zeros(2)
        self.steps = 0
        self.trajectory = [self.pos.copy()]
        self.last_dist = np.linalg.norm(self.pos - self.goal)
        
        # 确保起点不在障碍物内
        for _ in range(100):  # 最多重试100次
            collision = self._check_collision()
            if not collision:
                break
            self.pos = self.start + np.random.uniform(-0.5, 0.5, 2)
            self.trajectory = [self.pos.copy()]
        
        return self._get_obs(), self._get_info()
    
    def step(self, action):
        """环境步进"""
        # Scale actions to physical units
        ax = action[0] * 3.0  # m/s^2
        ay = action[1] * 3.0
        
        # Update velocity (with damping for stability)
        self.vel = 0.85 * self.vel + self.dt * np.array([ax, ay])
        
        # Limit velocity magnitude
        vel_mag = np.linalg.norm(self.vel)
        if vel_mag > 4.0:  # max speed 4 m/s
            self.vel = self.vel / vel_mag * 4.0
        
        # Update position
        new_pos = self.pos + self.vel * self.dt
        
        # Clip to world boundaries with margin
        boundary_margin = 0.5
        new_pos = np.clip(
            new_pos, 
            -self.world_size/2 + boundary_margin, 
            self.world_size/2 - boundary_margin
        )
        
        # Record trajectory
        self.trajectory.append(new_pos.copy())
        
        # Calculate current distance to goal
        current_dist = np.linalg.norm(new_pos - self.goal)
        dist_change = self.last_dist - current_dist  # Positive = moving closer
        
        # Check termination conditions
        collision = self._check_collision()
        success = current_dist < 0.5
        truncated = self.steps >= self.max_steps - 1
        
        # Calculate reward
        min_obs_dist = self._min_obstacle_distance()
        
        # Core reward components
        goal_reward = 1.5 * dist_change  # Primary objective
        safety_penalty = -2.0 * np.exp(-min_obs_dist / 0.5)  # Exponential safety
        time_penalty = -0.02  # Small penalty for time efficiency
        success_bonus = 15.0 if success else 0.0
        collision_penalty = -10.0 if collision else 0.0
        
        reward = (
            goal_reward + 
            safety_penalty + 
            time_penalty + 
            success_bonus + 
            collision_penalty
        )
        
        # Update state
        self.pos = new_pos
        self.last_dist = current_dist
        self.steps += 1
        
        # Prepare observation and info
        obs = self._get_obs()
        info = self._get_info()
        info.update({
            "success": success,
            "collision": collision,
            "dist_change": dist_change,
            "min_obs_dist": min_obs_dist
        })
        
        terminated = success or collision
        truncated = truncated or terminated
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """渲染环境"""
        if self.render_mode is None:
            return
        
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(10, 10))
            plt.ion()
        
        self.ax.clear()
        
        # Set up plot
        self.ax.set_xlim(-self.world_size/2, self.world_size/2)
        self.ax.set_ylim(-self.world_size/2, self.world_size/2)
        self.ax.set_aspect('equal')
        self.ax.set_title(f'{self.params["description"]} | Step: {self.steps}/{self.max_steps}')
        self.ax.set_xlabel('X Position (m)')
        self.ax.set_ylabel('Y Position (m)')
        self.ax.grid(True, alpha=0.3)
        
        # Draw world boundaries
        boundary = Rectangle(
            (-self.world_size/2, -self.world_size/2),
            self.world_size, self.world_size,
            fill=False, color='black', linestyle='--', alpha=0.5
        )
        self.ax.add_patch(boundary)
        
        # Draw obstacles
        for obs in self.obstacles:
            if isinstance(obs, CircularObstacle):
                circle = Circle(obs.position, obs.radius, color='red', alpha=0.4)
                self.ax.add_patch(circle)
                # Draw center point
                self.ax.plot(obs.position[0], obs.position[1], 'ro', markersize=3)
            elif isinstance(obs, RectangularObstacle):
                boundary_pts = obs.get_boundary_points()
                polygon = Polygon(boundary_pts, color='blue', alpha=0.4)
                self.ax.add_patch(polygon)
                # Draw center point
                self.ax.plot(obs.center[0], obs.center[1], 'bo', markersize=3)
        
        # Draw trajectory
        if len(self.trajectory) > 1:
            traj = np.array(self.trajectory)
            self.ax.plot(traj[:, 0], traj[:, 1], 'g-', linewidth=2, alpha=0.7, label='Trajectory')
        
        # Draw start, goal, and current position
        self.ax.scatter(self.start[0], self.start[1], c='green', s=150, marker='o', label='Start', edgecolors='black')
        self.ax.scatter(self.goal[0], self.goal[1], c='gold', s=200, marker='*', label='Goal', edgecolors='black')
        self.ax.scatter(self.pos[0], self.pos[1], c='cyan', s=120, marker='s', label='Drone', edgecolors='black')
        
        # Draw goal direction vector
        goal_dir = (self.goal - self.pos)
        if np.linalg.norm(goal_dir) > 0:
            goal_dir = goal_dir / np.linalg.norm(goal_dir) * 2.0
            self.ax.arrow(
                self.pos[0], self.pos[1], 
                goal_dir[0], goal_dir[1],
                head_width=0.3, head_length=0.4, fc='purple', ec='purple', alpha=0.8,
                label='Goal Direction'
            )
        
        # Draw velocity vector
        if np.linalg.norm(self.vel) > 0.1:
            vel_scale = 1.0
            self.ax.arrow(
                self.pos[0], self.pos[1],
                self.vel[0] * vel_scale, self.vel[1] * vel_scale,
                head_width=0.2, head_length=0.3, fc='orange', ec='orange', alpha=0.8,
                label='Velocity'
            )
        
        # Draw minimum obstacle distance circle
        min_obs_dist = self._min_obstacle_distance()
        if min_obs_dist < 2.0:  # 只在接近时显示
            safety_circle = Circle(self.pos, min_obs_dist, color='yellow', alpha=0.2, linestyle='--')
            self.ax.add_patch(safety_circle)
        
        # Add legend
        handles, labels = self.ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        self.ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        # Add text info
        info_text = (
            f"Pos: ({self.pos[0]:.1f}, {self.pos[1]:.1f})\n"
            f"Vel: ({self.vel[0]:.1f}, {self.vel[1]:.1f})\n"
            f"Dist to Goal: {np.linalg.norm(self.pos - self.goal):.1f}m\n"
            f"Min Obs Dist: {min_obs_dist:.1f}m\n"
            f"Scenario: {self.scenario}"
        )
        self.ax.text(0.02, 0.02, info_text, transform=self.ax.transAxes,
                    bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
        
        plt.tight_layout()
        
        if self.render_mode == "human":
            plt.pause(0.001)
    
    def close(self):
        """清理资源"""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
    
    def get_optimal_path_length(self):
        """计算最优路径长度（直线距离）"""
        return np.linalg.norm(self.start - self.goal)
    
    def get_metrics(self):
        """计算导航指标"""
        traj = np.array(self.trajectory)
        path_length = 0.0
        for i in range(1, len(traj)):
            path_length += np.linalg.norm(traj[i] - traj[i-1])
        
        success = np.linalg.norm(self.pos - self.goal) < 0.5
        optimal_length = self.get_optimal_path_length()
        
        # SPL = Success weighted by Path Length
        spl = success * (optimal_length / max(path_length, optimal_length))
        
        return {
            "success": success,
            "path_length": path_length,
            "SPL": spl,
            "steps": self.steps,
            "min_obstacle_distance": self._min_obstacle_distance(),
            "collision": self._check_collision()
        }
        
        
        
# TODO

    """支持圆形和矩形障碍物的导航环境"""
    
    SCENARIO_TYPES = {
        "dense_circles": {
            "description": "dense cicles environment",
            "obstacle_type": "circle",
            "num_obstacles": 12,
            "obstacle_params": {"radius_range": [0.4, 0.9]}
        },
        "maze_rectangles": {
            "description": "maze rectangle environment", 
            "obstacle_type": "rectangle",
            "num_obstacles": 4,
            "obstacle_params": {
                "width_range": [1.0, 3.0],
                "height_range": [1.0, 3.0],
                "angle_range": [0, np.pi/4]
            }
        }
    }
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    
    def __init__(self, scenario="dense_circles", render_mode=None):
        super().__init__()
        self.scenario = scenario
        self.render_mode = render_mode
        
        # 验证场景类型
        if scenario not in self.SCENARIO_TYPES:
            raise ValueError(f"Invalid scenario type: {scenario}. Choose from {list(self.SCENARIO_TYPES.keys())}")
        
        # 场景参数
        self.params = self.SCENARIO_TYPES[scenario]
        self.world_size = 20.0
        self.dt = 0.1
        self.max_steps = 2000
        
        # 状态和动作空间
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )  # [x,y,vx,vy,goal_x,goal_y,min_obs_dist,step_ratio]
        
        # 初始化环境
        self.reset()
        
        # 用于渲染
        self.fig = None
        self.ax = None
    
    def _generate_obstacles(self):
        """根据场景类型生成障碍物"""
        self.obstacles = []
        
        if self.params["obstacle_type"] == "circle":
            # 生成圆形障碍物（稠密场景）
            for i in range(self.params["num_obstacles"]):
                # 随机位置（避开起点和目标区域）
                while True:
                    x = np.random.uniform(-self.world_size/3, self.world_size/3)
                    y = np.random.uniform(-self.world_size/3, self.world_size/3)
                    if np.linalg.norm([x,y]) > 2.0:  # 避开中心
                        # 检查与其他障碍物的距离
                        too_close = False
                        for obs in self.obstacles:
                            if np.linalg.norm([x,y] - obs.position) < obs.radius + 0.8:
                                too_close = True
                                break
                        if not too_close:
                            break
                
                radius = np.random.uniform(
                    self.params["obstacle_params"]["radius_range"][0],
                    self.params["obstacle_params"]["radius_range"][1]
                )
                
                self.obstacles.append(CircularObstacle([x, y], radius))
        
        elif self.params["obstacle_type"] == "rectangle":
            # 生成矩形障碍物（迷宫场景）- 预定义布局确保可通行性
            maze_layout = [
                # (center_x, center_y, width, height, angle)
                (0, 5.5, 10.0, 1.0, 0),     # 顶部横墙
                (0, -5.5, 10.0, 1.0, 0),    # 底部横墙
                (5.5, 0, 1.0, 10.0, 0),     # 右侧竖墙
                (-5.5, 0, 1.0, 10.0, 0),    # 左侧竖墙
                # (0, 2, 3.0, 1.0, 0),        # 中间横墙（上）
                # (0, -2, 3.0, 1.0, 0),       # 中间横墙（下）
                # (2.5, 0, 1.0, 3.0, 0),      # 右侧竖墙（中间）
                # (-2.5, 0, 1.0, 3.0, 0)      # 左侧竖墙（中间）
            ]
            
            for i, layout in enumerate(maze_layout):
                center_x, center_y, width, height, angle = layout
                self.obstacles.append(
                    RectangularObstacle(
                        [center_x, center_y],
                        width,
                        height,
                        angle
                    )
                )
    
    def _min_obstacle_distance(self):
        """计算到最近障碍物的距离（支持多类型）"""
        if not self.obstacles:
            return float('inf')
        
        min_dist = float('inf')
        for obs in self.obstacles:
            dist = obs.min_distance_to_point(self.pos)
            if dist < min_dist:
                min_dist = dist
        return min_dist
    
    def _check_collision(self):
        """✅ 通用碰撞检测（支持圆形和矩形）"""
        for obs in self.obstacles:
            if obs.contains_point(self.pos):
                return True
        return False
    
    def _get_obs(self):
        """构造观测向量"""
        min_obs_dist = self._min_obstacle_distance()
        step_ratio = self.steps / self.max_steps
        goal_relative = self.goal - self.pos
        
        return np.concatenate([
            self.pos,           # [x, y]
            self.vel,           # [vx, vy]
            goal_relative,      # [goal_x - x, goal_y - y]
            [min_obs_dist],     # min obstacle distance
            [step_ratio]        # normalized step count
        ])
    
    def _get_info(self):
        """返回额外信息"""
        return {
            "position": self.pos.copy(),
            "velocity": self.vel.copy(),
            "distance_to_goal": np.linalg.norm(self.pos - self.goal),
            "min_obstacle_distance": self._min_obstacle_distance(),
            "success": False,
            "collision": False
        }
    
    def reset(self, seed=None, options=None):
        """重置环境"""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # 设置起点和目标
        if self.scenario == "dense_circles":
            self.start = np.array([-6.0, np.random.uniform(-3, 3)])
            self.goal = np.array([6.0, np.random.uniform(-3, 3)])
        else:  # maze_rectangles
            self.start = np.array([-6.0, 0.0])
            self.goal = np.array([6.0, 0.0])
        
        # 生成障碍物
        self._generate_obstacles()
        
        # 重置状态
        self.pos = self.start.copy()
        self.vel = np.zeros(2)
        self.steps = 0
        self.trajectory = [self.pos.copy()]
        self.last_dist = np.linalg.norm(self.pos - self.goal)
        
        # 确保起点不在障碍物内
        for _ in range(100):  # 最多重试100次
            collision = self._check_collision()
            if not collision:
                break
            self.pos = self.start + np.random.uniform(-0.5, 0.5, 2)
            self.trajectory = [self.pos.copy()]
        
        return self._get_obs(), self._get_info()
    
    def step(self, action):
        """环境步进"""
        # Scale actions to physical units
        ax = action[0] * 3.0  # m/s^2
        ay = action[1] * 3.0
        
        # Update velocity (with damping for stability)
        self.vel = 0.85 * self.vel + self.dt * np.array([ax, ay])
        
        # Limit velocity magnitude
        vel_mag = np.linalg.norm(self.vel)
        if vel_mag > 4.0:  # max speed 4 m/s
            self.vel = self.vel / vel_mag * 4.0
        
        # Update position
        new_pos = self.pos + self.vel * self.dt
        
        # Clip to world boundaries with margin
        boundary_margin = 0.5
        new_pos = np.clip(
            new_pos, 
            -self.world_size/2 + boundary_margin, 
            self.world_size/2 - boundary_margin
        )
        
        # Record trajectory
        self.trajectory.append(new_pos.copy())
        
        # Calculate current distance to goal
        current_dist = np.linalg.norm(new_pos - self.goal)
        dist_change = self.last_dist - current_dist  # Positive = moving closer
        
        # Check termination conditions
        collision = self._check_collision()
        success = current_dist < 0.5
        truncated = self.steps >= self.max_steps - 1
        
        # Calculate reward
        min_obs_dist = self._min_obstacle_distance()
        
        # Core reward components
        goal_reward = 1.5 * dist_change  # Primary objective
        safety_penalty = -2.0 * np.exp(-min_obs_dist / 0.5)  # Exponential safety
        time_penalty = -0.02  # Small penalty for time efficiency
        success_bonus = 15.0 if success else 0.0
        collision_penalty = -10.0 if collision else 0.0
        
        reward = (
            goal_reward + 
            safety_penalty + 
            time_penalty + 
            success_bonus + 
            collision_penalty
        )
        
        # Update state
        self.pos = new_pos
        self.last_dist = current_dist
        self.steps += 1
        
        # Prepare observation and info
        obs = self._get_obs()
        info = self._get_info()
        info.update({
            "success": success,
            "collision": collision,
            "dist_change": dist_change,
            "min_obs_dist": min_obs_dist
        })
        
        terminated = success or collision
        truncated = truncated or terminated
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """渲染环境"""
        if self.render_mode is None:
            return
        
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(10, 10))
            plt.ion()
        
        self.ax.clear()
        
        # Set up plot
        self.ax.set_xlim(-self.world_size/2, self.world_size/2)
        self.ax.set_ylim(-self.world_size/2, self.world_size/2)
        self.ax.set_aspect('equal')
        self.ax.set_title(f'{self.params["description"]} | Step: {self.steps}/{self.max_steps}')
        self.ax.set_xlabel('X Position (m)')
        self.ax.set_ylabel('Y Position (m)')
        self.ax.grid(True, alpha=0.3)
        
        # Draw world boundaries
        boundary = Rectangle(
            (-self.world_size/2, -self.world_size/2),
            self.world_size, self.world_size,
            fill=False, color='black', linestyle='--', alpha=0.5
        )
        self.ax.add_patch(boundary)
        
        # Draw obstacles
        for obs in self.obstacles:
            if isinstance(obs, CircularObstacle):
                circle = Circle(obs.position, obs.radius, color='red', alpha=0.4)
                self.ax.add_patch(circle)
                # Draw center point
                self.ax.plot(obs.position[0], obs.position[1], 'ro', markersize=3)
            elif isinstance(obs, RectangularObstacle):
                boundary_pts = obs.get_boundary_points()
                polygon = Polygon(boundary_pts, color='blue', alpha=0.4)
                self.ax.add_patch(polygon)
                # Draw center point
                self.ax.plot(obs.center[0], obs.center[1], 'bo', markersize=3)
        
        # Draw trajectory
        if len(self.trajectory) > 1:
            traj = np.array(self.trajectory)
            self.ax.plot(traj[:, 0], traj[:, 1], 'g-', linewidth=2, alpha=0.7, label='Trajectory')
        
        # Draw start, goal, and current position
        self.ax.scatter(self.start[0], self.start[1], c='green', s=150, marker='o', label='Start', edgecolors='black')
        self.ax.scatter(self.goal[0], self.goal[1], c='gold', s=200, marker='*', label='Goal', edgecolors='black')
        self.ax.scatter(self.pos[0], self.pos[1], c='cyan', s=120, marker='s', label='Drone', edgecolors='black')
        
        # Draw goal direction vector
        goal_dir = (self.goal - self.pos)
        if np.linalg.norm(goal_dir) > 0:
            goal_dir = goal_dir / np.linalg.norm(goal_dir) * 2.0
            self.ax.arrow(
                self.pos[0], self.pos[1], 
                goal_dir[0], goal_dir[1],
                head_width=0.3, head_length=0.4, fc='purple', ec='purple', alpha=0.8,
                label='Goal Direction'
            )
        
        # Draw velocity vector
        if np.linalg.norm(self.vel) > 0.1:
            vel_scale = 1.0
            self.ax.arrow(
                self.pos[0], self.pos[1],
                self.vel[0] * vel_scale, self.vel[1] * vel_scale,
                head_width=0.2, head_length=0.3, fc='orange', ec='orange', alpha=0.8,
                label='Velocity'
            )
        
        # Draw minimum obstacle distance circle
        min_obs_dist = self._min_obstacle_distance()
        if min_obs_dist < 2.0:  # 只在接近时显示
            safety_circle = Circle(self.pos, min_obs_dist, color='yellow', alpha=0.2, linestyle='--')
            self.ax.add_patch(safety_circle)
        
        # Add legend
        handles, labels = self.ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        self.ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        # Add text info
        info_text = (
            f"Pos: ({self.pos[0]:.1f}, {self.pos[1]:.1f})\n"
            f"Vel: ({self.vel[0]:.1f}, {self.vel[1]:.1f})\n"
            f"Dist to Goal: {np.linalg.norm(self.pos - self.goal):.1f}m\n"
            f"Min Obs Dist: {min_obs_dist:.1f}m\n"
            f"Scenario: {self.scenario}"
        )
        self.ax.text(0.02, 0.02, info_text, transform=self.ax.transAxes,
                    bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
        
        plt.tight_layout()
        
        if self.render_mode == "human":
            plt.pause(0.001)
    
    def close(self):
        """清理资源"""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
    
    def get_optimal_path_length(self):
        """计算最优路径长度（直线距离）"""
        return np.linalg.norm(self.start - self.goal)
    
    def get_metrics(self):
        """计算导航指标"""
        traj = np.array(self.trajectory)
        path_length = 0.0
        for i in range(1, len(traj)):
            path_length += np.linalg.norm(traj[i] - traj[i-1])
        
        success = np.linalg.norm(self.pos - self.goal) < 0.5
        optimal_length = self.get_optimal_path_length()
        
        # SPL = Success weighted by Path Length
        spl = success * (optimal_length / max(path_length, optimal_length))
        
        return {
            "success": success,
            "path_length": path_length,
            "SPL": spl,
            "steps": self.steps,
            "min_obstacle_distance": self._min_obstacle_distance(),
            "collision": self._check_collision()
        }
        