import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, List

class RobotNavEnv(gym.Env):
    """
    Continuous 2D Robot Navigation Environment.
    
    The agent controls a robot in a continuous 2D plane with obstacles.
    State representation includes LIDAR-like sensor readings.
    
    Observation Space: Box(low, high) - [robot_x, robot_y, robot_theta, goal_dist, goal_angle, *lidar_readings]
    Action Space: Box(low=-1, high=1, shape=(2,)) - [linear_velocity, angular_velocity]
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None):
        super().__init__()
        self.render_mode = render_mode
        self.width = 10.0
        self.height = 10.0
        
        # Action space: [v, w] (linear vel, angular vel)
        # v in [-1, 1], w in [-1, 1] (normalized, wrapped to actual limits in step)
        self.action_space = spaces.Box(low=np.array([-1.0, -1.0]), high=np.array([1.0, 1.0]), dtype=np.float32)
        
        # Config
        self.lidar_rays = 8 # Number of range sensors
        self.lidar_max_range = 3.0
        self.goal_threshold = 0.5
        self.collision_threshold = 0.3
        self.max_steps = 500
        
        # Obs: [x, y, theta, dist_to_goal, angle_to_goal, ...lidar]
        # Total dims: 5 + lidar_rays
        # Obs bounds: 
        # x, y: [0, 10] (slightly more for safety)
        # theta: [-pi, pi]
        # goal_dist: [0, 15]
        # goal_angle: [-pi, pi]
        # lidar: [0, 3]
        
        low = np.array([0, 0, -np.pi, 0, -np.pi] + [0]*self.lidar_rays, dtype=np.float32)
        high = np.array([self.width, self.height, np.pi, 20.0, np.pi] + [self.lidar_max_range]*self.lidar_rays, dtype=np.float32)
        
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        # Obstacles (circular): (x, y, radius)
        self.obstacles = [
            (3.0, 3.0, 1.0),
            (7.0, 7.0, 1.0),
            (3.0, 7.0, 1.0),
            (7.0, 3.0, 1.0),
            (5.0, 5.0, 1.5)
        ]
        
        self.reset()

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        
        # Randomize start and goal
        # Ensure they are not too close and not inside obstacles
        while True:
            self.agent_pos = np.random.uniform(0.5, 9.5, size=(2,))
            if not self._check_collision(self.agent_pos):
                break
                
        while True:
            self.goal_pos = np.random.uniform(0.5, 9.5, size=(2,))
            if np.linalg.norm(self.goal_pos - self.agent_pos) > 4.0 and not self._check_collision(self.goal_pos):
                break
                
        self.agent_theta = np.random.uniform(-np.pi, np.pi)
        self.current_step = 0
        self.path_history = [self.agent_pos.copy()]
        
        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        
        # Unpack and scale actions
        # Action is normalized [-1, 1], we assume max_v = 1.0, max_w = 1.0
        v = np.clip(action[0], -1.0, 1.0) * 0.5 # Max speed 0.5 m/s
        w = np.clip(action[1], -1.0, 1.0) * 1.5 # Max turn 1.5 rad/s
        
        # Kinematics (Unicycle model)
        # x_new = x + v * cos(theta) * dt
        # y_new = y + v * sin(theta) * dt
        # theta_new = theta + w * dt
        dt = 0.1
        
        self.agent_pos[0] += v * np.cos(self.agent_theta) * dt
        self.agent_pos[1] += v * np.sin(self.agent_theta) * dt
        self.agent_theta += w * dt
        
        # Normalize theta to [-pi, pi]
        self.agent_theta = (self.agent_theta + np.pi) % (2 * np.pi) - np.pi
        
        self.path_history.append(self.agent_pos.copy())
        
        # Checks
        dist_to_goal = np.linalg.norm(self.agent_pos - self.goal_pos)
        collided = self._check_collision(self.agent_pos) or \
                   not (0 <= self.agent_pos[0] <= self.width and 0 <= self.agent_pos[1] <= self.height)
        
        # Rewards
        reward = -0.01 # Step penalty
        terminated = False
        truncated = False
        
        if dist_to_goal < self.goal_threshold:
            reward += 10.0
            terminated = True
            # print("Goal Reached!")
        elif collided:
            reward -= 10.0
            terminated = True
            # print("Collided!")
        else:
            # Dense reward: Progress towards goal
            # This can help learning but also bias it.
            # We add a small bonus for getting closer.
            # (In a rigorous setup we'd use potential-based shaping)
            pass
            
        if self.current_step >= self.max_steps:
            truncated = True
            
        info = {
            "success": dist_to_goal < self.goal_threshold,
            "collision": collided
        }
            
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        # 1. State
        dist_to_goal = np.linalg.norm(self.goal_pos - self.agent_pos)
        angle_to_goal = np.arctan2(self.goal_pos[1] - self.agent_pos[1], self.goal_pos[0] - self.agent_pos[0]) - self.agent_theta
        # Normalize angle to [-pi, pi]
        angle_to_goal = (angle_to_goal + np.pi) % (2 * np.pi) - np.pi
        
        # 2. Lidar (Simulated raycasting)
        lidar_readings = np.full(self.lidar_rays, self.lidar_max_range)
        ray_angles = np.linspace(-np.pi/2, np.pi/2, self.lidar_rays) + self.agent_theta
        
        for i, angle in enumerate(ray_angles):
            # Simple ray marching
            for r in np.linspace(0, self.lidar_max_range, 20):
                check_x = self.agent_pos[0] + r * np.cos(angle)
                check_y = self.agent_pos[1] + r * np.sin(angle)
                
                # Check bounds
                if not (0 <= check_x <= self.width and 0 <= check_y <= self.height):
                    lidar_readings[i] = r
                    break
                    
                # Check obstacles
                hit = False
                for ox, oy, orad in self.obstacles:
                    if np.sqrt((check_x - ox)**2 + (check_y - oy)**2) <= orad:
                        lidar_readings[i] = r
                        hit = True
                        break
                if hit:
                    break
                    
        obs = np.concatenate([
            self.agent_pos, # 2
            [self.agent_theta], # 1
            [dist_to_goal], # 1
            [angle_to_goal], # 1
            lidar_readings # 8
        ])
        return obs.astype(np.float32)

    def _check_collision(self, pos):
        for x, y, r in self.obstacles:
            if np.linalg.norm(pos - np.array([x, y])) < (r + self.collision_threshold):
                return True
        return False

    def render(self):
        if self.render_mode is None:
            return
            
        if self.render_mode == "human" or self.render_mode == "rgb_array":
             # Create figure lazily or clear existing
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.set_xlim(0, self.width)
            ax.set_ylim(0, self.height)
            ax.set_aspect('equal')
            ax.grid(True)
            
            # Draw Obstacles
            for x, y, r in self.obstacles:
                circle = patches.Circle((x, y), r, color='gray')
                ax.add_patch(circle)
                
            # Draw Goal
            goal_circle = patches.Circle(self.goal_pos, self.goal_threshold, color='green', alpha=0.5, label='Goal')
            ax.add_patch(goal_circle)
            
            # Draw Robot trajectory
            if len(self.path_history) > 1:
                path = np.array(self.path_history)
                ax.plot(path[:, 0], path[:, 1], 'b--', alpha=0.5)
            
            # Draw Robot
            robot = patches.Circle(self.agent_pos, 0.3, color='blue', label='Robot')
            ax.add_patch(robot)
            
            # Draw Heading
            ax.arrow(self.agent_pos[0], self.agent_pos[1], 
                     0.5 * np.cos(self.agent_theta), 0.5 * np.sin(self.agent_theta), 
                     head_width=0.2, color='black')
                     
            ax.legend(loc='upper right')
            ax.set_title("Robot Navigation (PPO)")

            if self.render_mode == "rgb_array":
                fig.canvas.draw()
                data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                plt.close(fig)
                return data
                
            if self.render_mode == "human":
                plt.show(block=False)
                plt.pause(0.01)
                plt.close(fig)
