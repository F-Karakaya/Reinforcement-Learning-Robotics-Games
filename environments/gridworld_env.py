import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, Tuple

class GridWorldEnv(gym.Env):
    """
    A minimal custom GridWorld environment for tabular RL (Q-Learning).
    
    The agent starts at a specific position and must navigate to a goal position
    avoiding obstacles.
    
    Observation Space: Discrete(grid_size * grid_size) or box (x, y)
    Action Space: Discrete(4) - Up, Down, Left, Right
    Rewards: +10 for goal, -1 for step, -5 for obstacle collision
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, grid_size: int = 10, goal_pos: Tuple[int, int] = (9, 9), 
                 start_pos: Tuple[int, int] = (0, 0), render_mode: Optional[str] = None):
        super().__init__()
        
        self.grid_size = grid_size
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.render_mode = render_mode
        self.agent_pos = start_pos
        
        # Define actions: 0: Up, 1: Down, 2: Left, 3: Right
        self.action_space = spaces.Discrete(4)
        
        # Define observation space: Flattened grid index
        self.observation_space = spaces.Discrete(grid_size * grid_size)
        
        # Define obstacles (simple fixed map for reproducibility)
        self.obstacles = [
            (3, 3), (3, 4), (3, 5), (3, 6),
            (7, 3), (7, 4), (7, 5), (7, 6),
            (5, 5)
        ]
        
        self.window = None
        self.clock = None

    def _get_obs(self):
        """Convert (x, y) coordinates to flattened index."""
        x, y = self.agent_pos
        return x * self.grid_size + y

    def _get_info(self):
        return {"distance_to_goal": np.abs(self.agent_pos[0] - self.goal_pos[0]) + 
                                    np.abs(self.agent_pos[1] - self.goal_pos[1])}

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), self._get_info()

    def step(self, action):
        # Action mappings
        # 0: Up (-1 x), 1: Down (+1 x), 2: Left (-1 y), 3: Right (+1 y)
        # Note: We use matrix coordinates: x=row, y=col. (0,0) is top-left.
        
        dx, dy = 0, 0
        if action == 0:   # Up
            dx = -1
        elif action == 1: # Down
            dx = 1
        elif action == 2: # Left
            dy = -1
        elif action == 3: # Right
            dy = 1
            
        new_pos = (self.agent_pos[0] + dx, self.agent_pos[1] + dy)
        
        # Boundary checks
        if not (0 <= new_pos[0] < self.grid_size and 0 <= new_pos[1] < self.grid_size):
            new_pos = self.agent_pos  # Hit wall, stay put
        
        # Obstacle check
        if new_pos in self.obstacles:
            new_pos = self.agent_pos # Hit obstacle, stay put
            reward = -5.0
            terminated = False
        elif new_pos == self.goal_pos:
            reward = 100.0 # Goal reached
            terminated = True
        else:
            reward = -1.0 # Step penalty
            terminated = False
            
        self.agent_pos = new_pos
        truncated = False
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        if self.render_mode is None:
            return
            
        if self.window is None and self.render_mode == "human":
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(5, 5))
            self.window = True

        if self.render_mode == "rgb_array":
            fig, ax = plt.subplots(figsize=(5, 5))
        else:
            ax = self.ax
            ax.clear()

        # Draw Grid
        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_xticks(np.arange(0, self.grid_size, 1))
        ax.set_yticks(np.arange(0, self.grid_size, 1))
        ax.grid(True)
        ax.invert_yaxis() # Matrix coordinates
        
        # Draw Obstacles (Black squares)
        for (r, c) in self.obstacles:
            # Matplotlib Rectangle takes (xy) bottom-left, width, height
            # But we inverted y-axis, so (c, r) corresponds to x=c, y=r
            rect = patches.Rectangle((c, r), 1, 1, linewidth=1, edgecolor='black', facecolor='black')
            ax.add_patch(rect)
            
        # Draw Goal (Green)
        goal_r, goal_c = self.goal_pos
        rect = patches.Rectangle((goal_c, goal_r), 1, 1, linewidth=1, edgecolor='green', facecolor='lime')
        ax.add_patch(rect)
        
        # Draw Agent (Blue circle)
        agent_r, agent_c = self.agent_pos
        # Center of the cell is (c + 0.5, r + 0.5)
        circle = patches.Circle((agent_c + 0.5, agent_r + 0.5), 0.3, color='blue', label='Agent')
        ax.add_patch(circle)
        
        ax.set_title("GridWorld Q-Learning Environment")
        
        if self.render_mode == "human":
            plt.draw()
            plt.pause(0.1)
        elif self.render_mode == "rgb_array":
            fig.canvas.draw()
            # Convert canvas to image
            data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return data
            
    def close(self):
        if self.window:
            plt.close(self.fig)
