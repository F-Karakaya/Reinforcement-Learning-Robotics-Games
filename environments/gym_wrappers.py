import gymnasium as gym
import numpy as np
from typing import Optional, Tuple, Dict, Any

class NormalizeObservationWrapper(gym.ObservationWrapper):
    """
    Normalizes observations to a standard range (typically [-1, 1] or [0, 1]).
    
    This is crucial for neural network stability. Large input values can lead to 
    exploding gradients or slow convergence.
    """
    def __init__(self, env: gym.Env, low: float = -1.0, high: float = 1.0):
        super().__init__(env)
        self.low = low
        self.high = high
        
        # We assume the observation space is a Box (continuous)
        assert isinstance(env.observation_space, gym.spaces.Box), "NormalizeObservationWrapper only supports Box observation spaces."
        
        self.obs_low = env.observation_space.low
        self.obs_high = env.observation_space.high
        
        # update observation space to the new range
        self.observation_space = gym.spaces.Box(
            low=low, high=high, shape=env.observation_space.shape, dtype=np.float32
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        # Scale to [0, 1]
        obs_std = (observation - self.obs_low) / (self.obs_high - self.obs_low + 1e-8)
        # Scale to [low, high]
        obs_scaled = obs_std * (self.high - self.low) + self.low
        return obs_scaled.astype(np.float32)

class SparseRewardWrapper(gym.RewardWrapper):
    """
    Modifies the reward to be sparse: only gives a reward when the goal is reached.
    Example: +1 for goal, 0 otherwise (or small penalty).
    
    Useful or testing exploration capabilities of RL algorithms.
    """
    def __init__(self, env: gym.Env, goal_reward: float = 100.0, step_penalty: float = -0.1):
        super().__init__(env)
        self.goal_reward = goal_reward
        self.step_penalty = step_penalty

    def reward(self, reward: float) -> float:
        # We assume the underlying env returns a large positive reward for success
        # This is a simplification; in a real scenario, we might check env.unwrapped info
        if reward > 0: 
            return self.goal_reward
        else:
            return self.step_penalty

class TimeLimitWrapper(gym.Wrapper):
    """
    Limits the number of steps per episode.
    
    Prevents the agent from getting stuck in infinite loops and ensures
    episodes terminate to provide learning updates.
    """
    def __init__(self, env: gym.Env, max_steps: int = 100):
        super().__init__(env)
        self.max_steps = max_steps
        self.current_step = 0

    def reset(self, **kwargs):
        self.current_step = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        self.current_step += 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        if self.current_step >= self.max_steps:
            truncated = True
        
        return obs, reward, terminated, truncated, info

class HistoryWrapper(gym.ObservationWrapper):
    """
    Stacks past observations to provide temporal context.
    
    This is essential for non-Markovian environments where the current state
    observation doesn't fully capture the state (e.g. velocity not explicitly given).
    """
    def __init__(self, env: gym.Env, history_length: int = 4):
        super().__init__(env)
        self.history_length = history_length
        self.buffer = np.zeros((history_length,) + env.observation_space.shape, dtype=env.observation_space.dtype)
        
        # Flatten the observation space if we are stacking frames for a dense net,
        # or keep dimensions for CNNs. Here we assume flat vectors for simplicity.
        low = np.tile(env.observation_space.low, history_length)
        high = np.tile(env.observation_space.high, history_length)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=env.observation_space.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.buffer[:] = obs
        return self.observation(obs), info

    def observation(self, observation: np.ndarray) -> np.ndarray:
        self.buffer = np.roll(self.buffer, -1, axis=0)
        self.buffer[-1] = observation
        return self.buffer.flatten()

class LoggingWrapper(gym.Wrapper):
    """
    Logs episode statistics such as total reward and episode length.
    """
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_reward = 0
        self.current_length = 0

    def reset(self, **kwargs):
        self.current_reward = 0
        self.current_length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_reward += reward
        self.current_length += 1
        
        if terminated or truncated:
            self.episode_rewards.append(self.current_reward)
            self.episode_lengths.append(self.current_length)
            info['episode_reward'] = self.current_reward
            info['episode_length'] = self.current_length
            
        return obs, reward, terminated, truncated, info
