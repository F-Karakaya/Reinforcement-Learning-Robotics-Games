import numpy as np
import pickle
import os
from typing import Tuple, Dict, Optional, Union

class QLearningAgent:
    """
    Tabular Q-Learning Agent.
    
    Q-Learning is an off-policy value-based algorithm. It maintains a Q-table
    Q(s, a) which estimates the expected cumulative future reward for taking action 'a'
    in state 's' and acting optimally thereafter.
    
    The update rule is:
    Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max_a' Q(s', a') - Q(s, a))
    
    where:
    - alpha: learning rate
    - gamma: discount factor
    """
    def __init__(self, 
                 state_space_size: int, 
                 action_space_size: int, 
                 learning_rate: float = 0.1, 
                 discount_factor: float = 0.99, 
                 epsilon: float = 1.0, 
                 epsilon_decay: float = 0.995, 
                 min_epsilon: float = 0.01):
        """
        Initialize the Q-Learning agent.
        
        Args:
            state_space_size: Number of discrete states (e.g. grid_size * grid_size)
            action_space_size: Number of discrete actions
            learning_rate (alpha): How much to update Q-values (0.0 < alpha <= 1.0)
            discount_factor (gamma): Importance of future rewards (0.0 <= gamma <= 1.0)
            epsilon: Initial exploration probability
            epsilon_decay: Factor to multiply epsilon by after each episode
            min_epsilon: Minimum exploration probability
        """
        self.state_space_size = state_space_size
        self.action_space_size = action_space_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros((state_space_size, action_space_size))
        
    def get_action(self, state: int, training: bool = True) -> int:
        """
        Select an action using epsilon-greedy strategy if training, else greedy.
        
        Args:
            state: Current state index
            training: Whether to explore (True) or exploit (False)
            
        Returns:
            Selected action index
        """
        # Exploration: Random action
        if training and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_space_size)
        
        # Exploitation: Best known action
        # If multiple actions have max Q-value, pick randomly among them to avoid bias
        best_action_indices = np.where(self.q_table[state] == np.max(self.q_table[state]))[0]
        return np.random.choice(best_action_indices)

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """
        Update the Q-table based on the Bellman equation.
        
        Args:
            state: Previous state index
            action: Action taken
            reward: Reward received
            next_state: New state index after action
            done: Whether the episode terminated
        """
        # Target Q value
        if done:
            target = reward
        else:
            # Bellman Optimality Equation part: r + gamma * max Q(s', a')
            target = reward + self.gamma * np.max(self.q_table[next_state])
        
        # Current Q value
        current_q = self.q_table[state, action]
        
        # Q-Learning update
        self.q_table[state, action] = current_q + self.lr * (target - current_q)

    def decay_epsilon(self):
        """Reduce exploration probability over time."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save(self, filepath: str):
        """Save the Q-table to a file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon
            }, f)
        print(f"Q-table saved to {filepath}")

    def load(self, filepath: str):
        """Load the Q-table from a file."""
        if not os.path.exists(filepath):
            print(f"No model found at {filepath}, starting from scratch.")
            return
            
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.epsilon = data.get('epsilon', self.epsilon)
        print(f"Q-table loaded from {filepath}")
