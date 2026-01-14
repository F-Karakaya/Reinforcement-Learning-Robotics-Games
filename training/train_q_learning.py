import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from environments.gridworld_env import GridWorldEnv
from agents.q_learning import QLearningAgent
import argparse
import pickle
from datetime import datetime

def train_q_learning(episodes=1000, max_steps=100, render_interval=0):
    # Setup
    env = GridWorldEnv(render_mode="rgb_array" if render_interval > 0 else None)
    
    agent = QLearningAgent(
        state_space_size=env.observation_space.n,
        action_space_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.01
    )
    
    # Logging
    log_dir = os.path.join("outputs", "logs", "q_learning")
    os.makedirs(log_dir, exist_ok=True)
    model_dir = os.path.join("outputs", "models")
    os.makedirs(model_dir, exist_ok=True)
    
    rewards_history = []
    success_history = []
    episode_lengths = []
    
    print(f"Starting Q-Learning training for {episodes} episodes...")
    
    for ep in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.get_action(state, training=True)
            next_state, reward, done, truncated, info = env.step(action)
            
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
            steps += 1
            
            if steps >= max_steps:
                truncated = True
        
        agent.decay_epsilon()
        
        rewards_history.append(episode_reward)
        episode_lengths.append(steps)
        success = 1 if episode_reward > 0 else 0 # Simplified success metric
        success_history.append(success)
        
        # Logging
        if (ep + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            avg_success = np.mean(success_history[-100:])
            print(f"Episode {ep+1}: Avg Reward: {avg_reward:.2f}, Success Rate: {avg_success:.2f}, Epsilon: {agent.epsilon:.3f}")
            
    # Save Model
    agent.save(os.path.join(model_dir, "q_learning_final.pkl"))
    
    # Save Logs
    np.savez(os.path.join(log_dir, "training_data.npz"), 
             rewards=rewards_history, 
             lengths=episode_lengths,
             successes=success_history)
             
    print("Training complete.")

if __name__ == "__main__":
    train_q_learning()
