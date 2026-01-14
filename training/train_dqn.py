import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import gymnasium as gym
import numpy as np
import torch
from agents.dqn import DQNAgent
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

def train_dqn(env_name="CartPole-v1", episodes=500, max_steps=500):
    env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(
        state_dim=state_dim, 
        action_dim=action_dim,
        lr=1e-3,
        epsilon_decay=0.995,
        buffer_size=50000,
        batch_size=64
    )
    
    # Logging
    run_name = f"dqn_{env_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir = os.path.join("outputs", "logs", run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    model_dir = os.path.join("outputs", "models")
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"Starting DQN training on {env_name} for {episodes} episodes...")
    
    best_reward = -float('inf')
    
    rewards_history = []
    
    for ep in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.get_action(state, training=True)
            next_state, reward, done, truncated, _ = env.step(action)
            
            # Custom reward shaping for CartPole to speed up
            # reward = reward if not done else -10.0
            
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.update()
            
            if loss is not None:
                writer.add_scalar("Loss/train", loss, agent.step_count)
            
            state = next_state
            episode_reward += reward
            steps += 1
            
            if steps >= max_steps:
                truncated = True
        
        agent.decay_epsilon()
        rewards_history.append(episode_reward)
        
        # Log metrics
        writer.add_scalar("Reward/episode", episode_reward, ep)
        writer.add_scalar("Epsilon", agent.epsilon, ep)
        
        # Save best model
        avg_reward = np.mean(rewards_history[-20:]) if len(rewards_history) >= 20 else episode_reward
        if avg_reward > best_reward:
            best_reward = avg_reward
            agent.save(os.path.join(model_dir, f"dqn_{env_name}_best.pth"))
        
        if (ep + 1) % 20 == 0:
            print(f"Episode {ep+1}: Reward: {episode_reward:.2f}, Avg (last 20): {avg_reward:.2f}, Epsilon: {agent.epsilon:.3f}")
            
    # Save final model
    agent.save(os.path.join(model_dir, f"dqn_{env_name}_final.pth"))
    writer.close()
    
    # Save raw logs for plotting
    np.save(os.path.join(log_dir, "rewards.npy"), np.array(rewards_history))
    print("DQN Training complete.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()
    
    train_dqn(env_name=args.env, episodes=args.episodes)
