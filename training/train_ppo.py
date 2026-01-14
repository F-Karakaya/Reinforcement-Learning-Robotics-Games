import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import gymnasium as gym
import numpy as np
import torch
from agents.ppo import PPOAgent
from environments.robot_navigation_env import RobotNavEnv
from environments.gym_wrappers import NormalizeObservationWrapper
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import yaml

def train_ppo(episodes=500, max_steps=500, config_name="shaped"):
    # Load reward config
    with open(os.path.join("training", "reward_configs.yaml"), 'r') as f:
        configs = yaml.safe_load(f)
        reward_config = configs.get(config_name, configs["shaped"]) # Default to shaped
        
    env = RobotNavEnv() 
    # Normalize observations for stability
    env = NormalizeObservationWrapper(env, low=-1.0, high=1.0)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    agent = PPOAgent(
        state_dim=state_dim, 
        action_dim=action_dim,
        lr=3e-4,
        batch_size=64,
        n_epochs=10
    )
    
    # Logging
    run_name = f"ppo_robotnav_{config_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir = os.path.join("outputs", "logs", run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    model_dir = os.path.join("outputs", "models")
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"Starting PPO training on RobotNav ({config_name}) for {episodes} episodes...")
    
    rewards_history = []
    success_history = []
    
    for ep in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        done = False
        truncated = False
        
        # Trajectory buffer for PPO update
        states = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []
        
        while not (done or truncated):
            action, log_prob, value = agent.get_action(state)
            
            next_state, reward, done, truncated, info = env.step(action)
            
            # Store transition
            states.append(state)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            dones.append(done)
            values.append(value)
            
            state = next_state
            episode_reward += reward
            steps += 1
            
            if steps >= max_steps:
                truncated = True
        
        # PPO Update at end of episode (Monte Carlo style for simplicity in this demo)
        # Ideally PPO updates on fixed timesteps, but episodic is fine for short episodes
        if len(states) > 0:
            memory = {
                'states': np.array(states),
                'actions': np.array(actions),
                'log_probs': np.array(log_probs),
                'rewards': np.array(rewards),
                'dones': np.array(dones),
                'values': np.array(values)
            }
            agent.update(memory)
        
        rewards_history.append(episode_reward)
        success_history.append(1 if info.get('success', False) else 0)
        
        writer.add_scalar("Reward/episode", episode_reward, ep)
        writer.add_scalar("SuccessRate", np.mean(success_history[-20:]), ep)
        
        if (ep + 1) % 20 == 0:
            avg_rew = np.mean(rewards_history[-20:])
            avg_succ = np.mean(success_history[-20:])
            print(f"Episode {ep+1}: Reward: {avg_rew:.2f}, Success: {avg_succ:.2f}")
            agent.save(os.path.join(model_dir, f"ppo_robotnav_latest.pth"))
            
    # Save final
    agent.save(os.path.join(model_dir, f"ppo_robotnav_final.pth"))
    writer.close()
    
    np.savez(os.path.join(log_dir, "training_data.npz"),
             rewards=rewards_history,
             successes=success_history)
             
    print("PPO Training complete.")

if __name__ == "__main__":
    train_ppo()
