import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import gymnasium as gym
import argparse
from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from environments.gridworld_env import GridWorldEnv
from environments.robot_navigation_env import RobotNavEnv

def evaluate_policy(agent_type, model_path, env_name, episodes=100):
    print(f"Evaluating {agent_type} agent on {env_name} for {episodes} episodes...")
    
    # Setup Env
    if env_name == "gridworld":
        env = GridWorldEnv()
    elif env_name == "robot_navigation":
        env = RobotNavEnv()
    else:
        env = gym.make(env_name)
    
    # Load Agent
    if agent_type == "q_learning":
        # We need to know state/action space size to init, then load
        # For evaluation, we ideally load these sizes or assume standard for specific env
        if env_name == "gridworld":
             agent = QLearningAgent(env.observation_space.n, env.action_space.n, epsilon=0.0) # No exploration
        else:
             raise ValueError("Q-Learning only setup for GridWorld in this helper.")
        agent.load(model_path)
        
    elif agent_type == "dqn":
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        agent = DQNAgent(state_dim, action_dim, epsilon=0.05) # Small epsilon for eval robustness? Or 0.
        agent.load(model_path)
        
    elif agent_type == "ppo":
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        agent = PPOAgent(state_dim, action_dim)
        agent.load(model_path)
        
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
        
    # Evaluation Loop
    rewards = []
    lengths = []
    successes = []
    
    for i in range(episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        steps = 0
        
        while not (done or truncated):
            if agent_type == "q_learning":
                action = agent.get_action(state, training=False)
            elif agent_type == "dqn":
                action = agent.get_action(state, training=False)
            elif agent_type == "ppo":
                action, _, _ = agent.get_action(state)
                
            state, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            steps += 1
            
        rewards.append(ep_reward)
        lengths.append(steps)
        if agent_type == "ppo":
             successes.append(1 if info.get('success') else 0)
        elif agent_type == "q_learning":
             successes.append(1 if ep_reward > 0 else 0)
        else:
             # Basic success check for standard envs (e.g. LunarLander > 200, CartPole > 475)
             successes.append(1 if ep_reward > 100 else 0) # Placeholder threshold
             
    # Report
    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    avg_len = np.mean(lengths)
    success_rate = np.mean(successes)
    
    print("\nEvaluation Results:")
    print(f"Average Reward: {avg_reward:.2f} +/- {std_reward:.2f}")
    print(f"Average Length: {avg_len:.2f}")
    print(f"Success Rate: {success_rate * 100:.1f}%")
    
    # Save results
    os.makedirs(os.path.join("outputs"), exist_ok=True)
    with open(os.path.join("outputs", f"eval_{agent_type}_{env_name}.txt"), "w") as f:
        f.write(f"Agent: {agent_type}\n")
        f.write(f"Env: {env_name}\n")
        f.write(f"Episodes: {episodes}\n")
        f.write(f"Average Reward: {avg_reward:.2f} +/- {std_reward:.2f}\n")
        f.write(f"Average Length: {avg_len:.2f}\n")
        f.write(f"Success Rate: {success_rate:.4f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, required=True, choices=["q_learning", "dqn", "ppo"])
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--env", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    
    evaluate_policy(args.agent, args.model, args.env, args.episodes)
