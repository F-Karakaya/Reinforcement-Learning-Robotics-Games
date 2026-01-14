import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import gymnasium as gym
import numpy as np
import imageio
import argparse
from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from environments.gridworld_env import GridWorldEnv
from environments.robot_navigation_env import RobotNavEnv

def render_episodes(agent_type, model_path, env_name, episodes=3, output_name="agent_demo"):
    print(f"Rendering {episodes} episodes for {agent_type} on {env_name}...")
    
    # Setup Env with render mode rgb_array
    if env_name == "gridworld":
        env = GridWorldEnv(render_mode="rgb_array")
    elif env_name == "robot_navigation":
        env = RobotNavEnv(render_mode="rgb_array")
    else:
        env = gym.make(env_name, render_mode="rgb_array")
    
    # Load Agent
    if agent_type == "q_learning":
        if env_name == "gridworld":
             agent = QLearningAgent(env.observation_space.n, env.action_space.n, epsilon=0.0) 
        agent.load(model_path)
    elif agent_type == "dqn":
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        agent = DQNAgent(state_dim, action_dim, epsilon=0.05)
        agent.load(model_path)
    elif agent_type == "ppo":
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        agent = PPOAgent(state_dim, action_dim)
        agent.load(model_path)
        
    frames = []
    
    for i in range(episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        
        while not (done or truncated):
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            
            if agent_type == "q_learning":
                action = agent.get_action(state, training=False)
            elif agent_type == "dqn":
                action = agent.get_action(state, training=False)
            elif agent_type == "ppo":
                action, _, _ = agent.get_action(state)
                
            state, reward, done, truncated, _ = env.step(action)
            
    env.close()
    
    # Save GIF
    output_path = os.path.join("outputs", f"{output_name}.gif")
    if frames:
        imageio.mimsave(output_path, frames, fps=30)
        print(f"Saved animation to {output_path}")
    else:
        print("No frames captured.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, required=True, choices=["q_learning", "dqn", "ppo"])
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--env", type=str, required=True)
    parser.add_argument("--output", type=str, default="agent_demo")
    args = parser.parse_args()
    
    render_episodes(args.agent, args.model, args.env, 3, args.output)
