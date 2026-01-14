import sys
import os
import numpy as np
import matplotlib.pyplot as plt

def moving_average(data, window_size=50):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def plot_rewards():
    log_root = os.path.join("outputs", "logs")
    plot_dir = os.path.join("outputs", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    # 1. Q-Learning
    try:
        data = np.load(os.path.join(log_root, "q_learning", "training_data.npz"))
        rewards = data['rewards']
        plt.figure(figsize=(10, 5))
        plt.plot(rewards, alpha=0.3, color='blue', label='Raw Reward')
        plt.plot(moving_average(rewards), color='blue', label='Moving Avg (50)')
        plt.title("Q-Learning Training Rewards (GridWorld)")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plot_dir, "q_learning_rewards.png"))
        plt.close()
        print("Plotted Q-Learning rewards.")
    except FileNotFoundError:
        print("Q-Learning logs not found.")

    # 2. DQN (Latest)
    try:
        dqn_dirs = [d for d in os.listdir(log_root) if d.startswith("dqn_")]
        if dqn_dirs:
            dqn_dir = sorted(dqn_dirs)[-1]
            rewards = np.load(os.path.join(log_root, dqn_dir, "rewards.npy"))
            plt.figure(figsize=(10, 5))
            plt.plot(rewards, alpha=0.3, color='orange', label='Raw Reward')
            plt.plot(moving_average(rewards), color='orange', label='Moving Avg (50)')
            plt.title(f"DQN Training Rewards ({dqn_dir})")
            plt.xlabel("Episode")
            plt.ylabel("Reward")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(plot_dir, "dqn_rewards.png"))
            plt.close()
            print("Plotted DQN rewards.")
    except Exception as e:
        print(f"Error plotting DQN: {e}")

    # 3. PPO (Latest)
    try:
        ppo_dirs = [d for d in os.listdir(log_root) if d.startswith("ppo_")]
        if ppo_dirs:
            ppo_dir = sorted(ppo_dirs)[-1]
            data = np.load(os.path.join(log_root, ppo_dir, "training_data.npz"))
            rewards = data['rewards']
            plt.figure(figsize=(10, 5))
            plt.plot(rewards, alpha=0.3, color='green', label='Raw Reward')
            plt.plot(moving_average(rewards), color='green', label='Moving Avg (50)')
            plt.title(f"PPO Training Rewards ({ppo_dir})")
            plt.xlabel("Episode")
            plt.ylabel("Reward")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(plot_dir, "ppo_robotnav_rewards.png"))
            plt.close()
            print("Plotted PPO rewards.")
    except Exception as e:
        print(f"Error plotting PPO: {e}")

if __name__ == "__main__":
    plot_rewards()
