import sys
import os
import numpy as np
import matplotlib.pyplot as plt

def moving_average(data, window_size=50):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def plot_success_rates():
    log_root = os.path.join("outputs", "logs")
    plot_dir = os.path.join("outputs", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # 1. Q-Learning
    try:
        data = np.load(os.path.join(log_root, "q_learning", "training_data.npz"))
        if 'successes' in data:
            successes = data['successes']
            smoothed = moving_average(successes, 50)
            plt.plot(smoothed, label='Q-Learning (GridWorld)', color='blue')
    except:
        pass

    # 2. PPO
    try:
        ppo_dirs = [d for d in os.listdir(log_root) if d.startswith("ppo_")]
        if ppo_dirs:
            ppo_dir = sorted(ppo_dirs)[-1]
            data = np.load(os.path.join(log_root, ppo_dir, "training_data.npz"))
            if 'successes' in data:
                successes = data['successes']
                smoothed = moving_average(successes, 50)
                plt.plot(smoothed, label='PPO (RobotNav)', color='green')
    except:
        pass
        
    plt.title("Goal Success Rate Over Training")
    plt.xlabel("Episode (smoothed)")
    plt.ylabel("Success Rate (0.0 - 1.0)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.1)
    
    plt.savefig(os.path.join(plot_dir, "success_rates.png"))
    plt.close()
    print("Plotted success rates.")

if __name__ == "__main__":
    plot_success_rates()
