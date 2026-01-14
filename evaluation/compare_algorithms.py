import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def compare_algorithms():
    print("Generating Algorithm Comparison...")
    
    # Load evaluation results or training logs
    # For a fair comparison, we'd normally want to compare on the SAME environment.
    # But here we have different algos for different envs (Q-Learning->Grid, DQN->Gym, PPO->Nav).
    # So we will create a summary table of their respective performances.
    
    results = []
    
    # 1. Q-Learning (GridWorld)
    try:
        data = np.load(os.path.join("outputs", "logs", "q_learning", "training_data.npz"))
        final_avg_reward = np.mean(data['rewards'][-100:])
        success_rate = np.mean(data['successes'][-100:])
        results.append({
            "Algorithm": "Q-Learning",
            "Environment": "GridWorld",
            "Avg Reward": final_avg_reward,
            "Success Rate": success_rate,
            "Training Episodes": len(data['rewards'])
        })
    except Exception as e:
        print(f"Could not load Q-Learning data: {e}")

    # 2. DQN (Gym)
    # We look for the latest log folder
    try:
        log_root = os.path.join("outputs", "logs")
        dqn_dirs = [d for d in os.listdir(log_root) if d.startswith("dqn_")]
        if dqn_dirs:
            dqn_dir = sorted(dqn_dirs)[-1]
            rewards = np.load(os.path.join(log_root, dqn_dir, "rewards.npy"))
            final_avg_reward = np.mean(rewards[-50:])
            # Success rate is harder to define generically without knowing env threshold, assume implicit in reward
            # For CartPole, reward=steps, max 500.
            results.append({
                "Algorithm": "DQN",
                "Environment": dqn_dir.split('_')[1], # Extract env name
                "Avg Reward": final_avg_reward,
                "Success Rate": "N/A", # Context dependent
                "Training Episodes": len(rewards)
            })
    except Exception as e:
        print(f"Could not load DQN data: {e}")
        
    # 3. PPO (RobotNav)
    try:
        ppo_dirs = [d for d in os.listdir(log_root) if d.startswith("ppo_robotnav")]
        if ppo_dirs:
            ppo_dir = sorted(ppo_dirs)[-1]
            data = np.load(os.path.join(log_root, ppo_dir, "training_data.npz"))
            final_avg_reward = np.mean(data['rewards'][-50:])
            success_rate = np.mean(data['successes'][-50:])
            results.append({
                "Algorithm": "PPO",
                "Environment": "Robot Navigation",
                "Avg Reward": final_avg_reward,
                "Success Rate": success_rate,
                "Training Episodes": len(data['rewards'])
            })
    except Exception as e:
        print(f"Could not load PPO data: {e}")
        
    # Create DataFrame
    df = pd.DataFrame(results)
    
    if df.empty:
        print("No results found to compare. Run training first.")
        return
        
    print("\nAlgorithm Comparison Table:")
    print(df.to_string(index=False))
    
    # Save to CSV
    df.to_csv(os.path.join("outputs", "algorithm_comparison.csv"), index=False)
    
    # Generate Comparison Plot (Normalized Performance)
    # Since rewards are on different scales, we can just plot them side-by-side as a bar chart
    plt.figure(figsize=(10, 6))
    
    # Bar chart of normalized score (0-100% relative to "solved") could be better, 
    # but raw reward is okay due to clearer labels.
    
    bars = plt.bar(df['Algorithm'], df['Avg Reward'], color=['blue', 'orange', 'green'])
    plt.title("Final Average Reward by Algorithm")
    plt.ylabel("Average Reward")
    plt.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.1f}',
                 ha='center', va='bottom')
                 
    plt.savefig(os.path.join("outputs", "plots", "algorithm_comparison.png"))
    plt.close()
    print("Comparison plot saved.")

if __name__ == "__main__":
    compare_algorithms()
