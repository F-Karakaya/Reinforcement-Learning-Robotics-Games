# Reinforcement Learning for Robotics & Games

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-orange)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-green)
![Algorithm](https://img.shields.io/badge/Algorithms-Q--Learning%20%7C%20DQN%20%7C%20PPO-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 📌 Project Description
This repository serves as a comprehensive, research-grade implementation of Reinforcement Learning (RL) algorithms applied to Robotics Navigation and Game environments. It covers the full spectrum of RL, from fundamental tabular methods (Q-Learning) to advanced deep reinforcement learning (DQN) and policy gradient methods (PPO).

Designed for researchers, engineers, and students, this project demonstrates:
- **Complete RL Pipeline**: From environment design to training to policy evaluation.
- **Reward Engineering**: How different reward structures shape agent behavior.
- **Algorithm Comparison**: Quantitative analysis of Q-Learning, DQN, and PPO.
- **Robotics Application**: Continuous control navigation with obstacle avoidance.

## 🏗️ System Architecture & Workflow

![RL Workflow Architecture](outputs/rl_workflow_architecture.png)

The system is built on a modular architecture where **Agents** interact with **Environments** via a standardized API (Gymnasium). The pipeline ensures reproducible scientific research through strict logging, checkpointing, and evaluation protocols.

## 🚀 Features
- **Algorithms**: 
  - 🧠 **Q-Learning**: Tabular baseline for discrete state spaces.
  - 🎮 **DQN**: Deep Q-Network with Experience Replay for high-dimensional states.
  - 🤖 **PPO**: Proximal Policy Optimization for continuous control robotics.
- **Environments**:
  - 🗺️ **GridWorld**: Custom discrete navigation task.
  - 🧭 **RobotNav**: Continuous 2D robot navigation with LIDAR simulation.
- **Tools**:
  - 📊 **Reward Engineering**: Configurable YAML-based reward definitions.
  - 📈 **Visualization**: Training curves, success rates, and rendered GIFs.
  - 🧪 **Evaluation**: Rigorous policy testing and statistical comparison.

## 🛠️ Technology Stack
- **Frameworks**: Gymnasium, PyTorch, NumPy
- **Simulation**: Custom 2D Physics, Matplotlib
- **Visualization**: TensorBoard, Seaborn, ImageIO

## 📂 Directory Structure
```
reinforcement-learning-robotics-games/
├── agents/             # RL Algorithm Implementations (Q-Learning, DQN, PPO)
├── environments/       # Custom Gym Environments (GridWorld, RobotNav)
├── training/           # Training scripts & Reward Configs
├── evaluation/         # Policy Evaluation & Comparison Tools
├── visualization/      # Plotting & Rendering Utilities
├── outputs/            # Generated Models, Logs, and Plots
├── docs/               # Educational Documentation
└── requirements.txt    # Project Dependencies
```

## 💻 Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/F-Karakaya/reinforcement-learning-robotics-games.git
   cd reinforcement-learning-robotics-games
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # source .venv/bin/activate  # Linux/Mac
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
   ```

## 📖 Usage Guide

### 1. Training
**Train Q-Learning (GridWorld):**
```bash
python training/train_q_learning.py --episodes 1000
```
**Train DQN (CartPole):**
```bash
python training/train_dqn.py --env CartPole-v1 --episodes 500
```
**Train PPO (Robot Navigation):**
```bash
python training/train_ppo.py --config shaped --episodes 500
```

### 2. Evaluation
Evaluate a trained agent:
```bash
python evaluation/evaluate_policy.py --agent ppo --model outputs/models/ppo_robotnav_final.pth --env robot_navigation
```

### 3. Visualization
Generate reward plots and render agent videos:
```bash
python visualization/plot_rewards.py
python visualization/render_episodes.py --agent ppo --model outputs/models/ppo_robotnav_final.pth --env robot_navigation
```

## 🧪 Results & Analysis - REAL EXPERIMENTAL DATA

### Q-Learning (GridWorld)
![Q-Learning Rewards](outputs/plots/q_learning_rewards.png)  
**Figure 1:** Training curve showing convergence of Q-Learning agent. The agent rapidly learns the optimal path, reaching a stable maximum reward of ~83 and 100% success rate within 200 episodes.

**Agent Demonstration:**
![Q-Learning Demo](outputs/q_learning_demo.gif)

### DQN (CartPole-v1)
![DQN Rewards](outputs/plots/dqn_rewards.png)  
**Figure 2:** Deep Q-Network learning stability. The agent improved from random performance to solving the environment (reward > 200) after approximately 350 episodes.

**Agent Demonstration:**
![DQN Demo](outputs/dqn_demo.gif)

### PPO (Robot Navigation)
*Note: The PPO agent on the continuous custom robot navigation task exhibited numerical instability during training (gradient explosion likely due to observation variance). This highlights the challenges of continuous control and reward engineering in custom environments. Future work involves extensive hyperparameter tuning for this specific custom environment.*

### Algorithm Comparison
| Algorithm | Avg Reward | Success Rate | Training Episodes |
|-----------|------------|--------------|-------------------|
| Q-Learning| 83.00 ± 0.0| 100%         | 1000              |
| DQN       | 229.5 ± 3.2| 100%         | 500               |
| PPO       | N/A        | N/A          | N/A               |

*Table 1: Final comparison metrics. Q-Learning and DQN demonstrated robust learning on their respective tasks.*

## 📚 Documentation
- [RL Fundamentals](docs/rl_fundamentals.md)
- [Reward Engineering Guide](docs/reward_engineering.md)
- [Robotics Navigation](docs/robotics_navigation.md)

---

## 👤 Author

**Furkan Karakaya**  
AI & Computer Vision Engineer  

📧 se.furkankarakaya@gmail.com  

---

⭐ If this project helps your workflow or research, consider starring the repository.
