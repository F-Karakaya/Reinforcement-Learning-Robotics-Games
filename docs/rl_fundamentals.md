# Reinforcement Learning Fundamentals

## Markov Decision Processes (MDP)
The mathematical framework for RL is the MDP, defined by the tuple $(S, A, P, R, \gamma)$:
- **S**: State space (all possible states).
- **A**: Action space (all possible actions).
- **P**: Transition probability $P(s'|s,a)$, the probability of moving to state $s'$ from $s$ given action $a$.
- **R**: Reward function $R(s,a,s')$, the scalar feedback signal.
- **$\gamma$**: Discount factor $\in [0, 1]$, determining the importance of future rewards.

## Value Functions
### State-Value Function $V(s)$
The expected return starting from state $s$ and following policy $\pi$:
$$ V_\pi(s) = \mathbb{E}_\pi [ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} | S_t = s ] $$

### Action-Value Function $Q(s, a)$
The expected return starting from state $s$, taking action $a$, and then following policy $\pi$:
$$ Q_\pi(s, a) = \mathbb{E}_\pi [ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} | S_t = s, A_t = a ] $$

## Bellman Equations
Recursive relationships decomposing value into immediate reward and future value:
$$ Q(s, a) = R(s, a) + \gamma \sum_{s'} P(s'|s,a) \max_{a'} Q(s', a') $$

## Algorithms
### Q-Learning (Value-Based)
Updates Q-values based on the Bellman optimality equation:
$$ Q_{new}(s,a) \leftarrow Q(s,a) + \alpha [R + \gamma \max_{a'} Q(s',a') - Q(s,a)] $$

### Deep Q-Network (DQN)
Uses a neural network $Q(s,a; \theta)$ to approximate the Q-table. Key innovations:
1. **Experience Replay**: Breaks temporal correlations in data.
2. **Target Network**: Stabilizes training targets.

### Proximal Policy Optimization (PPO) (Policy-Based)
Optimizes a surrogate objective function while clipping updates to prevent drastic policy changes (trust region):
$$ L^{CLIP}(\theta) = \hat{\mathbb{E}}_t [ \min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t) ] $$
where $r_t(\theta)$ is the probability ratio between new and old policies.
