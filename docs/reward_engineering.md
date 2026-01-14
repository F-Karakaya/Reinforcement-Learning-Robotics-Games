# Reward Engineering Guide

Reward engineering is the art and science of designing reward functions to elicit desired behaviors from RL agents.

## Key Principles
1. **Alignment**: The reward must maximize the true objective.
2. **Density**: Sparse rewards (e.g., only at the goal) are hard to learn. Dense rewards accelerate learning but bias behavior.
3. **Shaping**: Adding additional reward terms to guide the agent.

## Common Pitfalls
- **Reward Hacking**: The agent finds an easier way to maximize reward without solving the task (e.g., moving in circles to collect "movement" rewards).
- **Positive Feedback Loops**: Unbounded positive rewards can lead to instability.

## Examples

### Navigation Task
**Bad Reward:**
- `+1` for every step (Agent will avoid the goal to keep getting points).
- `0` everywhere, `+10` at goal (Too sparse, agent wanders randomly forever).

**Good Reward (Shaped):**
- `+100` for reaching Goal.
- `-10` for Collision.
- `-0.1` per step (encourages speed).
- `+ (old_dist - new_dist)` (Distance-based potential shaping).

## Configuration Strategies
See `training/reward_configs.yaml` for implementation examples:
- **Sparse**: Pure outcome-based.
- **Dense**: Continuous feedback.
- **Efficiency**: Heavy penalties for time/energy.
