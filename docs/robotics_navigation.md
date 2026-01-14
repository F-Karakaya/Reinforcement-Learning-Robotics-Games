# Robotics Navigation with RL

## Problem Formulation
- **State Space**: Robot pose $(x, y, \theta)$, Velocity $(v, \omega)$, LIDAR range readings $d_1 ... d_n$, Goal relative vector.
- **Action Space**: Continuous velocity commands $(v, \omega)$ or discrete movement primitives.

## Challenges
1. **Continuous Control**: Requires algorithms like PPO or SAC; Tabular methods fail due to state explosion.
2. **Safe Exploration**: Random exploration can cause collisions. Simulators are essential.
3. **Sim-to-Real Gap**: Policies trained in simulation may fail in the real world due to sensor noise and physics discrepancies.

## Approaches
- **End-to-End**: Map raw sensors (pixels/lidar) directly to motor torques.
- **Map-Based**: Use SLAM for mapping, RL for local planning/path following.

## Environment Design in this Repo
Our `RobotNavEnv` simulates:
- Unicycle kinematics.
- Ray-cast LIDAR sensors.
- Static obstacles.
- Continuous action space handled by PPO.
