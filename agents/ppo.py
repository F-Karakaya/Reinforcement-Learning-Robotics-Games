import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List, Dict
import os

class ActorCritic(nn.Module):
    """
    Combined Actor-Critic Network.
    Algorithm: PPO (Proximal Policy Optimization)
    
    Actor: Outputs action distribution parameters (mean for continuous, logits for discrete).
    Critic: Outputs state value estimate V(s).
    """
    def __init__(self, state_dim: int, action_dim: int, continuous: bool = True):
        super(ActorCritic, self).__init__()
        self.continuous = continuous
        
        # Shared feature extractor (optional, usually separate is better for stability but shared is common in benchmarks)
        # Here we separate them for clarity and stability.
        
        # Actor
        self.actor_fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh()
        )
        
        if continuous:
            self.actor_mean = nn.Linear(64, action_dim)
            # self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim) - 0.5) 
            self.fixed_std = 0.5 # Fixed standard deviation
        else:
            self.actor_logits = nn.Linear(64, action_dim)
            
        # Critic
        self.critic_fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Initialize weights
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        self.apply(init_weights)
        
    def forward(self):
        raise NotImplementedError
    
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic_fc(state)
        
    def get_action_and_value(self, state: torch.Tensor, action: torch.Tensor = None):
        """
        Sample action from policy, return action, log_prob, entropy, and value.
        """
        actor_features = self.actor_fc(state)
        value = self.critic_fc(state)
        
        if self.continuous:
            mean = self.actor_mean(actor_features)
            # Fixed std for stability
            std = torch.ones_like(mean) * self.fixed_std
            dist = torch.distributions.Normal(mean, std)
        else:
            # Discrete not implemented here for brevity, assuming continuous for Robot Nav
            raise NotImplementedError("Discrete PPO not fully implemented in this block yet.")
        
        if action is None:
            action = dist.sample()
            
        log_prob = dist.log_prob(action).sum(axis=-1)
        entropy = dist.entropy().sum(axis=-1)
        
        return action, log_prob, entropy, value

class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent.
    
    Policy Gradient method that constrains the policy update to be close to the previous policy (clipping).
    Uses Generalized Advantage Estimation (GAE).
    """
    def __init__(self, 
                 state_dim: int, 
                 action_dim: int, 
                 lr: float = 3e-4, 
                 gamma: float = 0.99, 
                 gae_lambda: float = 0.95, 
                 clip_coef: float = 0.2, 
                 ent_coef: float = 0.0, 
                 vf_coef: float = 0.5, 
                 batch_size: int = 64,
                 n_epochs: int = 10,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.device = torch.device(device)
        
        self.network = ActorCritic(state_dim, action_dim, continuous=True).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        
    def get_action(self, state: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Get action for interaction (inference)."""
        self.network.eval()
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, log_prob, _, value = self.network.get_action_and_value(state_t)
        return action.cpu().numpy()[0], log_prob.cpu().item(), value.cpu().item()

    def update(self, memory):
        """
        Update policy given a batch of experiences (trajectory).
        memory is a dict containing numpy arrays of: 
        states, actions, log_probs, rewards, dones, values
        """
        self.network.train()
        
        # Convert to tensors
        states = torch.FloatTensor(memory['states']).to(self.device)
        actions = torch.FloatTensor(memory['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(memory['log_probs']).to(self.device)
        rewards = torch.FloatTensor(memory['rewards']).to(self.device)
        dones = torch.FloatTensor(memory['dones']).to(self.device)
        # values = torch.FloatTensor(memory['values']).to(self.device)
        
        # Calculate Advantages (GAE)
        with torch.no_grad():
            values = self.network.get_value(states).squeeze(-1)
            # Ensure 1D even if batch size is 1
            if values.ndim == 0:
                values = values.unsqueeze(0)
                
            next_value = 0 # Simplified
            # Note: A proper PPO implementation computes GAE on the fly or receives pre-computed returns.
            # We will perform a simplified Monte-Carlo return or simple GAE loop here.
            
            # GAE Loop
            advantages = torch.zeros_like(rewards).to(self.device)
            lastgaelam = 0
            for t in reversed(range(len(rewards))):
                if t == len(rewards) - 1:
                    nextnonterminal = 1.0 - dones[t]
                    nextvalues = next_value # Placeholder or bootstrapped
                else:
                    nextnonterminal = 1.0 - dones[t]
                    nextvalues = values[t+1]
                
                delta = rewards[t] + self.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam
            
            returns = advantages + values

        # Flatten batch (if we had multiple envs, but here we likely have 1 env per update step or pre-flattened)
        b_inds = np.arange(len(states))
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                mb_inds = b_inds[start:end]
                
                _, newlogprob, entropy, newvalue = self.network.get_action_and_value(states[mb_inds], actions[mb_inds])
                logratio = newlogprob - old_log_probs[mb_inds]
                ratio = logratio.exp()
                
                mb_advantages = advantages[mb_inds]
                # Normalize advantages
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                
                # Policy Loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                # Value Loss
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - returns[mb_inds]) ** 2).mean()
                
                # Entropy Loss
                entropy_loss = entropy.mean()
                
                loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.network.state_dict(), filepath)
        print(f"PPO Agent saved to {filepath}")

    def load(self, filepath: str):
        if os.path.exists(filepath):
            self.network.load_state_dict(torch.load(filepath, map_location=self.device))
            print(f"PPO Agent loaded from {filepath}")
