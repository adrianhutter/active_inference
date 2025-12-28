"""
Active Inference Agent for OpenAI Gym Environments

This implementation is based on the Free Energy Principle and Active Inference framework.
The agent maintains a generative model of the environment and selects actions to minimize
expected free energy, balancing exploration (epistemic value) and exploitation (pragmatic value).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random


class GenerativeModel(nn.Module):
    """
    Neural network-based generative model that predicts next observations.

    This model learns P(o_t+1 | s_t, a_t) - the transition dynamics of the environment.
    """

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(GenerativeModel, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # Transition model: predicts next state
        self.transition = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

        # Uncertainty estimation
        self.log_var = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

    def forward(self, state, action):
        """
        Predict next state given current state and action.

        Args:
            state: Current state observation
            action: Action to take (one-hot encoded)

        Returns:
            mean: Predicted next state mean
            log_var: Log variance (uncertainty)
        """
        x = torch.cat([state, action], dim=-1)
        mean = self.transition(x)
        log_variance = self.log_var(x)
        return mean, log_variance

    def sample(self, state, action):
        """Sample next state from the generative model."""
        mean, log_var = self.forward(state, action)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std, mean, log_var


class PreferenceModel(nn.Module):
    """
    Preference model that encodes desired/preferred observations.

    In active inference, this represents the agent's prior preferences over observations.
    For CartPole, we prefer states where the pole is upright and centered.
    """

    def __init__(self, state_dim, hidden_dim=64):
        super(PreferenceModel, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        """
        Compute preference/value for a given state.
        Higher values indicate more preferred states.
        """
        return self.network(state)


class ActiveInferenceAgent:
    """
    Active Inference Agent that uses the Free Energy Principle for decision making.

    The agent minimizes expected free energy, which consists of:
    1. Epistemic value: Information gain (exploration)
    2. Pragmatic value: Expected reward (exploitation)
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        learning_rate=3e-4,
        gamma=0.99,
        tau=0.1,  # Temperature for action selection
        planning_horizon=5,
        buffer_size=10000
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.planning_horizon = planning_horizon

        # Initialize models
        self.generative_model = GenerativeModel(state_dim, action_dim, hidden_dim)
        self.preference_model = PreferenceModel(state_dim, hidden_dim // 2)

        # Optimizers
        self.gen_optimizer = optim.Adam(self.generative_model.parameters(), lr=learning_rate)
        self.pref_optimizer = optim.Adam(self.preference_model.parameters(), lr=learning_rate)

        # Experience replay buffer
        self.replay_buffer = deque(maxlen=buffer_size)
        self.batch_size = 64

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generative_model.to(self.device)
        self.preference_model.to(self.device)

    def select_action(self, state, explore=True):
        """
        Select action by minimizing expected free energy.

        Expected free energy G = E[Risk] - E[Ambiguity] - E[Novelty]
        Where:
        - Risk: Distance from preferred states (pragmatic value)
        - Ambiguity: Uncertainty about outcomes (epistemic value)
        - Novelty: Information gain

        Args:
            state: Current observation
            explore: Whether to add exploration noise

        Returns:
            Selected action (integer)
        """
        self.generative_model.eval()
        self.preference_model.eval()

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            # Compute expected free energy for each action
            expected_free_energies = []

            for action_idx in range(self.action_dim):
                # One-hot encode action
                action = torch.zeros(1, self.action_dim).to(self.device)
                action[0, action_idx] = 1.0

                # Predict next state
                next_state_mean, log_var = self.generative_model(state_tensor, action)
                uncertainty = torch.exp(log_var)

                # Pragmatic value: preference for predicted state
                pragmatic_value = self.preference_model(next_state_mean)

                # Epistemic value: information gain (uncertainty bonus)
                epistemic_value = uncertainty.mean()

                # Expected free energy (negative because we minimize)
                # Lower is better: prefer high value states with appropriate uncertainty
                efe = -pragmatic_value.squeeze() + 0.1 * epistemic_value

                expected_free_energies.append(efe.item())

            # Convert to numpy for action selection
            efe_array = np.array(expected_free_energies)

            if explore:
                # Softmax action selection with temperature
                # Lower EFE = higher probability
                logits = -efe_array / self.tau
                logits = logits - np.max(logits)  # Numerical stability
                probs = np.exp(logits) / np.sum(np.exp(logits))
                action = np.random.choice(self.action_dim, p=probs)
            else:
                # Greedy action selection
                action = np.argmin(efe_array)

        return action

    def store_transition(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self):
        """
        Train the generative model and preference model using experience replay.
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # Sample batch from replay buffer
        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions_idx = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # One-hot encode actions
        actions_one_hot = torch.zeros(self.batch_size, self.action_dim).to(self.device)
        actions_one_hot.scatter_(1, actions_idx.unsqueeze(1), 1.0)

        # --- Train Generative Model (World Model) ---
        self.generative_model.train()

        # Predict next state
        pred_next_state, log_var = self.generative_model(states, actions_one_hot)

        # Reconstruction loss (prediction error)
        reconstruction_loss = F.mse_loss(pred_next_state, next_states)

        # KL divergence term (regularization on uncertainty)
        kl_loss = -0.5 * torch.mean(1 + log_var - log_var.exp())

        # Total generative model loss
        gen_loss = reconstruction_loss + 0.01 * kl_loss

        self.gen_optimizer.zero_grad()
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.generative_model.parameters(), 1.0)
        self.gen_optimizer.step()

        # --- Train Preference Model ---
        self.preference_model.train()

        # Preference should match rewards (and predict future value)
        current_pref = self.preference_model(states).squeeze()
        next_pref = self.preference_model(next_states).squeeze()

        # TD-style target: r + gamma * V(s')
        target_pref = rewards + self.gamma * next_pref * (1 - dones)

        # Preference loss
        pref_loss = F.mse_loss(current_pref, target_pref.detach())

        self.pref_optimizer.zero_grad()
        pref_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.preference_model.parameters(), 1.0)
        self.pref_optimizer.step()

        return {
            'gen_loss': gen_loss.item(),
            'pref_loss': pref_loss.item(),
            'reconstruction_loss': reconstruction_loss.item(),
        }

    def save(self, filepath):
        """Save agent models."""
        torch.save({
            'generative_model': self.generative_model.state_dict(),
            'preference_model': self.preference_model.state_dict(),
            'gen_optimizer': self.gen_optimizer.state_dict(),
            'pref_optimizer': self.pref_optimizer.state_dict(),
        }, filepath)
        print(f"Agent saved to {filepath}")

    def load(self, filepath):
        """Load agent models."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.generative_model.load_state_dict(checkpoint['generative_model'])
        self.preference_model.load_state_dict(checkpoint['preference_model'])
        self.gen_optimizer.load_state_dict(checkpoint['gen_optimizer'])
        self.pref_optimizer.load_state_dict(checkpoint['pref_optimizer'])
        print(f"Agent loaded from {filepath}")
