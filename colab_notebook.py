"""
Active Inference vs PPO on CartPole-v1
Google Colab Ready Code Blocks

This notebook compares Active Inference (based on the Free Energy Principle)
with standard RL (PPO) on the CartPole-v1 environment.

Copy each section into a separate Colab cell in order.
"""

# =============================================================================
# CELL 1: Installation
# =============================================================================
# Run this first to install dependencies

"""
!pip install -q gymnasium
!pip install -q torch
!pip install -q matplotlib
!pip install -q tqdm
!pip install -q stable-baselines3[extra]
"""

# =============================================================================
# CELL 2: Imports
# =============================================================================

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

# For PPO comparison
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback

print("✓ All imports successful!")
print(f"PyTorch version: {torch.__version__}")
print(f"Gymnasium version: {gym.__version__}")

# =============================================================================
# CELL 3: Active Inference Agent Implementation
# =============================================================================

class GenerativeModel(nn.Module):
    """
    Neural network-based generative model that predicts next observations.
    This model learns P(o_t+1 | s_t, a_t) - the transition dynamics.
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
        """Predict next state given current state and action."""
        x = torch.cat([state, action], dim=-1)
        mean = self.transition(x)
        log_variance = self.log_var(x)
        return mean, log_variance


class PreferenceModel(nn.Module):
    """
    Preference model that encodes desired/preferred observations.
    In active inference, this represents prior preferences over observations.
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
        """Compute preference/value for a given state."""
        return self.network(state)


class ActiveInferenceAgent:
    """
    Active Inference Agent using the Free Energy Principle.

    Minimizes expected free energy which consists of:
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
        tau=0.5,
        buffer_size=10000
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau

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

        EFE = E[Risk] - E[Ambiguity] - E[Novelty]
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

                # Expected free energy
                efe = -pragmatic_value.squeeze() + 0.1 * epistemic_value
                expected_free_energies.append(efe.item())

            # Convert to numpy
            efe_array = np.array(expected_free_energies)

            if explore:
                # Softmax action selection
                logits = -efe_array / self.tau
                logits = logits - np.max(logits)
                probs = np.exp(logits) / np.sum(np.exp(logits))
                action = np.random.choice(self.action_dim, p=probs)
            else:
                action = np.argmin(efe_array)

        return action

    def store_transition(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self):
        """Train the generative model and preference model."""
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # Sample batch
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

        # Train Generative Model
        self.generative_model.train()
        pred_next_state, log_var = self.generative_model(states, actions_one_hot)

        reconstruction_loss = F.mse_loss(pred_next_state, next_states)
        kl_loss = -0.5 * torch.mean(1 + log_var - log_var.exp())
        gen_loss = reconstruction_loss + 0.01 * kl_loss

        self.gen_optimizer.zero_grad()
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.generative_model.parameters(), 1.0)
        self.gen_optimizer.step()

        # Train Preference Model
        self.preference_model.train()
        current_pref = self.preference_model(states).squeeze()
        next_pref = self.preference_model(next_states).squeeze()
        target_pref = rewards + self.gamma * next_pref * (1 - dones)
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

print("✓ Active Inference Agent implemented!")

# =============================================================================
# CELL 4: Training Function for Active Inference
# =============================================================================

def train_active_inference(
    env_name='CartPole-v1',
    num_episodes=500,
    max_steps=500,
    verbose=True
):
    """Train Active Inference agent."""

    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = ActiveInferenceAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128,
        learning_rate=3e-4,
        gamma=0.99,
        tau=0.5,
        buffer_size=10000
    )

    episode_rewards = []
    episode_lengths = []
    losses = {'gen_loss': [], 'pref_loss': [], 'reconstruction_loss': []}

    if verbose:
        iterator = tqdm(range(num_episodes), desc="Training Active Inference")
    else:
        iterator = range(num_episodes)

    for episode in iterator:
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0

        for step in range(max_steps):
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)

            if len(agent.replay_buffer) >= agent.batch_size:
                loss_dict = agent.train()
                if loss_dict:
                    for key, value in loss_dict.items():
                        losses[key].append(value)

            episode_reward += reward
            episode_length += 1
            state = next_state

            if done:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        if verbose and (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode + 1}: Avg Reward (100 ep) = {avg_reward:.2f}")

    env.close()

    return agent, episode_rewards, episode_lengths, losses

print("✓ Active Inference training function ready!")

# =============================================================================
# CELL 5: PPO Training Function
# =============================================================================

class TrainingCallback(BaseCallback):
    """Callback to track PPO training progress."""

    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_reward = 0
        self.current_length = 0

    def _on_step(self):
        self.current_reward += self.locals['rewards'][0]
        self.current_length += 1

        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_reward)
            self.episode_lengths.append(self.current_length)
            self.current_reward = 0
            self.current_length = 0

        return True


def train_ppo(
    env_name='CartPole-v1',
    total_timesteps=250000,  # Approximately 500 episodes
    verbose=True
):
    """Train PPO agent."""

    env = gym.make(env_name)

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=0
    )

    # Train with callback
    callback = TrainingCallback()

    if verbose:
        print("Training PPO...")

    start_time = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=verbose)
    train_time = time.time() - start_time

    if verbose:
        print(f"PPO training completed in {train_time:.2f} seconds")

    env.close()

    return model, callback.episode_rewards, callback.episode_lengths

print("✓ PPO training function ready!")

# =============================================================================
# CELL 6: Run Both Training Sessions
# =============================================================================

print("=" * 70)
print("TRAINING COMPARISON: Active Inference vs PPO")
print("=" * 70)
print()

# Train Active Inference Agent
print("1️⃣  Training Active Inference Agent...")
print("-" * 70)
ai_agent, ai_rewards, ai_lengths, ai_losses = train_active_inference(
    num_episodes=500,
    verbose=True
)
print()

# Train PPO Agent
print("2️⃣  Training PPO Agent...")
print("-" * 70)
ppo_model, ppo_rewards, ppo_lengths = train_ppo(
    total_timesteps=250000,  # Roughly equivalent to 500 episodes
    verbose=True
)
print()

print("✓ Both agents trained successfully!")

# =============================================================================
# CELL 7: Evaluation and Comparison
# =============================================================================

def evaluate_agent(agent, env_name='CartPole-v1', num_episodes=10, agent_type='ai'):
    """Evaluate trained agent."""
    env = gym.make(env_name)
    eval_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        step = 0

        while not done and step < 500:
            if agent_type == 'ai':
                action = agent.select_action(state, explore=False)
            else:  # ppo
                action, _ = agent.predict(state, deterministic=True)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            state = next_state
            step += 1

        eval_rewards.append(episode_reward)

    env.close()
    return eval_rewards


print("=" * 70)
print("EVALUATION RESULTS")
print("=" * 70)
print()

# Evaluate Active Inference
print("🧠 Active Inference Agent:")
ai_eval = evaluate_agent(ai_agent, agent_type='ai', num_episodes=10)
print(f"  Mean Reward: {np.mean(ai_eval):.2f} ± {np.std(ai_eval):.2f}")
print(f"  Min/Max: {np.min(ai_eval):.0f} / {np.max(ai_eval):.0f}")
print()

# Evaluate PPO
print("🤖 PPO Agent:")
ppo_eval = evaluate_agent(ppo_model, agent_type='ppo', num_episodes=10)
print(f"  Mean Reward: {np.mean(ppo_eval):.2f} ± {np.std(ppo_eval):.2f}")
print(f"  Min/Max: {np.min(ppo_eval):.0f} / {np.max(ppo_eval):.0f}")
print()

# =============================================================================
# CELL 8: Visualization and Comparison Plots
# =============================================================================

def smooth_curve(values, window=50):
    """Smooth curve using moving average."""
    if len(values) < window:
        return values
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window // 2)
        end = min(len(values), i + window // 2)
        smoothed.append(np.mean(values[start:end]))
    return smoothed


# Create comprehensive comparison plot
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Plot 1: Reward Comparison
ax = axes[0, 0]
ai_smooth = smooth_curve(ai_rewards, window=50)
ax.plot(ai_rewards, alpha=0.3, color='blue', linewidth=0.5)
ax.plot(ai_smooth, color='blue', linewidth=2, label='Active Inference')

# For PPO, we need to align episodes
ppo_smooth = smooth_curve(ppo_rewards, window=50)
ax.plot(ppo_rewards, alpha=0.3, color='red', linewidth=0.5)
ax.plot(ppo_smooth, color='red', linewidth=2, label='PPO')

ax.set_xlabel('Episode')
ax.set_ylabel('Reward')
ax.set_title('Training Rewards Comparison')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Episode Length Comparison
ax = axes[0, 1]
ai_len_smooth = smooth_curve(ai_lengths, window=50)
ax.plot(ai_lengths, alpha=0.3, color='blue', linewidth=0.5)
ax.plot(ai_len_smooth, color='blue', linewidth=2, label='Active Inference')

ppo_len_smooth = smooth_curve(ppo_lengths, window=50)
ax.plot(ppo_lengths, alpha=0.3, color='red', linewidth=0.5)
ax.plot(ppo_len_smooth, color='red', linewidth=2, label='PPO')

ax.set_xlabel('Episode')
ax.set_ylabel('Episode Length')
ax.set_title('Episode Length Comparison')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Final Evaluation Comparison
ax = axes[0, 2]
x_pos = [1, 2]
means = [np.mean(ai_eval), np.mean(ppo_eval)]
stds = [np.std(ai_eval), np.std(ppo_eval)]
colors = ['blue', 'red']
labels = ['Active\nInference', 'PPO']

bars = ax.bar(x_pos, means, yerr=stds, capsize=10, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('Average Reward')
ax.set_title('Evaluation Performance')
ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{mean:.1f}±{std:.1f}',
            ha='center', va='bottom', fontweight='bold')

# Plot 4: Active Inference Losses
ax = axes[1, 0]
if ai_losses['gen_loss']:
    gen_smooth = smooth_curve(ai_losses['gen_loss'], window=100)
    ax.plot(gen_smooth, color='purple', linewidth=2, label='Generative Loss')

    pref_smooth = smooth_curve(ai_losses['pref_loss'], window=100)
    ax.plot(pref_smooth, color='orange', linewidth=2, label='Preference Loss')

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Active Inference Training Losses')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 5: Learning Curves (Cumulative Average)
ax = axes[1, 1]
ai_cumavg = np.cumsum(ai_rewards) / (np.arange(len(ai_rewards)) + 1)
ppo_cumavg = np.cumsum(ppo_rewards) / (np.arange(len(ppo_rewards)) + 1)

ax.plot(ai_cumavg, color='blue', linewidth=2, label='Active Inference')
ax.plot(ppo_cumavg, color='red', linewidth=2, label='PPO')
ax.set_xlabel('Episode')
ax.set_ylabel('Cumulative Average Reward')
ax.set_title('Learning Efficiency')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 6: Success Rate (episodes >= 400 reward)
ax = axes[1, 2]
window_size = 50

def success_rate(rewards, threshold=400, window=50):
    rates = []
    for i in range(len(rewards)):
        start = max(0, i - window)
        window_rewards = rewards[start:i+1]
        rate = sum(r >= threshold for r in window_rewards) / len(window_rewards) * 100
        rates.append(rate)
    return rates

ai_success = success_rate(ai_rewards, window=window_size)
ppo_success = success_rate(ppo_rewards, window=window_size)

ax.plot(ai_success, color='blue', linewidth=2, label='Active Inference')
ax.plot(ppo_success, color='red', linewidth=2, label='PPO')
ax.set_xlabel('Episode')
ax.set_ylabel('Success Rate (%)')
ax.set_title(f'Success Rate (Reward ≥ 400, {window_size}-ep window)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 105])

plt.suptitle('Active Inference vs PPO on CartPole-v1', fontsize=16, y=0.998)
plt.tight_layout()
plt.show()

print("✓ Visualization complete!")

# =============================================================================
# CELL 9: Summary Statistics
# =============================================================================

print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)
print()

print("📊 Training Performance:")
print("-" * 70)
print(f"{'Metric':<30} {'Active Inference':>18} {'PPO':>18}")
print("-" * 70)

# Final average (last 100 episodes)
ai_final_avg = np.mean(ai_rewards[-100:])
ppo_final_avg = np.mean(ppo_rewards[-100:])
print(f"{'Final Avg (100 ep)':<30} {ai_final_avg:>18.2f} {ppo_final_avg:>18.2f}")

# Best episode
ai_best = np.max(ai_rewards)
ppo_best = np.max(ppo_rewards)
print(f"{'Best Episode':<30} {ai_best:>18.0f} {ppo_best:>18.0f}")

# Episodes to reach 400 (considered "solved")
ai_to_400 = next((i for i, r in enumerate(ai_rewards) if r >= 400), len(ai_rewards))
ppo_to_400 = next((i for i, r in enumerate(ppo_rewards) if r >= 400), len(ppo_rewards))
print(f"{'Episodes to Reach 400':<30} {ai_to_400:>18} {ppo_to_400:>18}")

# Success rate (last 100 episodes)
ai_success_final = sum(r >= 400 for r in ai_rewards[-100:]) / min(100, len(ai_rewards)) * 100
ppo_success_final = sum(r >= 400 for r in ppo_rewards[-100:]) / min(100, len(ppo_rewards)) * 100
print(f"{'Success Rate (last 100 ep)':<30} {ai_success_final:>17.1f}% {ppo_success_final:>17.1f}%")

print()
print("🎯 Evaluation Performance (10 episodes):")
print("-" * 70)
print(f"{'Mean Reward':<30} {np.mean(ai_eval):>18.2f} {np.mean(ppo_eval):>18.2f}")
print(f"{'Std Deviation':<30} {np.std(ai_eval):>18.2f} {np.std(ppo_eval):>18.2f}")
print(f"{'Max Reward':<30} {np.max(ai_eval):>18.0f} {np.max(ppo_eval):>18.0f}")
print(f"{'Min Reward':<30} {np.min(ai_eval):>18.0f} {np.min(ppo_eval):>18.0f}")

print()
print("=" * 70)
print("🏆 WINNER:", end=" ")
if np.mean(ai_eval) > np.mean(ppo_eval):
    print("Active Inference! 🧠")
elif np.mean(ppo_eval) > np.mean(ai_eval):
    print("PPO! 🤖")
else:
    print("It's a tie! 🤝")
print("=" * 70)

# =============================================================================
# CELL 10 (Optional): Visualize Agent Behavior
# =============================================================================

def visualize_agent(agent, agent_type='ai', env_name='CartPole-v1', num_episodes=3):
    """
    Visualize agent behavior in the environment.
    Note: This works in Colab with gym's render modes.
    """
    from IPython import display
    import matplotlib.pyplot as plt

    env = gym.make(env_name, render_mode='rgb_array')

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        step = 0

        print(f"\nEpisode {episode + 1}:")

        while not done and step < 500:
            # Render
            if step % 10 == 0:  # Render every 10 steps to avoid clutter
                img = env.render()
                plt.figure(figsize=(6, 4))
                plt.imshow(img)
                plt.axis('off')
                plt.title(f'Episode {episode+1}, Step {step}, Reward: {total_reward:.0f}')
                display.display(plt.gcf())
                display.clear_output(wait=True)
                plt.close()

            # Select action
            if agent_type == 'ai':
                action = agent.select_action(state, explore=False)
            else:
                action, _ = agent.predict(state, deterministic=True)

            # Step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state
            step += 1

        print(f"  Final reward: {total_reward:.0f}, Steps: {step}")

    env.close()

print("\n💡 To visualize agents, run:")
print("   visualize_agent(ai_agent, agent_type='ai', num_episodes=3)")
print("   visualize_agent(ppo_model, agent_type='ppo', num_episodes=3)")
