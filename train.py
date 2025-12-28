"""
Training script for Active Inference Agent on CartPole-v1

This script trains an active inference agent to balance a pole on a cart.
The agent learns a generative model of the environment and uses expected
free energy minimization to select actions.
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from active_inference_agent import ActiveInferenceAgent


def train_agent(
    env_name='CartPole-v1',
    num_episodes=500,
    max_steps=500,
    save_dir='./models',
    plot_results=True
):
    """
    Train an active inference agent on a Gym environment.

    Args:
        env_name: Name of the Gym environment
        num_episodes: Number of training episodes
        max_steps: Maximum steps per episode
        save_dir: Directory to save models
        plot_results: Whether to plot training results
    """
    # Create environment
    env = gym.make(env_name)

    # Get state and action dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    print(f"Environment: {env_name}")
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Training for {num_episodes} episodes...")
    print("-" * 50)

    # Create agent
    agent = ActiveInferenceAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128,
        learning_rate=3e-4,
        gamma=0.99,
        tau=0.5,  # Exploration temperature
        planning_horizon=5,
        buffer_size=10000
    )

    # Tracking metrics
    episode_rewards = []
    episode_lengths = []
    moving_avg_rewards = []
    losses = {'gen_loss': [], 'pref_loss': [], 'reconstruction_loss': []}

    # Training loop
    for episode in tqdm(range(num_episodes), desc="Training"):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0

        for step in range(max_steps):
            # Select action using active inference
            action = agent.select_action(state, explore=True)

            # Take action in environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.store_transition(state, action, reward, next_state, done)

            # Train agent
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

        # Record episode metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Calculate moving average
        window = min(50, len(episode_rewards))
        moving_avg = np.mean(episode_rewards[-window:])
        moving_avg_rewards.append(moving_avg)

        # Print progress
        if (episode + 1) % 50 == 0:
            print(f"\nEpisode {episode + 1}/{num_episodes}")
            print(f"  Reward: {episode_reward:.2f}")
            print(f"  Length: {episode_length}")
            print(f"  Moving Avg (50 ep): {moving_avg:.2f}")
            if losses['gen_loss']:
                print(f"  Gen Loss: {np.mean(losses['gen_loss'][-100:]):.4f}")
                print(f"  Pref Loss: {np.mean(losses['pref_loss'][-100:]):.4f}")

    env.close()

    # Save trained agent
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f'{env_name}_agent.pt')
    agent.save(model_path)

    # Plot results
    if plot_results:
        plot_training_results(
            episode_rewards,
            moving_avg_rewards,
            episode_lengths,
            losses,
            env_name,
            save_dir
        )

    return agent, episode_rewards, moving_avg_rewards


def plot_training_results(
    episode_rewards,
    moving_avg_rewards,
    episode_lengths,
    losses,
    env_name,
    save_dir
):
    """Plot and save training results."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: Episode Rewards
    axes[0, 0].plot(episode_rewards, alpha=0.6, label='Episode Reward')
    axes[0, 0].plot(moving_avg_rewards, linewidth=2, label='Moving Average (50 ep)')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Training Rewards Over Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Episode Lengths
    axes[0, 1].plot(episode_lengths, alpha=0.6, color='green')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Episode Length')
    axes[0, 1].set_title('Episode Length Over Time')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Generative Model Loss
    if losses['gen_loss']:
        axes[1, 0].plot(losses['gen_loss'], alpha=0.6, color='red')
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('Generative Model Loss (Prediction Error)')
        axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Preference Model Loss
    if losses['pref_loss']:
        axes[1, 1].plot(losses['pref_loss'], alpha=0.6, color='purple')
        axes[1, 1].set_xlabel('Training Step')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('Preference Model Loss (Value Prediction)')
        axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f'Active Inference Training Results: {env_name}', fontsize=16, y=1.00)
    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(save_dir, f'{env_name}_training_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\nTraining plots saved to {plot_path}")
    plt.close()


def evaluate_agent(agent, env_name='CartPole-v1', num_episodes=10, render=False):
    """
    Evaluate trained agent.

    Args:
        agent: Trained ActiveInferenceAgent
        env_name: Name of the Gym environment
        num_episodes: Number of evaluation episodes
        render: Whether to render the environment
    """
    if render:
        env = gym.make(env_name, render_mode='human')
    else:
        env = gym.make(env_name)

    eval_rewards = []

    print(f"\nEvaluating agent on {env_name}...")
    print("-" * 50)

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        step = 0

        while not done and step < 500:
            # Select action (greedy, no exploration)
            action = agent.select_action(state, explore=False)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            state = next_state
            step += 1

        eval_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward}, Steps = {step}")

    env.close()

    mean_reward = np.mean(eval_rewards)
    std_reward = np.std(eval_rewards)

    print("-" * 50)
    print(f"Evaluation Results:")
    print(f"  Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"  Max Reward: {np.max(eval_rewards):.2f}")
    print(f"  Min Reward: {np.min(eval_rewards):.2f}")

    return eval_rewards


if __name__ == "__main__":
    # Train agent
    agent, episode_rewards, moving_avg_rewards = train_agent(
        env_name='CartPole-v1',
        num_episodes=500,
        max_steps=500,
        save_dir='./models',
        plot_results=True
    )

    # Evaluate trained agent
    print("\n" + "=" * 50)
    eval_rewards = evaluate_agent(
        agent,
        env_name='CartPole-v1',
        num_episodes=10,
        render=False
    )

    # Final summary
    print("\n" + "=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)
    print(f"Final moving average reward: {moving_avg_rewards[-1]:.2f}")
    print(f"Best episode reward: {max(episode_rewards):.2f}")
    print(f"Evaluation mean reward: {np.mean(eval_rewards):.2f}")
    print("\nTraining complete! Check './models' directory for saved model.")
