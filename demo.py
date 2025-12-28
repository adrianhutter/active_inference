"""
Demo script to visualize a trained Active Inference agent.

This script loads a trained agent and displays it performing in the environment.
"""

import gymnasium as gym
import numpy as np
import argparse
import os

from active_inference_agent import ActiveInferenceAgent


def demo_agent(model_path, env_name='CartPole-v1', num_episodes=5, delay=0.02):
    """
    Demonstrate a trained agent with visualization.

    Args:
        model_path: Path to saved model
        env_name: Name of the Gym environment
        num_episodes: Number of episodes to run
        delay: Delay between frames (seconds)
    """
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train an agent first using: python train.py")
        return

    # Create environment with rendering
    env = gym.make(env_name, render_mode='human')

    # Get dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Create and load agent
    agent = ActiveInferenceAgent(
        state_dim=state_dim,
        action_dim=action_dim
    )
    agent.load(model_path)

    print(f"Demonstrating trained agent on {env_name}")
    print(f"Model: {model_path}")
    print("-" * 50)

    # Run episodes
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        step = 0
        done = False

        while not done and step < 500:
            # Render environment
            env.render()

            # Select action (greedy)
            action = agent.select_action(state, explore=False)

            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            state = next_state
            step += 1

        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step}")

    env.close()
    print("\nDemo complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Demonstrate trained Active Inference agent')
    parser.add_argument(
        '--model',
        type=str,
        default='./models/CartPole-v1_agent.pt',
        help='Path to trained model'
    )
    parser.add_argument(
        '--env',
        type=str,
        default='CartPole-v1',
        help='Gym environment name'
    )
    parser.add_argument(
        '--episodes',
        type=int,
        default=5,
        help='Number of episodes to run'
    )

    args = parser.parse_args()

    demo_agent(
        model_path=args.model,
        env_name=args.env,
        num_episodes=args.episodes
    )
