"""
Quick test script to verify the Active Inference agent implementation.
"""

import gymnasium as gym
import numpy as np
import torch

from active_inference_agent import ActiveInferenceAgent


def test_agent_creation():
    """Test that the agent can be created properly."""
    print("Test 1: Creating agent...")
    agent = ActiveInferenceAgent(
        state_dim=4,
        action_dim=2,
        hidden_dim=64
    )
    print("✓ Agent created successfully")
    return agent


def test_action_selection(agent):
    """Test that the agent can select actions."""
    print("\nTest 2: Testing action selection...")
    state = np.random.randn(4)
    action = agent.select_action(state, explore=True)
    assert action in [0, 1], f"Invalid action: {action}"
    print(f"✓ Action selected: {action}")


def test_experience_storage(agent):
    """Test storing experiences in replay buffer."""
    print("\nTest 3: Testing experience storage...")
    state = np.random.randn(4)
    action = 0
    reward = 1.0
    next_state = np.random.randn(4)
    done = False

    agent.store_transition(state, action, reward, next_state, done)
    assert len(agent.replay_buffer) == 1, "Failed to store transition"
    print(f"✓ Experience stored, buffer size: {len(agent.replay_buffer)}")


def test_training(agent):
    """Test that the agent can be trained."""
    print("\nTest 4: Testing training...")

    # Fill buffer with random experiences
    for _ in range(100):
        state = np.random.randn(4)
        action = np.random.randint(0, 2)
        reward = np.random.rand()
        next_state = np.random.randn(4)
        done = False
        agent.store_transition(state, action, reward, next_state, done)

    # Train
    loss_dict = agent.train()
    assert 'gen_loss' in loss_dict, "Missing gen_loss"
    assert 'pref_loss' in loss_dict, "Missing pref_loss"
    print(f"✓ Training successful")
    print(f"  Gen loss: {loss_dict['gen_loss']:.4f}")
    print(f"  Pref loss: {loss_dict['pref_loss']:.4f}")


def test_environment_interaction():
    """Test agent interacting with actual environment."""
    print("\nTest 5: Testing environment interaction...")

    env = gym.make('CartPole-v1')
    agent = ActiveInferenceAgent(
        state_dim=4,
        action_dim=2,
        hidden_dim=64
    )

    state, _ = env.reset()
    total_reward = 0

    for step in range(50):
        action = agent.select_action(state, explore=True)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.store_transition(state, action, reward, next_state, terminated or truncated)

        if len(agent.replay_buffer) >= agent.batch_size:
            agent.train()

        total_reward += reward
        state = next_state

        if terminated or truncated:
            break

    env.close()
    print(f"✓ Episode completed: {step + 1} steps, reward = {total_reward:.2f}")


def test_save_load(agent):
    """Test saving and loading the agent."""
    print("\nTest 6: Testing save/load...")

    # Save
    save_path = '/tmp/test_agent.pt'
    agent.save(save_path)

    # Create new agent and load
    new_agent = ActiveInferenceAgent(
        state_dim=4,
        action_dim=2,
        hidden_dim=64
    )
    new_agent.load(save_path)

    print("✓ Save/load successful")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("ACTIVE INFERENCE AGENT TEST SUITE")
    print("=" * 60)

    try:
        agent = test_agent_creation()
        test_action_selection(agent)
        test_experience_storage(agent)
        test_training(agent)
        test_environment_interaction()
        test_save_load(agent)

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        print("\nThe implementation is working correctly.")
        print("You can now run: python train.py")

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"TEST FAILED! ✗")
        print("=" * 60)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
