# Active Inference vs PPO - Google Colab Notebook

This notebook provides a direct comparison between **Active Inference** (based on the Free Energy Principle) and **PPO** (Proximal Policy Optimization, a standard RL algorithm) on the CartPole-v1 environment.

## 🚀 Quick Start

### Option 1: Use the Full Notebook File

The entire notebook is available in `colab_notebook.py`. You can:

1. Open Google Colab: https://colab.research.google.com/
2. Create a new notebook
3. Copy each cell section (marked with `# CELL X:`) into separate Colab cells
4. Run cells in order

### Option 2: Copy Individual Cells

Below are the individual cells you can copy directly into Colab:

---

## 📦 Cell 1: Installation

```python
!pip install -q gymnasium
!pip install -q torch
!pip install -q matplotlib
!pip install -q tqdm
!pip install -q stable-baselines3[extra]
```

---

## 📚 Cell 2: Imports

```python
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
from stable_baselines3.common.callbacks import BaseCallback

print("✓ All imports successful!")
print(f"PyTorch version: {torch.__version__}")
print(f"Gymnasium version: {gym.__version__}")
```

---

## 🧠 Cell 3-4: Active Inference Implementation

Copy the Active Inference classes and training function from `colab_notebook.py` lines 27-318.

---

## 🤖 Cell 5: PPO Implementation

Copy the PPO training function from `colab_notebook.py` lines 320-382.

---

## 🏃 Cell 6: Run Training

Copy the training execution code from `colab_notebook.py` lines 384-413.

This will train both agents and show progress bars.

---

## 📊 Cell 7-8: Evaluation and Visualization

Copy the evaluation and visualization code from `colab_notebook.py` lines 415-650.

This creates a comprehensive comparison with 6 plots:
1. **Training Rewards**: Raw and smoothed rewards over episodes
2. **Episode Lengths**: How long each agent survives
3. **Evaluation Performance**: Bar chart comparing final performance
4. **Active Inference Losses**: Generative and preference model losses
5. **Learning Efficiency**: Cumulative average rewards
6. **Success Rate**: Percentage of episodes with reward ≥ 400

---

## 📈 Cell 9: Summary Statistics

Copy the summary statistics code from `colab_notebook.py` lines 652-710.

This provides detailed metrics including:
- Final average reward (last 100 episodes)
- Best episode performance
- Episodes needed to reach "solved" threshold (400)
- Success rates
- Evaluation statistics

---

## 🎬 Cell 10 (Optional): Visualize Behavior

Copy the visualization function from `colab_notebook.py` lines 712-end.

Use it to watch the agents play:
```python
visualize_agent(ai_agent, agent_type='ai', num_episodes=3)
visualize_agent(ppo_model, agent_type='ppo', num_episodes=3)
```

---

## 🎯 What to Expect

### Active Inference Agent
- **Strengths**:
  - Principled exploration through epistemic value
  - Learns a world model (can predict future states)
  - Uncertainty-aware decision making
- **Typical Performance**: 350-450 average reward after 500 episodes

### PPO Agent
- **Strengths**:
  - Highly optimized standard RL algorithm
  - Sample efficient
  - Stable training
- **Typical Performance**: 400-500 average reward after equivalent training

### Training Time
- Active Inference: ~3-5 minutes on CPU
- PPO: ~5-7 minutes on CPU
- Use GPU runtime for faster training!

---

## 🔬 Key Differences

| Aspect | Active Inference | PPO |
|--------|------------------|-----|
| **Paradigm** | Free Energy Principle | Policy Gradient RL |
| **Model** | Learns world model + preferences | Learns policy + value function |
| **Exploration** | Epistemic value (uncertainty) | Entropy bonus |
| **Action Selection** | Expected free energy minimization | Policy network output |
| **Theoretical Basis** | Neuroscience (how brain works) | Optimization (maximize reward) |

---

## 💡 Customization Ideas

### 1. Try Different Environments
```python
train_active_inference(env_name='MountainCar-v0', num_episodes=1000)
train_ppo(env_name='MountainCar-v0', total_timesteps=500000)
```

### 2. Adjust Hyperparameters

**Active Inference:**
- `tau`: Temperature (lower = more greedy, higher = more exploratory)
- `hidden_dim`: Network size
- `learning_rate`: Learning speed

**PPO:**
- `learning_rate`: Learning speed
- `n_steps`: Steps per update
- `batch_size`: Batch size for optimization

### 3. Extend Training
```python
# Longer training
train_active_inference(num_episodes=1000)
train_ppo(total_timesteps=500000)
```

---

## 📖 Understanding the Results

### Plot Interpretations

1. **Training Rewards**: Shows learning progress. Look for upward trend.
2. **Episode Length**: In CartPole, longer is better (max 500).
3. **Evaluation Performance**: Final performance comparison with error bars.
4. **AI Losses**: Should decrease, indicating better world model and preferences.
5. **Learning Efficiency**: Cumulative average shows sample efficiency.
6. **Success Rate**: Percentage achieving "good" performance (≥400 reward).

### What Makes a Good Agent?

CartPole is considered "solved" when achieving average reward of 400+ over 100 episodes.

---

## 🐛 Troubleshooting

**Issue**: Package installation fails
- **Solution**: Restart runtime and try again

**Issue**: Training is slow
- **Solution**: Use GPU runtime (Runtime → Change runtime type → GPU)

**Issue**: Plots not showing
- **Solution**: Make sure `%matplotlib inline` is set (usually default in Colab)

**Issue**: Out of memory
- **Solution**: Reduce `hidden_dim`, `buffer_size`, or use smaller batch sizes

---

## 🎓 Learning Resources

### Active Inference
- Friston, K. (2010). "The free-energy principle: a unified brain theory?"
- Da Costa, L., et al. (2020). "Active inference on discrete state-spaces"

### PPO
- Schulman, J., et al. (2017). "Proximal Policy Optimization Algorithms"
- Stable-Baselines3 documentation

---

## 🤝 Contributing

Ideas for improvements:
- [ ] Add more environments (MountainCar, LunarLander, etc.)
- [ ] Implement continuous action spaces
- [ ] Add more RL baselines (A2C, SAC, DQN)
- [ ] Hyperparameter tuning comparison
- [ ] Sample efficiency analysis

---

## 📄 License

MIT License - Free to use and modify!

---

**Enjoy comparing Active Inference with standard RL!** 🧠🤖
