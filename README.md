# 🎮 Pac-Man Deep Reinforcement Learning Project

A comprehensive Deep Reinforcement Learning project for training agents to play Pac-Man (and other Atari games) using DQN and advanced variants. Built with PyTorch, Gymnasium, and Hydra for configuration management.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Training](#training)
- [Monitoring & Visualization](#monitoring--visualization)
- [Replay & Evaluation](#replay--evaluation)
- [SLURM Cluster Integration](#slurm-cluster-integration)
- [Model Architecture](#model-architecture)
- [Training Stability](#training-stability)
- [Learning Path](#learning-path)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This project implements a production-ready DQN (Deep Q-Network) agent for Atari environments, with a focus on:

- **Reproducibility**: Configuration-driven training with automatic run tracking
- **Scalability**: SLURM cluster support for large-scale experiments
- **Stability**: Battle-tested techniques for stable training
- **Flexibility**: Easy to experiment with different architectures and hyperparameters

---

## ✨ Features

### Core Features
- ✅ **DQN Agent** with target network and experience replay
- ✅ **Hydra Configuration** - YAML-based config system with interpolation
- ✅ **Automatic Run Management** - Unique run IDs, organized outputs
- ✅ **TensorBoard Integration** - Real-time training visualization
- ✅ **Checkpointing** - Save best and final models
- ✅ **Replay Visualization** - Watch trained agents in action
- ✅ **SLURM Support** - Production cluster deployment
- ✅ **Data Augmentation** - Random shifts for training stability

### Advanced Features
- ✅ **Efficient Replay Buffer** - Memory-optimized experience storage
- ✅ **Gradient Clipping** - Prevent exploding gradients
- ✅ **Loss Clipping** - Handle outlier losses
- ✅ **Reward Clipping** - Standard Atari preprocessing
- ✅ **Learning Rate Scheduling** - Cosine annealing
- ✅ **EMA Target Network** - Exponential moving average updates
- ✅ **Evaluation Recording** - Automatic replay generation

---

## 📁 Project Structure

```
pac_man/
├── train_from_config.py          # Main training entry point
├── replay_agent.py               # Replay recorded episodes
├── launch_tensorboard.sh         # TensorBoard launcher
├── run_slurm.sh                  # SLURM production script
├── run_slurm_dbg.sh              # SLURM debug script (shorter time)
│
├── configs_yaml/                 # Hydra configuration files
│   ├── dqn_baseline.yaml         # Standard DQN config
│   ├── dqn_resnet.yaml           # ResNet architecture
│   ├── dqn_pool_reg.yaml         # Pooling regularization
│   └── dqn_pool_hl-gauss.yaml    # Advanced variant
│
├── training/                     # Agent implementations
│   ├── __init__.py
│   └── agents.py                 # DQAgent, EfficientDQAgent
│
├── modules/                      # Neural network components
│   ├── __init__.py
│   ├── modules.py                # DQN, ResNet architectures
│   ├── blocks.py                 # Reusable blocks (e.g., RandomShiftsAug)
│   └── losses.py                 # Custom loss functions
│
├── utils/                        # Utilities
│   ├── __init__.py               # ReplayBuffer, helper functions
│   └── get_next_run_number.py    # Auto-increment run IDs
│
├── gym/                          # Virtual environment (created on setup)
│
├── logs/                         # Training logs (auto-generated)
├── checkpoints/                  # Model checkpoints (auto-generated)
├── runs/                         # TensorBoard logs (auto-generated)
├── slurm_logs/                   # SLURM job outputs (auto-generated)
├── eval_replays/                 # Recorded evaluation episodes
│
├── CONFIG_GUIDE.md               # Detailed configuration guide
├── SLURM_GUIDE.md                # SLURM submission guide
├── TENSORBOARD_REMOTE_GUIDE.md   # Remote visualization guide
├── TRAINING_STABILITY_NOTES.md   # Stability techniques explained
├── MEMORY.md                     # Project notes and decisions
└── README.md                     # This file
```

---

## 🛠️ Installation

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (recommended)
- SLURM cluster access (optional, for cluster training)

### Step-by-Step Setup

1. **Clone the repository**
   ```bash
   cd /leonardo_work/cin_staff/gcarlini/pac_man
   ```

2. **Create virtual environment**
   ```bash
   python -m venv gym
   source gym/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   pip install gymnasium[atari,accept-rom-license]
   pip install ale-py
   pip install hydra-core omegaconf
   pip install tensorboard
   pip install opencv-python
   pip install numpy
   ```

4. **Verify installation**
   ```bash
   python -c "import gymnasium; import torch; import hydra; print('✓ All dependencies installed')"
   ```

---

## 🚀 Quick Start

### Train with Default Configuration

```bash
# Activate environment
source gym/bin/activate

# Train Ms. Pac-Man DQN agent
python train_from_config.py --config configs_yaml/dqn_baseline.yaml
```

### Train with Custom Configuration

```bash
# Use a different architecture
python train_from_config.py --config configs_yaml/dqn_resnet.yaml

# Create your own config
cp configs_yaml/dqn_baseline.yaml configs_yaml/my_experiment.yaml
# Edit configs_yaml/my_experiment.yaml
python train_from_config.py --config configs_yaml/my_experiment.yaml
```

### Train on SLURM Cluster

```bash
# Production run (12.5 hours)
sbatch run_slurm.sh configs_yaml/dqn_baseline.yaml

# Debug run (30 minutes, faster queue)
sbatch run_slurm_dbg.sh configs_yaml/dqn_baseline.yaml
```

---

## ⚙️ Configuration

### Configuration System

This project uses **Hydra** for flexible, hierarchical configuration. All hyperparameters, paths, and model settings are defined in YAML files.

### Key Configuration Sections

#### 1. Experiment Metadata
```yaml
experiment:
  name: "dqn_baseline"      # Used for run directories
  seed: 42                   # Random seed for reproducibility
  device: "cuda"             # "cuda" or "cpu"
```

#### 2. Paths (Auto-Managed)
```yaml
paths:
  base_log_dir: "logs"
  base_checkpoint_dir: "checkpoints"
  base_runs_dir: "runs"
  # These are automatically resolved with run IDs
```

#### 3. Agent Configuration
```yaml
agent:
  _target_: training.agents.DQAgent
  
  # Environment
  env:
    _target_: gymnasium.make
    id: "ALE/MsPacman-v5"
    frameskip: 4
    repeat_action_probability: 0.25
  
  # Replay Buffer
  replay_buffer:
    _target_: utils.ReplayBuffer
    max_size: 32000
    device: ${experiment.device}
  
  # Model Architecture
  model:
    _target_: modules.modules.DQN
    _partial_: true
    embed_dim: 16
    channel_multipliers: [1, 2, 4, 8]
    kernel_size: 3
  
  # Optimizer
  optimizer:
    _target_: torch.optim.Adam
  
  # Training Parameters
  num_episodes: 1000
  batch_size: 32
  min_experiences: 4096
  epsilon_start: 1.0
  epsilon_min: 0.05
  gamma: 0.99
  target_update_tau: 0.001  # EMA decay
  gradient_clip: 10.0
  loss_clip: 10.0
  clip_reward: true
```

### Available Configurations

| Config File | Description | Use Case |
|-------------|-------------|----------|
| `dqn_baseline.yaml` | Standard DQN | Baseline experiments |
| `dqn_resnet.yaml` | ResNet architecture | Deeper networks |
| `dqn_pool_reg.yaml` | Pooling regularization | Stability focus |
| `dqn_pool_hl-gauss.yaml` | Advanced variant | Research experiments |

---

## 🏋️ Training

### Training Loop Overview

1. **Initialization**: Load config, create directories, instantiate agent
2. **Experience Collection**: Agent interacts with environment (ε-greedy)
3. **Training**: Sample from replay buffer, compute loss, backpropagate
4. **Target Update**: EMA update of target network
5. **Logging**: Record metrics, save checkpoints, write TensorBoard events
6. **Evaluation**: Every 10 episodes, record evaluation replay

### Output Structure

Each training run creates organized directories:

```
pac_man/
├── logs/
│   └── dqn_baseline/
│       └── run-001/
│           └── training.log          # Detailed training log
│
├── checkpoints/
│   └── dqn_baseline/
│       └── run-001/
│           ├── checkpoint_best.pt    # Best performing model
│           └── checkpoint_final.pt   # Final model
│
├── runs/
│   └── dqn_baseline/
│       └── run-001/
│           ├── config.json           # Config used (reproducibility!)
│           └── events.out.tfevents.* # TensorBoard logs
│
└── eval_replays/
    └── dqn_baseline/
        └── run-001/
            └── MsPacman/
                └── eval_episode_10.json  # Recorded evaluation
```

### Training Metrics

The agent tracks and logs:

- **Reward/episode**: Episode return
- **Loss/value**: Training loss (clipped for stability)
- **Epsilon/value**: Current exploration rate
- **Gradient norm**: Gradient magnitude (stability monitoring)
- **Best reward**: Best episode reward so far

---

## 📊 Monitoring & Visualization

### TensorBoard (Local)

```bash
# Start TensorBoard
./launch_tensorboard.sh

# Or manually
source gym/bin/activate
tensorboard --logdir runs/
```

Then open: `http://localhost:6006`

### TensorBoard (Remote SSH)

If training on a remote cluster:

**Method 1: VS Code Remote SSH** (Recommended)
1. Connect via VS Code Remote SSH
2. Run `./launch_tensorboard.sh` in terminal
3. Click "Open in Browser" when prompted

**Method 2: SSH Tunnel**
```bash
# On remote server
./launch_tensorboard.sh

# On local machine (new terminal)
ssh -L 6006:localhost:6006 user@remote.server

# Open browser
http://localhost:6006
```

See [`TENSORBOARD_REMOTE_GUIDE.md`](TENSORBOARD_REMOTE_GUIDE.md) for detailed instructions.

### Training Logs

```bash
# View latest training log
tail -f logs/dqn_baseline/run-*/training.log

# View SLURM output
tail -f slurm_logs/slurm_<JOB_ID>.out
```

---

## 🎬 Replay & Evaluation

### Watch Trained Agents

After training, watch recorded evaluation episodes:

```bash
# Basic replay
python replay_agent.py ALE/MsPacman-v5 --replays-dir eval_replays/dqn_baseline/run-001/MsPacman

# Custom FPS
python replay_agent.py ALE/MsPacman-v5 --fps 30

# Start from specific episode
python replay_agent.py ALE/MsPacman-v5 --start-episode 50

# Show only every Nth episode
python replay_agent.py ALE/MsPacman-v5 --skip-every 5

# Show best episode from each window
python replay_agent.py ALE/MsPacman-v5 --skip-every 10 --show-best

# Stop after best episode
python replay_agent.py ALE/MsPacman-v5 --end-at-best

# Loop continuously
python replay_agent.py ALE/MsPacman-v5 --loop
```

### Controls During Replay

- **Q** or **Esc**: Quit replay
- **Space**: Pause (if implemented)

### Evaluation Recording

The agent automatically records evaluation episodes every 10 episodes during training. These are saved as JSON files containing:

- Episode number
- Random seed
- Total reward
- Action sequence

This allows **exact reproduction** of evaluation runs for analysis or visualization.

---

## 🖥️ SLURM Cluster Integration

### Quick Start

```bash
# Submit production job (12.5 hours)
sbatch run_slurm.sh configs_yaml/dqn_baseline.yaml

# Submit debug job (30 minutes, faster queue)
sbatch run_slurm_dbg.sh configs_yaml/dqn_baseline.yaml
```

### SLURM Configuration

Edit `run_slurm.sh` to match your cluster:

```bash
#SBATCH --account=cin_staff           # Your account
#SBATCH --partition=boost_usr_prod    # Your partition
#SBATCH --cpus-per-task=8             # CPU cores
#SBATCH --gres=gpu:1                  # GPUs (0 for CPU-only)
#SBATCH --mem=64G                     # RAM
#SBATCH --time=12:30:00               # Time limit
```

### Monitor Jobs

```bash
# Check job status
squeue --me

# Check specific job
squeue -j <JOB_ID>

# Cancel job
scancel <JOB_ID>

# View job output
tail -f slurm_logs/slurm_<JOB_ID>.out
```

See [`SLURM_GUIDE.md`](SLURM_GUIDE.md) for comprehensive SLURM documentation.

---

## 🧠 Model Architecture

### Standard DQN

```
Input: 4 stacked frames (128x128x3 or grayscale)
↓
Conv2d(4→32, k=3, s=1, p=1) + ReLU + BatchNorm + MaxPool
↓
Conv2d(32→64, k=3, s=1, p=1) + ReLU + BatchNorm + MaxPool
↓
Conv2d(64→128, k=3, s=1, p=1) + ReLU + BatchNorm + MaxPool
↓
Conv2d(128→256, k=3, s=1, p=1) + ReLU + BatchNorm + MaxPool
↓
Global Average Pooling → (256,)
↓
Linear(256 → num_actions)
```

**Key Design Choices**:
- **Frame Stacking**: 4 consecutive frames for temporal information
- **Global Average Pooling**: Reduces parameters vs. flattening
- **BatchNorm**: Stabilizes training
- **Channel Multipliers**: `[1, 2, 4, 8]` for progressive feature extraction

### ResNet Variant

Available in `dqn_resnet.yaml` for deeper architectures with residual connections.

---

## 🛡️ Training Stability

This project implements several techniques to ensure stable training:

### 1. Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
```
Prevents exploding gradients during backpropagation.

### 2. Loss Clipping
```python
loss_value = np.clip(loss_value, 0.0, 10.0)
```
Prevents extreme loss values from destabilizing training.

### 3. Reward Clipping
```python
clipped_reward = np.sign(reward)
```
Standard Atari preprocessing: clips rewards to {-1, 0, +1}.

### 4. Data Augmentation
```python
self.aug = RandomShiftsAug(pad=8)
```
Random translations improve robustness and generalization.

### 5. EMA Target Network
```python
self.target_model = AveragedModel(
    self.model, 
    multi_avg_fn=get_ema_multi_avg_fn(decay=self.target_update_tau)
)
```
Exponential moving average updates for stable targets.

### 6. Learning Rate Scheduling
```python
scheduler = CosineAnnealingLR(optimizer, T_max=num_episodes*10)
```
Gradually reduces learning rate for fine-tuning.

See [`TRAINING_STABILITY_NOTES.md`](TRAINING_STABILITY_NOTES.md) for detailed explanations.

---

## 📚 Learning Path

This project is designed as a learning platform:

### Phase 1: DQN Fundamentals ✅
- Understand Q-learning
- Implement experience replay
- Target networks
- ε-greedy exploration

### Phase 2: Model-Based RL (Future)
- Learn environment dynamics
- Predict next states and rewards
- Planning with learned models

### Phase 3: World Models (Future)
- JEPA (Joint-Embedding Predictive Architectures)
- DreamerV3
- Latent space planning

### Phase 4: Advanced Topics (Future)
- MuZero
- VQ-VAE + Transformers
- Offline RL

**Philosophy**: Master each component before advancing. This codebase provides the foundation.

---

## 🔧 Troubleshooting

### Common Issues

#### 1. **CUDA Out of Memory**
**Solution**: Reduce `batch_size` or `buffer_size` in config
```yaml
agent:
  batch_size: 16  # Was 32
  replay_buffer:
    max_size: 16000  # Was 32000
```

#### 2. **Training Diverges**
**Symptoms**: Loss explodes, rewards drop to zero

**Solutions**:
- Reduce learning rate: `optimizer.lr: 0.00005`
- Increase gradient clipping: `gradient_clip: 5.0`
- Enable reward clipping: `clip_reward: true`
- Check target update tau: `target_update_tau: 0.001`

#### 3. **Agent Doesn't Learn**
**Symptoms**: Rewards stay flat, epsilon doesn't decay

**Solutions**:
- Increase `min_experiences`: Start training later
- Check environment: Ensure gym registers correctly
- Verify frame stacking: `frame_stack: 4`
- Increase exploration: `epsilon_start: 1.0`, `epsilon_min: 0.1`

#### 4. **SLURM Job Fails Immediately**
**Solutions**:
- Check partition: `sinfo` to see available partitions
- Verify account: `sacctmgr show assoc user=$USER`
- Reduce resources: Try fewer GPUs or less memory
- Check logs: `cat slurm_logs/slurm_<JOB_ID>.err`

#### 5. **TensorBoard Won't Start**
**Solutions**:
```bash
# Kill existing TensorBoard
pkill -f tensorboard

# Clear port
lsof -ti:6006 | xargs kill -9

# Restart
./launch_tensorboard.sh
```

### Getting Help

1. Check training logs: `logs/<experiment>/run-*/training.log`
2. Check SLURM logs: `slurm_logs/slurm_<JOB_ID>.out`
3. Review config: `runs/<experiment>/run-*/config.json`
4. Consult guides:
   - [`CONFIG_GUIDE.md`](CONFIG_GUIDE.md)
   - [`SLURM_GUIDE.md`](SLURM_GUIDE.md)
   - [`TRAINING_STABILITY_NOTES.md`](TRAINING_STABILITY_NOTES.md)

---

## 📝 Additional Resources

### Documentation Files

- [`CONFIG_GUIDE.md`](CONFIG_GUIDE.md) - Detailed configuration tutorial
- [`SLURM_GUIDE.md`](SLURM_GUIDE.md) - Cluster submission guide
- [`TENSORBOARD_REMOTE_GUIDE.md`](TENSORBOARD_REMOTE_GUIDE.md) - Remote visualization
- [`TRAINING_STABILITY_NOTES.md`](TRAINING_STABILITY_NOTES.md) - Stability techniques
- [`MEMORY.md`](MEMORY.md) - Project decisions and notes

### Key Files

- [`train_from_config.py`](train_from_config.py) - Main training script
- [`replay_agent.py`](replay_agent.py) - Episode replay utility
- [`training/agents.py`](training/agents.py) - Agent implementations
- [`modules/modules.py`](modules/modules.py) - Model architectures
- [`configs_yaml/dqn_baseline.yaml`](configs_yaml/dqn_baseline.yaml) - Reference config

---

## 🎓 Educational Notes

This project was created to:

1. **Learn RL Fundamentals**: Hands-on DQN implementation
2. **Practice Production Code**: Configuration management, logging, checkpointing
3. **Prepare for Advanced Topics**: Foundation for world models and JEPA
4. **Experiment Safely**: Isolated runs, reproducibility, monitoring

**Target Audience**: Deep learning practitioners transitioning to RL

**Prerequisites**: 
- PyTorch basics
- Neural network fundamentals
- Basic Python

**No RL experience required** - the code is well-commented and documented.

---

## 📄 License

This project is for educational and research purposes.

---

## 🙏 Acknowledgments

- **Gymnasium**: Atari environment framework
- **PyTorch**: Deep learning framework
- **Hydra**: Configuration management
- **Original DQN Paper**: Mnih et al., 2015, "Human-level control through deep reinforcement learning"

---

## 📞 Contact

For questions or issues, refer to the documentation files or check the training logs.

**Happy Training! 🎮🚀**
