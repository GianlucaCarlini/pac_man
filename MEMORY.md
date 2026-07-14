# Pac-Man RL Project - Memory & Progress Log

**Date Started**: 2026-07-14  
**Project**: Pac-Man DQN Agent  
**Goal**: Learn RL fundamentals → Build world models (JEPA)  
**Experience Level**: DL expert, RL beginner

---

## 📋 Project Overview

### Current State
- **Environment**: Gymnasium with ALE (Ms. Pac-Man)
- **Algorithm**: DQN (Deep Q-Network)
- **Architecture**: CNN with frame stacking (4 frames)
- **Status**: Training pipeline working, debugging memory issues

### Project Structure
```
pac_man/
├── pac_man.py                 # Main training script
├── modules/
│   └── modules.py            # DQN model architecture
├── utils/
│   └── __init__.py           # ReplayBuffer, preprocessing
├── gym/                      # Virtual environment
├── logs/                     # Training logs
├── checkpoints/              # Model checkpoints
├── runs/                     # TensorBoard logs
├── slurm_logs/               # SLURM job logs
└── run_slurm.sh             # SLURM submission script
```

---

## 🎯 Key Decisions & Rationale

### 1. **Start with DQN on Pac-Man**
**Why**: Simple enough to understand, complex enough to learn RL fundamentals
- Discrete action space (9 actions)
- Visual input (grayscale frames)
- Clear reward signal (score)
- Well-studied benchmark (easy to compare)

### 2. **Learning Path**
```
Phase 1: Master DQN fundamentals (current)
Phase 2: Model-based RL (dynamics models)
Phase 3: World Models (JEPA, DreamerV3)
Phase 4: Advanced topics (MuZero, VQ-VAE + Transformers)
```

**Philosophy**: Learn by doing, understand each component before moving on

---

## 🔧 Implementation Details

### DQN Architecture
```python
Input: 4 stacked frames (84x84)
↓
Conv2d(4, 32, kernel=3, stride=1, padding=1) + ReLU + BatchNorm + MaxPool
↓
Conv2d(32, 64, kernel=3, stride=1, padding=1) + ReLU + BatchNorm + MaxPool
↓
Conv2d(64, 128, kernel=3, stride=1, padding=1) + ReLU + BatchNorm + MaxPool
↓
Conv2d(128, 256, kernel=3, stride=1, padding=1) + ReLU + BatchNorm + MaxPool
↓
Global Average Pooling → (256,)
↓
Linear(256, num_actions)
```

**Key Design Choices**:
- Frame stacking: 4 frames (temporal information)
- Global average pooling instead of flattening (fewer parameters)
- BatchNorm for stability
- embed_dim=32 (can be adjusted)

### Training Configuration
```python
# Hyperparameters
batch_size = 32
min_experiences = 4096  # Start training after this many samples
buffer_size = 10000     # Replay buffer capacity
gamma = 0.99            # Discount factor
lr = 0.0001             # Adam learning rate
epsilon_start = 1.0     # Initial exploration
epsilon_decay = 0.9995  # Per-episode decay
epsilon_min = 0.05      # Minimum exploration
target_update_freq = 1000  # Hard update every N steps
```

### Loss & Optimization
- **Loss Function**: Huber loss (δ=1.0) - robust to outliers
- **Optimizer**: Adam with learning rate 0.0001
- **Scheduler**: CosineAnnealingLR (T_max=10000, eta_min=1e-5)
- **Gradient Clipping**: max_norm=10.0
- **Loss Clipping**: cap at 10.0 for logging

### Reward Processing
```python
# Reward clipping to {-1, 0, +1}
clipped_reward = np.sign(reward)
if clipped_reward == 0:
    clipped_reward = np.sign(reward + 0.01)
```

**Why**: Standard Atari DQN practice, prevents large rewards from dominating Q-values

### Target Network
- **Current**: Hard copy every 1000 steps
- **Future improvement**: Soft updates (EMA) every step with τ=0.005

---

## 🐛 Issues Encountered & Solutions

### Issue 1: OOM (Out Of Memory) - Job Killed by SLURM

**Error**:
```
slurmstepd: error: Detected 1 oom_kill event in StepId=49375197.batch
```

**Initial Analysis** (WRONG):
- Assumed buffer_size=100,000
- Calculated ~22GB for replay buffer
- Recommended reducing buffer size

**Correction**:
- Actual buffer_size=10,000 (not 100,000!)
- Buffer memory: ~2.2GB (not 22GB)
- Real culprits: ALE environment, frame processing copies, PyTorch overhead, memory fragmentation

**Solution Applied**:
```bash
# SLURM script update
#SBATCH --mem=64G    # Increased from 32G
#SBATCH --time=02:00:00  # Increased from 1:00:00
```

**Memory Optimization** (still useful):
```python
# utils/__init__.py - ReplayBuffer
# Store as uint8 instead of float32 (4x memory reduction)
def add(self, experience):
    state_stack_np = (state_stack.numpy() * 255).astype(np.uint8)
    next_state_stack_np = (next_state_stack.numpy() * 255).astype(np.uint8)
    self.buffer.append((state_stack_np, action, reward, next_state_stack_np, done))

def sample(self, batch_size):
    # Convert back to float32 and normalize
    states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device) / 255.0
```

**Lesson**: Always verify assumptions! Check actual values before calculating.

---

### Issue 2: High Loss Variance

**Observation**:
- Loss values ranged from 0.003 to 1.55 (500x variance!)
- Episode rewards: 100 to 1780 (high variance)

**Solutions Applied**:
1. **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)`
2. **Loss Clipping**: `np.clip(loss_value, 0.0, 10.0)`
3. **Reward Clipping**: Transform to {-1, 0, +1}
4. **Gradient Norm Logging**: Track in TensorBoard for debugging

**Expected Improvement**:
- Loss variance should decrease
- Training should be more stable
- Easier to tune hyperparameters

---

## 📊 Training Progress

### First Run (2026-07-14 12:28)
- **Episodes**: 1-20 (killed at episode 20 due to OOM)
- **Best Reward**: 1130 (episode 11)
- **Epsilon**: Decayed from 1.0 to 0.05 by episode 13
- **Loss**: Oscillating 0.5-2.4 (high variance)
- **Status**: Killed by OOM at 32GB limit

### Second Run (2026-07-14 15:13) - In Progress
- **Memory**: 64GB allocated
- **Expected**: Should complete without OOM issues
- **Monitoring**: TensorBoard via SSH tunnel

---

## 🛠️ Tools & Infrastructure

### SLURM Configuration
```bash
#SBATCH --job-name=pacman_dqn
#SBATCH --account=cin_staff
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/slurm_%j.out
#SBATCH --error=slurm_logs/slurm_%j.err
```

### TensorBoard Remote Access
**Method**: SSH tunneling
```bash
# Remote server
./launch_tensorboard.sh

# Local machine
ssh -L 6006:localhost:6006 your_username@server

# Browser
http://localhost:6006
```

**Helper Scripts Created**:
- `launch_tensorboard.sh` - Auto-finds latest run
- `TENSORBOARD_REMOTE_GUIDE.md` - Complete guide
- `SLURM_GUIDE.md` - SLURM usage reference

---

## 📈 Metrics to Track

### Primary Metrics
1. **Episode Reward** (most important)
   - Look for upward trend over episodes
   - Expect high variance episode-to-episode
   - Track rolling average (last 50-100 episodes)

2. **Loss**
   - Should gradually decrease
   - Some oscillation is normal
   - Watch for divergence (sudden increase)

3. **Epsilon**
   - Should decay from 1.0 to 0.05
   - Controls exploration vs exploitation

### Diagnostic Metrics
4. **Gradient Norm**
   - Healthy range: 0.1-5.0
   - >10.0: Gradients exploding (clipping helps)
   - <0.01: Gradients vanishing

5. **Q-Values** (future addition)
   - Should increase as agent learns
   - Watch for divergence

6. **Memory Usage** (future addition)
   - Track to prevent future OOM issues

---

## 🎓 Key Learnings So Far

### RL-Specific
1. **Reward clipping is standard** in Atari DQN
2. **Gradient clipping is crucial** for stable training
3. **Target networks** prevent moving target problem
4. **Experience replay** breaks temporal correlations
5. **Epsilon-greedy** balances exploration/exploitation

### Implementation
1. **Memory management matters** - uint8 vs float32 = 4x difference
2. **Always verify assumptions** - buffer_size was 10k not 100k!
3. **Logging is critical** - TensorBoard helps debug training
4. **SLURM resource allocation** - need to estimate memory properly

### Debugging
1. **OOM errors** - check all memory consumers, not just obvious ones
2. **High loss variance** - normal in RL, but can be reduced with clipping
3. **Training instability** - multiple factors (gradients, rewards, targets)

---

## 🚀 Next Steps (Immediate)

### 1. **Complete Current Training Run**
- Monitor with TensorBoard
- Ensure it completes without OOM
- Collect baseline metrics

### 2. **Analyze Results**
- Plot reward curve
- Check if agent is learning (upward trend)
- Identify any remaining instability

### 3. **Implement Improvements** (in order)
```
Priority 1: Soft target updates (replace hard copy)
Priority 2: Double DQN (fix overestimation bias)
Priority 3: Prioritized Experience Replay (better sampling)
Priority 4: Dueling DQN architecture (value + advantage)
```

### 4. **Hyperparameter Tuning**
- Learning rate (try 0.00025, standard in DQN)
- Buffer size (can increase back to 100k with uint8)
- Epsilon decay (slower decay = more exploration)
- Batch size (32, 64, 128)

---

## 🔮 Future Directions (World Models Path)

### Phase 1: Solidify DQN (1-2 weeks)
- Get stable, reproducible results
- Understand each component deeply
- Experiment with variations

### Phase 2: Simple Model-Based RL (2-3 weeks)
- Learn dynamics model: `s' = f(s, a)`
- Start with linear model in latent space
- Use existing CNN encoder
- Predict next latent state

### Phase 3: JEPA (Joint Embedding Predictive Architecture) (3-4 weeks)
- Study Yann LeCun's JEPA papers
- Implement simple version for Pac-Man
- Learn representations by prediction in latent space
- Key insight: Predict representations, not pixels

### Phase 4: Advanced World Models (1-2 months)
- DreamerV3 (RSSM + actor-critic in latent space)
- MuZero (learn dynamics without reconstruction)
- VQ-VAE + Transformers (discrete latents)

---

## 📚 Resources & References

### Papers
1. **DQN**: Mnih et al. (2015) - "Human-level control through deep reinforcement learning"
2. **Double DQN**: Van Hasselt et al. (2016) - "Deep Reinforcement Learning with Double Q-learning"
3. **Prioritized Experience Replay**: Schaul et al. (2016)
4. **Dueling DQN**: Wang et al. (2016) - "Dueling Network Architectures for Deep Reinforcement Learning"
5. **JEPA**: LeCun (2022) - "A Path Towards Autonomous Machine Intelligence"
6. **DreamerV3**: Hafner et al. (2023) - "Mastering Diverse Domains through World Models"

### Codebases to Study
- **Stable Baselines3**: Clean RL implementations
- **DreamerV3**: https://github.com/danijar/dreamerv3
- **TorchBeast**: Distributed RL

### Books/Courses
- **Sutton & Barto**: "Reinforcement Learning: An Introduction" (free online)
- **David Silver's RL Course**: YouTube lectures
- **Spinning Up**: OpenAI's RL resource

---

## 💡 Ideas & Experiments to Try

### Short-term
- [ ] Compare hard vs soft target updates
- [ ] Try different reward clipping strategies
- [ ] Experiment with frame skip values (1, 2, 4)
- [ ] Add gradient norm monitoring to logs
- [ ] Track Q-value statistics

### Medium-term
- [ ] Implement Double DQN
- [ ] Add Prioritized Experience Replay
- [ ] Try Dueling DQN architecture
- [ ] Experiment with different CNN architectures
- [ ] Add learning rate scheduling

### Long-term
- [ ] Implement simple dynamics model
- [ ] Try JEPA-style prediction in latent space
- [ ] Build towards DreamerV3
- [ ] Compare model-free vs model-based approaches

---

## 📝 Notes & Observations

### Training Dynamics
- First 10 episodes: High exploration (epsilon near 1.0)
- Episodes 10-20: Epsilon decays rapidly
- After episode 20: Mostly exploitation (epsilon ~0.05)
- Best reward (1130) came during exploration phase

### Memory Usage Patterns
- ALE environment initialization: ~2-3GB
- Training loop: Gradual increase (memory fragmentation?)
- Peak usage: Just before OOM kill
- uint8 optimization: Helps but wasn't the main issue

### Code Quality
- Clean separation of concerns (model, buffer, training)
- Good logging practices
- TensorBoard integration
- Room for improvement: Config management, reproducibility

---

## 🎯 Success Criteria

### Phase 1 Complete When:
- [ ] Agent achieves consistent 1000+ average reward
- [ ] Training completes without OOM
- [ ] Results are reproducible across seeds
- [ ] Understand every line of code

### Phase 2 Complete When:
- [ ] Implemented all DQN improvements
- [ ] Can explain why each component matters
- [ ] Have intuition for hyperparameter tuning

### Phase 3 Complete When:
- [ ] Have working world model (even simple)
- [ ] Can predict next state in latent space
- [ ] Understand JEPA architecture

---

## 🔧 Commands Reference

### Training
```bash
# Submit job
sbatch run_slurm.sh

# Check status
squeue --me

# View logs
tail -f slurm_logs/slurm_<JOB_ID>.out
tail -f logs/training_*.log
```

### TensorBoard
```bash
# Launch
./launch_tensorboard.sh

# SSH tunnel (from local)
ssh -L 6006:localhost:6006 user@server

# Browser
http://localhost:6006
```

### Debugging
```bash
# Check GPU usage
nvidia-smi

# Check memory
free -h

# List runs
ls -lth runs/

# Find checkpoints
ls -lth checkpoints/
```

---

## 📞 Contact & Support

### For Cluster Issues
- Check HPC documentation
- Contact system administrators
- Use `sinfo` to check partition status

### For RL Questions
- Sutton & Barto textbook
- Stack Exchange: Artificial Intelligence
- Reddit: r/reinforcementlearning

---

**Last Updated**: 2026-07-14  
**Current Status**: Training with 64GB allocation, monitoring via TensorBoard  
**Next Review**: After current training run completes

---

*"The key to learning RL is understanding why things fail, not just why they work."*
