# SLURM Job Submission Guide

## Quick Start

### 1. Edit the SLURM script
Open `run_slurm.sh` and update these fields:

```bash
#SBATCH --account=YOUR_ACCOUNT_HERE      # e.g., cin_staff, gcarlini
#SBATCH --partition=YOUR_PARTITION_HERE  # e.g., gpu, cpu, a100, v100
#SBATCH --cpus-per-task=8                # Adjust based on availability
#SBATCH --gres=gpu:1                     # Set to 0 for CPU-only training
#SBATCH --mem=16G                        # Adjust based on your needs
#SBATCH --time=24:00:00                  # Adjust based on queue limits
```

### 2. Submit the job
```bash
sbatch run_slurm.sh
```

### 3. Monitor the job
```bash
# Check job status
squeue -u $USER

# Check specific job
squeue -j <JOB_ID>

# Cancel job
scancel <JOB_ID>
```

---

## Script Parameters Explained

### SLURM Directives

| Parameter | Description | Example Values |
|-----------|-------------|----------------|
| `--job-name` | Job identifier in queue | `pacman_dqn` |
| `--account` | Billing account | `cin_staff`, `gcarlini` |
| `--partition` | Queue/partition | `gpu`, `cpu`, `a100`, `v100` |
| `--nodes` | Number of compute nodes | `1` |
| `--cpus-per-task` | CPU cores | `4`, `8`, `16` |
| `--gres=gpu` | GPU resources | `gpu:1`, `gpu:2`, `gpu:a100:1` |
| `--mem` | System memory | `8G`, `16G`, `32G` |
| `--time` | Maximum runtime | `1:00:00`, `24:00:00`, `72:00:00` |

### Python Training Parameters

You can modify these in the script:

```bash
--num_episodes=100          # Total training episodes
--batch_size=32             # Mini-batch size
--min_experiences=256       # Min samples before training starts
--epsilon_start=1.0         # Initial exploration rate
--epsilon_decay=0.995       # Exploration decay per episode
--epsilon_min=0.05          # Minimum exploration rate
--learning_rate=0.0001      # Adam learning rate
--gamma=0.99                # Discount factor
--buffer_size=100000        # Replay buffer capacity
--checkpoint_interval=10    # Save checkpoint every N episodes
```

---

## Output Files

After submission, you'll get:

### 1. SLURM Logs
- `logs/slurm_<JOB_ID>.out` - Standard output
- `logs/slurm_<JOB_ID>.err` - Error output

### 2. Training Logs
- `logs/training_<TIMESTAMP>.log` - Detailed training log

### 3. TensorBoard Logs
- `runs/<TIMESTAMP>/` - TensorBoard events

### 4. Checkpoints
- `checkpoints/checkpoint_best_<TIMESTAMP>.pt` - Best model
- `checkpoints/checkpoint_final_<TIMESTAMP>.pt` - Final model

---

## Monitoring Training

### View SLURM output in real-time
```bash
tail -f logs/slurm_<JOB_ID>.out
```

### View training logs
```bash
tail -f logs/training_*.log
```

### Launch TensorBoard (on login node or with port forwarding)
```bash
tensorboard --logdir=runs --host=0.0.0.0 --port=6006
```

Then access via browser: `http://<node>:6006`

---

## Common SLURM Commands

```bash
# Check all your jobs
squeue -u $USER

# Check pending jobs
squeue -t PD -u $USER

# Check running jobs
squeue -t R -u $USER

# Get job details
scontrol show job <JOB_ID>

# Cancel your job
scancel <JOB_ID>

# Cancel all your jobs
scancel -u $USER

# Check queue status
sinfo

# Check GPU usage
squeue -t R --format="%.10i %.9P %.20j %.8T %.10M %.6D %.20S %C %G"
```

---

## Resource Recommendations

### For DQN Training (Pac-Man)

**Minimum (CPU-only):**
```bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=12:00:00
```

**Recommended (GPU):**
```bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
```

**For longer training runs:**
```bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=72:00:00
```

---

## Troubleshooting

### Job stuck in PENDING
- Check resource availability: `sinfo`
- Your job might need specific resources (GPU type, memory)
- Try a different partition

### Job fails immediately
- Check `logs/slurm_<JOB_ID>.err` for errors
- Verify virtual environment path is correct
- Ensure all dependencies are installed

### Out of memory
- Increase `--mem` in SLURM script
- Reduce `--batch_size` in Python parameters
- Reduce `--buffer_size` in Python parameters

### GPU not found
- Verify `--gres=gpu:1` is set
- Check if partition has GPUs: `sinfo -p gpu`
- Verify CUDA is available in the job

---

## Example: Submit Multiple Jobs with Different Seeds

Create a submission script:

```bash
#!/bin/bash
for seed in 42 123 456; do
    sbatch --export=SEED=$seed run_slurm.sh
done
```

Then modify `run_slurm.sh` to use `$SEED` environment variable.

---

## Tips for Efficient Training

1. **Start small**: Test with `--num_episodes=10` first
2. **Use checkpoints**: Resume from checkpoints if job times out
3. **Monitor GPU usage**: Ensure GPU is being utilized
4. **Adjust batch size**: Larger batches = faster training but more memory
5. **Use TensorBoard**: Track metrics in real-time

---

## Resuming from Checkpoint

If your job times out, you can resume training. Modify `pac_man.py` to load from checkpoint:

```python
# Add this to your training function
checkpoint = torch.load('checkpoints/checkpoint_final_<TIMESTAMP>.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_episode = len(checkpoint['episode_rewards'])
epsilon = checkpoint['epsilon']
```

---

## Contact/Support

For cluster-specific issues:
- Check your institution's HPC documentation
- Contact system administrators
- Check available partitions: `sinfo -a`
