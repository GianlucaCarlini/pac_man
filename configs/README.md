# Configuration Files

This directory contains JSON configuration files for experiments.

## Usage

```bash
# Train with a specific config
python train.py --config configs/dqn_baseline.json

# Train with a different config
python train.py --config configs/dqn_double.json
```

## Configuration Structure

### `experiment`
- `name`: Experiment identifier (used in run ID)
- `seed`: Random seed for reproducibility
- `device`: "cuda" or "cpu"

### `environment`
- `env_name`: Gymnasium environment name
- `frameskip`: Number of frames to skip
- `repeat_action_probability`: Probability of repeating action
- `frame_size`: Output frame size (square)
- `frame_stack`: Number of frames to stack

### `model`
- `embed_dim`: Base embedding dimension
- `channel_multipliers`: Conv layer channel multipliers
- `kernel_size`: Convolution kernel size

### `training`
- `num_episodes`: Total training episodes
- `batch_size`: Mini-batch size
- `min_experiences`: Min samples before training
- `buffer_size`: Replay buffer capacity
- `gamma`: Discount factor
- `epsilon_start`: Initial exploration rate
- `epsilon_decay`: Exploration decay per episode
- `epsilon_min`: Minimum exploration rate
- `learning_rate`: Adam learning rate
- `scheduler.type`: "cosine" or null
- `scheduler.t_max_multiplier`: Multiplier for T_max
- `scheduler.eta_min`: Minimum learning rate
- `gradient_clip`: Gradient clipping threshold
- `loss_clip`: Loss value clipping threshold
- `huber_delta`: Huber loss delta parameter
- `target_update_tau`: Soft update coefficient
- `log_interval`: Log every N steps

### `paths`
- `log_dir`: Training logs directory
- `checkpoint_dir`: Model checkpoints directory
- `runs_dir`: TensorBoard logs directory
- `slurm_logs_dir`: SLURM output logs directory

## Output Structure

When you run training, outputs are organized by run ID:

```
runs/
└── dqn_baseline_20260714_151336/
    ├── config.json          # Copy of config used
    └── events.out.tfevents.*

logs/
└── dqn_baseline_20260714_151336/
    ├── training.log         # Training log
    └── metrics.json         # All metrics

checkpoints/
└── dqn_baseline_20260714_151336/
    ├── checkpoint_final.pt  # Final model
    └── checkpoint_best.pt   # Best model
```

## Creating New Configs

1. Copy an existing config:
   ```bash
   cp configs/dqn_baseline.json configs/dqn_experiment2.json
   ```

2. Modify parameters in the new file

3. Run training:
   ```bash
   python train.py --config configs/dqn_experiment2.json
   ```

## Tips

- **Keep configs small**: Only override parameters you want to change
- **Use meaningful names**: `dqn_lr0.001.json`, `dqn_buffer16k.json`
- **Track experiments**: Each run gets a unique timestamp ID
- **Reproducibility**: Config is automatically saved with each run
