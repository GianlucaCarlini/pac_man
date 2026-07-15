#!/bin/bash
#SBATCH --job-name=pacman_dqn          # Job name
#SBATCH --account=cin_staff    # Account name (e.g., cin_staff)
#SBATCH --partition=boost_usr_prod # Partition (e.g., gpu, cpu, etc.)
#SBATCH --nodes=1                      # Number of nodes
#SBATCH --ntasks-per-node=1            # Number of tasks per node
#SBATCH --cpus-per-task=8              # Number of CPU cores per task
#SBATCH --gres=gpu:1                   # Number of GPUs (set to 0 for CPU-only)
#SBATCH --mem=64G                      # Total memory (RAM) - increased to avoid OOM
#SBATCH --qos=boost_qos_dbg                # Quality of Service (QoS)
#SBATCH --time=00:30:00                # Time limit (HH:MM:SS)
#SBATCH --output=slurm_logs/slurm_%j.out     # Standard output log (%j = job ID)
#SBATCH --error=slurm_logs/slurm_%j.err      # Error log (%j = job ID)

# Display job information
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start Time: $(date)"

# Activate virtual environment
echo "Activating virtual environment..."
source gym/bin/activate

# Set environment variables for better performance
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES

# Create directories if they don't exist
mkdir -p logs
mkdir -p checkpoints
mkdir -p runs
mkdir -p slurm_logs

# Run the training script with config
echo "Starting Pac-Man DQN training..."
echo "Config: configs/dqn_baseline.json"
echo "Run ID will be generated automatically"
echo ""

python train_from_config.py --config configs_yaml/dqn_baseline.yaml

# Capture exit code
EXIT_CODE=$?

echo "End Time: $(date)"
echo "Exit Code: $EXIT_CODE"

# Exit with the same code as the Python script
exit $EXIT_CODE
