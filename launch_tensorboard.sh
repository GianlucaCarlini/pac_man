#!/bin/bash

# TensorBoard launcher for remote server
# Usage: ./launch_tensorboard.sh [run_name]
#   If run_name is provided, loads that specific run
#   Otherwise, automatically loads ALL runs in runs/

# Activate virtual environment
source gym/bin/activate

PORT=6007

# Check if user specified a run
if [ -n "$1" ]; then
    # User specified a run name
    SELECTED_RUN="runs/$1"
    if [ ! -d "$SELECTED_RUN" ]; then
        echo "Error: Run '$SELECTED_RUN' not found"
        echo ""
        echo "Available runs:"
        ls -1 runs/
        exit 1
    fi
    LOGDIR="$SELECTED_RUN"
    RUN_ID="$1"
else
    # Load all runs in runs/ directory
    LOGDIR="runs"
    RUN_ID="all runs"
fi

if [ ! -d "$LOGDIR" ] || [ -z "$(ls -A $LOGDIR 2>/dev/null)" ]; then
    echo "No runs found in runs/ directory"
    echo ""
    echo "Run training first with:"
    echo "  python train.py --config configs/dqn_baseline.json"
    exit 1
fi

echo "=========================================="
echo "TensorBoard Launcher"
echo "=========================================="
echo "Loading: $RUN_ID"
echo "Log directory: $LOGDIR"
echo ""

# Show available runs
echo "Available runs:"
ls -1 runs/ | head -10
echo ""

echo "Starting TensorBoard on port $PORT..."
echo ""
echo "From your LOCAL machine, create SSH tunnel:"
echo "  ssh -L $PORT:localhost:$PORT your_username@$(hostname)"
echo ""
echo "Then open in browser:"
echo "  http://localhost:$PORT"
echo ""
echo "To view a specific run only:"
echo "  ./launch_tensorboard.sh <run_id>"
echo ""
echo "Press Ctrl+C to stop TensorBoard"
echo "=========================================="
echo ""

# Start TensorBoard
tensorboard --logdir=$LOGDIR --host=localhost --port=$PORT
