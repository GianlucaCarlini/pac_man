#!/bin/bash

# TensorBoard launcher for remote server
# Usage: ./launch_tensorboard.sh [run_name]
#   If run_name is provided, loads that specific run
#   Otherwise, automatically finds the latest run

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
else
    # Find the latest run directory
    SELECTED_RUN=$(ls -td runs/*/ 2>/dev/null | head -1)
fi

if [ -z "$SELECTED_RUN" ]; then
    echo "No runs found in runs/ directory"
    echo ""
    echo "Run training first with:"
    echo "  python train.py --config configs/dqn_baseline.json"
    exit 1
fi

# Extract run ID from path
RUN_ID=$(basename "$SELECTED_RUN")

echo "=========================================="
echo "TensorBoard Launcher"
echo "=========================================="
echo "Run ID: $RUN_ID"
echo ""

# Check if config was saved
if [ -f "$SELECTED_RUN/config.json" ]; then
    echo "✓ Config found: $SELECTED_RUN/config.json"
    echo ""
    echo "Key parameters:"
    cat "$SELECTED_RUN/config.json" | grep -E '"name"|"learning_rate"|"batch_size"|"buffer_size"' | head -6
    echo ""
fi

echo "Starting TensorBoard on port $PORT..."
echo ""
echo "From your LOCAL machine, create SSH tunnel:"
echo "  ssh -L $PORT:localhost:$PORT your_username@$(hostname)"
echo ""
echo "Then open in browser:"
echo "  http://localhost:$PORT"
echo ""
echo "To view a different run:"
echo "  ./launch_tensorboard.sh <run_id>"
echo ""
echo "Available runs:"
ls -1 runs/ | head -10
echo ""
echo "Press Ctrl+C to stop TensorBoard"
echo "=========================================="
echo ""

# Start TensorBoard
tensorboard --logdir=$SELECTED_RUN --host=localhost --port=$PORT
