#!/bin/bash

# TensorBoard launcher for remote server
# Usage: ./launch_tensorboard.sh

# Activate virtual environment
source gym/bin/activate

# Find the latest run directory
LATEST_RUN=$(ls -td runs/*/ 2>/dev/null | head -1)

if [ -z "$LATEST_RUN" ]; then
    echo "No runs found in runs/ directory"
    exit 1
fi

echo "Latest run: $LATEST_RUN"
echo ""
echo "Starting TensorBoard on port 6006..."
echo ""
echo "From your LOCAL machine, create SSH tunnel:"
echo "  ssh -L 6006:localhost:6006 your_username@$(hostname)"
echo ""
echo "Then open in browser:"
echo "  http://localhost:6006"
echo ""
echo "Press Ctrl+C to stop TensorBoard"
echo ""

# Start TensorBoard
tensorboard --logdir=$LATEST_RUN --host=localhost --port=6006
