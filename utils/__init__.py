import numpy as np
import cv2
import torch
import random
from collections import deque
import os


def get_next_run_number(base_dir):
    """
    Get the next run number for a given experiment directory.

    Args:
        base_dir: Base directory path (e.g., 'logs/dqn_baseline')

    Returns:
        int: Next run number (starts from 1)
    """
    os.makedirs(base_dir, exist_ok=True)
    existing_runs = [d for d in os.listdir(base_dir) if d.startswith("run-")]
    if not existing_runs:
        return 1
    numbers = []
    for d in existing_runs:
        try:
            numbers.append(int(d.split("-")[1]))
        except (ValueError, IndexError):
            continue
    return max(numbers) + 1 if numbers else 1


def pre_process_frame(
    frame,
    y_crop: list = [0, 172],
    x_crop: list = None,
    out_x: int = 84,
    out_y: int = 84,
    normalize: bool = False,
):
    """
    Converts raw Atari RGB frame to grayscale and resizes it.

    Args:
        frame: Raw RGB frame from environment
        y_crop: Vertical crop range [start, end]
        x_crop: Horizontal crop range [start, end]
        out_x: Output width
        out_y: Output height
        normalize: If True, divide by 255 to get [0,1] float32.
                   If False, keep as uint8 [0,255] for memory efficiency.

    Returns:
        torch.tensor: Processed frame (uint8 or float32 depending on normalize)
    """
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    if y_crop is not None:
        frame = frame[y_crop[0] : y_crop[1], :]

    if x_crop is not None:
        frame = frame[:, x_crop[0] : x_crop[1]]

    resized = cv2.resize(frame, (out_x, out_y))

    if normalize:
        # Convert to float32 [0, 1] - use this only when feeding to model
        normalized = resized / 255.0
        return torch.tensor(normalized, dtype=torch.float32)
    else:
        # Keep as uint8 [0, 255] - use this for buffer storage (4x memory savings!)
        return torch.tensor(resized, dtype=torch.uint8)


class ReplayBuffer:
    def __init__(self, max_size, device="cpu"):
        self.buffer = deque(maxlen=max_size)
        self.device = device
        self.cpu_device = torch.device("cpu")
        self.max_size = max_size
        # Track memory usage
        self.bytes_per_experience = None

    def add(self, experience):
        """
        Store experience with uint8 on CPU for memory efficiency.
        Expects states to already be uint8 [0-255] tensors.
        """
        state_stack, action, reward, next_state_stack, done = experience

        state_stack = state_stack.detach().cpu().clone()
        next_state_stack = next_state_stack.detach().cpu().clone()

        # Calculate memory per experience (only once)
        if self.bytes_per_experience is None:
            self.bytes_per_experience = state_stack.nbytes + next_state_stack.nbytes

        self.buffer.append((state_stack, action, reward, next_state_stack, done))

    def get_memory_usage_mb(self):
        """Return current buffer memory usage in MB."""
        if len(self.buffer) == 0 or self.bytes_per_experience is None:
            return 0.0
        total_bytes = len(self.buffer) * self.bytes_per_experience
        return total_bytes / (1024 * 1024)

    def log_memory_usage(self, logger=None):
        """Log buffer memory usage."""
        memory_mb = self.get_memory_usage_mb()
        msg = f"Replay Buffer: {len(self.buffer)}/{self.max_size} experiences, {memory_mb:.2f} MB"
        if logger:
            logger.info(msg)
        else:
            print(msg)
        return memory_mb

    def sample(self, batch_size):
        """
        Sample batch and convert uint8 [0-255] to float32 [0-1] on the fly.
        Only the sampled batch is converted and moved to GPU.
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.stack(states, dim=0).to(dtype=torch.float32) / 255.0
        actions = torch.tensor(actions, dtype=torch.int64)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.stack(next_states, dim=0).to(dtype=torch.float32) / 255.0
        dones = torch.tensor(dones, dtype=torch.float32)

        # Move to GPU only when needed
        return (
            states.to(self.device),
            actions.to(self.device),
            rewards.to(self.device),
            next_states.to(self.device),
            dones.to(self.device),
        )

    def __len__(self):
        return len(self.buffer)
