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

def record_evaluation_episode(env_name, model, seed=42):
    # Usa lo stesso seed per garantire il determinismo
    env = gym.make(env_name)
    obs, info = env.reset(seed=seed)
    
    actions = []
    done = False
    
    while not done:
        # Seleziona l'azione in modo DETERMINISTICO (niente esplorazione random)
        action = model.get_action(obs, deterministic=True) 
        actions.append(int(action))
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
    env.close()
    return {"seed": seed, "actions": actions}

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

        state_stack = state_stack.detach().cpu()
        next_state_stack = next_state_stack.detach().cpu()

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
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # 1. Stack raw uint8 tensors on CPU
        # 2. Transfer uint8 to GPU (4x less PCIe bandwidth)
        states = torch.stack(states, dim=0).to(self.device, non_blocking=True)
        next_states = torch.stack(next_states, dim=0).to(self.device, non_blocking=True)

        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class EfficientRGBReplayBuffer:
    def __init__(
        self,
        max_size: int,
        frame_shape: tuple,
        stack_size: int = 4,
        device: str = "cpu",
    ):
        """
        Memory-Efficient Replay Buffer for RGB Frame Stacking.

        :param max_size: Max number of transitions to store.
        :param frame_shape: Tuple of (C, H, W), e.g., (3, 84, 84).
        :param stack_size: Number of RGB frames to stack (default 4).
        """
        self.max_size = max_size
        self.stack_size = stack_size
        self.device = torch.device(device)
        self.ptr = 0
        self.size = 0

        c, h, w = frame_shape
        self.c = c

        # Store single frames as uint8 in RAM (NOT GPU) to conserve memory
        self.frames = np.empty((self.max_size, c, h, w), dtype=np.uint8)
        self.actions = np.empty((self.max_size,), dtype=np.int64)
        self.rewards = np.empty((self.max_size,), dtype=np.float32)
        self.dones = np.empty((self.max_size,), dtype=np.bool_)

        self.bytes_per_experience = (
            self.frames[0].nbytes
            + self.actions[0].nbytes
            + self.rewards[0].nbytes
            + self.dones[0].nbytes
        )

    def get_memory_usage_mb(self):
        """Return current buffer memory usage in MB."""
        total_bytes = self.size * self.bytes_per_experience
        return total_bytes / (1024 * 1024)

    def log_memory_usage(self, logger=None):
        """Log buffer memory usage."""
        memory_mb = self.get_memory_usage_mb()
        msg = f"Efficient Replay Buffer: {self.size}/{self.max_size} experiences, {memory_mb:.2f} MB"
        if logger:
            logger.info(msg)
        else:
            print(msg)
        return memory_mb

    def push(self, frame: torch.Tensor, action: int, reward: float, done: bool):
        """
        Store a single incoming frame and metadata.
        :param frame: Tensor of shape (C, H, W) and dtype uint8.
        """
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()

        self.frames[self.ptr] = frame
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def _get_stack(self, idx: int) -> np.ndarray:
        """
        Constructs a stacked state of shape (stack_size * C, H, W) ending at index `idx`.
        Handles episode boundaries so frames don't leak across game resets.
        """
        frames_list = []
        for i in range(self.stack_size):
            cur_idx = (idx - i) % self.max_size

            # If we hit an episode boundary in previous frames, pad with the boundary frame
            if i > 0 and self.dones[(cur_idx) % self.max_size]:
                # Repeat the frame where the previous episode ended
                padding_frame = self.frames[(cur_idx + 1) % self.max_size]
                frames_list.extend([padding_frame] * (self.stack_size - i))
                break

            frames_list.append(self.frames[cur_idx])

        # Reverse so older frames come first in time order
        frames_list.reverse()
        # Concatenate along channel dimension -> (stack_size * C, H, W)
        return np.concatenate(frames_list, axis=0)

    def sample(self, batch_size: int):
        """
        Samples a mini-batch and returns PyTorch Tensors on target device normalized to float32 [0, 1].
        """
        # Ensure we don't sample indices where we don't have enough history
        low = self.stack_size - 1 if self.size < self.max_size else 0
        high = self.size - 1 if self.ptr == 0 else self.size - 2

        # Valid transition indices
        valid_indices = np.random.randint(low, high, size=batch_size)
        if self.size == self.max_size:
            # Shift relative to write pointer to handle circular buffer wrap-around safely
            valid_indices = (self.ptr + valid_indices) % self.max_size

        states, next_states = [], []
        for idx in valid_indices:
            states.append(self._get_stack(idx))
            next_states.append(self._get_stack((idx + 1) % self.max_size))

        # Convert to numpy arrays first, then upload to PyTorch Tensor / GPU
        states_t = torch.from_numpy(np.array(states)).to(self.device)
        next_states_t = torch.from_numpy(np.array(next_states)).to(self.device)
        actions_t = torch.from_numpy(self.actions[valid_indices]).to(
            self.device, dtype=torch.int64
        )
        rewards_t = torch.from_numpy(self.rewards[valid_indices]).to(
            self.device, dtype=torch.float32
        )
        dones_t = torch.from_numpy(self.dones[valid_indices]).to(
            self.device, dtype=torch.float32
        )

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self):
        return self.size
