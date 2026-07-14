import numpy as np
import cv2
import torch
import random
from collections import deque


def pre_process_frame(
    frame,
    y_crop: list = [0, 172],
    x_crop: list = None,
    out_x: int = 84,
    out_y: int = 84,
):
    """
    converts raw atari RGB frame to grayscale and resizes it to 84x84
    """
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    if y_crop is not None:
        frame = frame[y_crop[0] : y_crop[1], :]

    if x_crop is not None:
        frame = frame[:, x_crop[0] : x_crop[1]]

    resized = cv2.resize(frame, (out_x, out_y))

    normalized = resized / 255.0
    return torch.tensor(normalized, dtype=torch.float32)


class ReplayBuffer:
    def __init__(self, max_size, device="cpu"):
        self.buffer = deque(maxlen=max_size)
        self.device = device

    def add(self, experience):
        self.buffer.append(experience)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(
            self.device
        )
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)
