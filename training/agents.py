"""
DQN Agent implementation for Pac-Man training.
"""

import torch
import numpy as np
import logging
import json
import os
from torch.utils.tensorboard import SummaryWriter
from utils import pre_process_frame
import copy
import ale_py
import gymnasium as gym

gym.register_envs(ale_py)


class DQAgent:
    """
    Deep Q-Learning Agent for training on Atari environments.

    Encapsulates the training loop, experience collection, and model updates.
    """

    def __init__(
        self,
        env,
        replay_buffer,
        model,
        optimizer,
        device,
        scheduler,
        log_dir,
        checkpoint_dir,
        run_dir,
        num_episodes,
        batch_size,
        min_experiences,
        epsilon_start,
        epsilon_decay,
        epsilon_min,
        gamma,
        gradient_clip,
        loss_clip,
        huber_delta,
        target_update_tau,
        log_interval,
        frame_size,
        frame_stack,
    ):
        self.env = env
        self.replay_buffer = replay_buffer
        self.num_actions = env.action_space.n
        self.device = device
        self.model = model(num_actions=self.num_actions).to(self.device)

        self.optimizer = optimizer(self.model.parameters())
        self.scheduler = scheduler(self.optimizer)

        # Create directories for logs and checkpoints
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.run_dir = run_dir

        self.num_episodes = num_episodes
        self.batch_size = batch_size
        self.min_experiences = min_experiences
        self.epsilon = epsilon_start
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.gamma = gamma
        self.gradient_clip = gradient_clip
        self.loss_clip = loss_clip
        self.huber_delta = huber_delta
        self.target_update_tau = target_update_tau
        self.log_interval = log_interval
        self.frame_size = frame_size
        self.frame_stack = frame_stack

        self.target_model = copy.deepcopy(self.model).to(self.device)
        # 2. Freeze its gradients (target networks shouldn't calculate gradients!)
        for param in self.target_model.parameters():
            param.requires_grad = False

        # 3. Set to evaluation mode
        self.target_model.eval()

        # Setup logging
        log_file = os.path.join(self.log_dir, f"training.log")

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )
        self.logger = logging.getLogger(__name__)

        # Setup TensorBoard writer
        self.writer = SummaryWriter(log_dir=self.run_dir)
        self._write_hparams()

        # Metrics tracking
        self.losses = []
        self.episode_rewards = []
        self.epsilons = []
        self.best_reward = float("-inf")

    def _write_hparams(self):
        """Write hyperparameters to TensorBoard."""
        hparams = {
            "batch_size": self.batch_size,
            "min_experiences": self.min_experiences,
            "epsilon_start": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "lr": self.optimizer.param_groups[0]["lr"],
            "embed_dim": self.model.embed_dim,
            "frame_size": self.frame_size,
            "buffer_size": self.replay_buffer.max_size,
        }
        self.writer.add_hparams(hparams, {})

    def train(self):
        """
        Main training loop.

        Returns:
            dict: Training metrics including rewards, losses, and epsilons.
        """
        self.logger.info(f"Starting training for {self.num_episodes} episodes")
        self.logger.info(f"Logging to: {self.log_dir}")
        self.logger.info(f"TensorBoard logs: {self.run_dir}")

        # Log expected buffer memory usage
        self._log_buffer_memory()

        for episode in range(self.num_episodes):
            self._run_episode(episode)

        # Save checkpoints and metrics
        self._save_final_checkpoint()
        self._save_metrics()

        # Print summary
        self._print_summary()

        # Final TensorBoard summary
        self._write_final_summary()

        self.writer.close()

        return {
            "episode_rewards": self.episode_rewards,
            "losses": self.losses,
            "epsilons": self.epsilons,
            "best_reward": self.best_reward,
        }

    def _log_buffer_memory(self):
        """Log expected replay buffer memory usage."""
        buffer_size = self.replay_buffer.max_size
        bytes_per_frame = self.frame_size * self.frame_size
        bytes_per_stack = bytes_per_frame * self.frame_stack
        expected_buffer_mb = (buffer_size * bytes_per_stack * 2) / (1024 * 1024)
        self.logger.info(
            f"Expected buffer memory: {expected_buffer_mb:.2f} MB "
            f"(buffer_size={buffer_size}, frame_size={self.frame_size}, stack={self.frame_stack})"
        )

    def _run_episode(self, episode):
        """Run a single training episode."""
        state, _ = self.env.reset()
        done = False

        state = pre_process_frame(
            state,
            out_x=self.frame_size,
            out_y=self.frame_size,
            normalize=False,
        )

        state_stack = torch.stack(
            [state] * self.frame_stack,
            dim=0,
        ).to(torch.uint8)

        episode_reward = 0
        self.logger.info(f"Episode {episode + 1}/{self.num_episodes}")

        while not done:
            state_stack, done, reward = self._step(state_stack)
            episode_reward += reward

        self.episode_rewards.append(episode_reward)
        self.epsilons.append(self.epsilon)

        self.logger.info(
            f"Episode {episode + 1} finished with reward: {episode_reward}, "
            f"epsilon: {self.epsilon:.4f}"
        )

        # Log to TensorBoard
        self.writer.add_scalar("Reward/episode", episode_reward, episode + 1)
        self.writer.add_scalar("Epsilon/value", self.epsilon, episode + 1)

        if len(self.losses) > 0:
            avg_loss = np.mean(self.losses[-100:])
            self.logger.info(f"  Average loss (last 100 steps): {avg_loss:.4f}")
            self.writer.add_scalar("Loss/avg_episode", avg_loss, episode + 1)

        # Save best model
        if episode_reward > self.best_reward:
            self.best_reward = episode_reward
            self.logger.info(f"  New best reward: {self.best_reward}")
            self.writer.add_scalar("Reward/best_so_far", self.best_reward, episode + 1)

    def _step(self, state_stack):
        """Execute a single training step."""
        network_input = state_stack.unsqueeze(0).to(self.device)
        network_input = network_input.float() / 255.0

        # Epsilon-greedy action selection
        if np.random.rand() < self.epsilon:
            action = self.env.action_space.sample()
        else:
            action = self.model(network_input).argmax().item()

        # Environment step
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated

        next_state = pre_process_frame(
            next_state,
            out_x=self.frame_size,
            out_y=self.frame_size,
            normalize=False,
        )

        next_state_stack = torch.cat(
            [state_stack[1:], next_state.unsqueeze(0)], dim=0
        ).to(torch.uint8)

        # Store in replay buffer
        self.replay_buffer.add(
            (
                state_stack,
                action,
                reward,
                next_state_stack,
                done,
            )
        )

        # Log memory usage periodically
        if (
            len(self.replay_buffer) % 1000 == 0
            and len(self.replay_buffer) > 0
            and not len(self.replay_buffer) == self.replay_buffer.max_size
        ):
            self.replay_buffer.log_memory_usage(self.logger)

        # Train if enough experiences
        if len(self.replay_buffer) >= self.min_experiences:
            self._train_step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return next_state_stack, done, reward

    def _train_step(self):
        """Perform a single training update."""
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        # Compute current Q values
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q values
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

        # Compute Huber loss
        loss = torch.nn.functional.huber_loss(
            current_q_values, target_q_values, delta=self.huber_delta
        )

        # Clip loss value
        loss_value = loss.item()
        loss_value = np.clip(loss_value, 0.0, self.loss_clip)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=self.gradient_clip
        )

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        self.losses.append(loss_value)

        # Soft update of target network
        self._soft_update_target_network()

        # Log metrics
        self._log_training_metrics(loss_value)

    def _soft_update_target_network(self):
        """Soft update of target network parameters using EMA."""
        with torch.no_grad():
            for target_param, param in zip(
                self.target_model.parameters(), self.model.parameters()
            ):
                target_param.data.copy_(
                    (1 - self.target_update_tau) * target_param.data
                    + self.target_update_tau * param.data
                )

    def _log_training_metrics(self, loss_value):
        """Log training metrics to TensorBoard."""
        total_steps = len(self.losses)
        if total_steps % self.log_interval == 0:
            self.writer.add_scalar("Loss/step", loss_value, total_steps)
            self.writer.add_scalar(
                "Loss/avg_100", np.mean(self.losses[-100:]), total_steps
            )

            # Track gradient norms
            total_grad_norm = 0
            for param in self.model.parameters():
                if param.grad is not None:
                    total_grad_norm += param.grad.data.norm(2).item()
            self.writer.add_scalar("Gradients/total_norm", total_grad_norm, total_steps)

            # Track learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.writer.add_scalar("Training/learning_rate", current_lr, total_steps)

    def _save_final_checkpoint(self):
        """Save final and best model checkpoints."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "episode_rewards": self.episode_rewards,
            "losses": self.losses,
            "epsilons": self.epsilons,
            "best_reward": self.best_reward,
            "num_episodes": self.num_episodes,
            "epsilon": self.epsilon,
        }

        # Save final checkpoint
        final_checkpoint_path = os.path.join(
            self.checkpoint_dir, f"checkpoint_final.pt"
        )
        torch.save(checkpoint, final_checkpoint_path)
        self.logger.info(f"Final checkpoint saved to {final_checkpoint_path}")

        # Save best model separately
        best_checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_best.pt")
        torch.save(checkpoint, best_checkpoint_path)
        self.logger.info(f"Best model checkpoint saved to {best_checkpoint_path}")

    def _save_metrics(self):
        """Save training metrics to JSON."""
        metrics = {
            "episode_rewards": self.episode_rewards,
            "losses": self.losses,
            "epsilons": self.epsilons,
            "best_reward": self.best_reward,
        }
        metrics_path = os.path.join(self.log_dir, f"metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        self.logger.info(f"Metrics saved to {metrics_path}")

    def _print_summary(self):
        """Print training summary to logs."""
        self.logger.info("=" * 50)
        self.logger.info("TRAINING SUMMARY")
        self.logger.info(f"  Total episodes: {self.num_episodes}")
        self.logger.info(f"  Best reward: {self.best_reward}")
        self.logger.info(f"  Final epsilon: {self.epsilon:.4f}")
        self.logger.info(
            f"  Average reward (last 10 episodes): {np.mean(self.episode_rewards[-10:]):.2f}"
        )
        self.logger.info(
            f"  Average loss (last 100 steps): {np.mean(self.losses[-100:]):.4f}"
        )
        self.logger.info("=" * 50)

    def _write_final_summary(self):
        """Write final summary to TensorBoard."""
        self.writer.add_scalar(
            "Reward/final_avg_10",
            np.mean(self.episode_rewards[-10:]),
            self.num_episodes,
        )
        self.writer.add_scalar(
            "Loss/final_avg_100", np.mean(self.losses[-100:]), self.num_episodes
        )
        self.writer.add_scalar("Reward/best", self.best_reward, self.num_episodes)
