"""
DQN Agent implementation for Pac-Man training.
"""

from cmath import tau
import collections
from pyexpat import model

import torch
import numpy as np
import logging
import json
import os
from torch.utils.tensorboard import SummaryWriter
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
import copy
import ale_py
from torch.utils.tensorboard.summary import hparams
import gymnasium as gym
from modules.blocks import RandomShiftsAug
from gymnasium.wrappers import AtariPreprocessing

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
        loss,
        optimizer,
        device,
        log_dir,
        checkpoint_dir,
        run_dir,
        num_episodes,
        batch_size,
        min_experiences,
        epsilon_start,
        epsilon_min,
        gamma,
        target_update_tau,
        log_interval,
        frame_size,
        frame_stack,
        epsilon_decay=None,
        classes=None,
        clip_reward=True,
        scheduler=None,
        loss_clip=None,
        gradient_clip=None,
        load_checkpoint_path=None,
    ):

        self.env_name = env.spec.id

        env = AtariPreprocessing(
            env,
            frame_skip=4,
            grayscale_obs=False,
            scale_obs=False,
            screen_size=128,
            grayscale_newaxis=False,
            terminal_on_life_loss=True,
        )
        self.env = env
        self.replay_buffer = replay_buffer
        self.device = device
        self.classes = classes
        self.num_actions = env.action_space.n
        self.model = model(num_actions=self.num_actions).to(self.device)
        self.loss = loss.to(self.device)

        self.optimizer = optimizer(self.model.parameters())
        self.scheduler = scheduler(self.optimizer) if scheduler else None

        # Create directories for logs and checkpoints
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.run_dir = run_dir

        self.num_episodes = num_episodes
        self.batch_size = batch_size
        self.min_experiences = min_experiences
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.gamma = gamma
        self.gradient_clip = gradient_clip
        self.loss_clip = loss_clip
        self.target_update_tau = target_update_tau
        self.log_interval = log_interval
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.clip_reward = clip_reward

        self.aug = RandomShiftsAug(pad=8)  # Data augmentation for stability

        if epsilon_decay is not None:
            self.epsilon_decay = epsilon_decay
        else:
            self.epsilon_decay = (1.0 - self.epsilon_min) / self.min_experiences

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

        self._calculate_model_parameters()

        if load_checkpoint_path is not None:
            self.load_checkpoint(load_checkpoint_path)

        self.target_model = AveragedModel(
            self.model, multi_avg_fn=get_ema_multi_avg_fn(decay=self.target_update_tau)
        ).to(self.device)

        self.target_model.update_parameters(self.model)

        # 2. Freeze its gradients (target networks shouldn't calculate gradients!)
        for param in self.target_model.parameters():
            param.requires_grad = False

        # 3. Set to evaluation mode
        self.target_model.eval()

    def _write_hparams(self):
        """Write hyperparameters directly to the run's main log directory."""
        hparam_dict = {
            "batch_size": self.batch_size,
            "min_experiences": self.min_experiences,
            "epsilon_start": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "lr": self.optimizer.param_groups[0]["lr"],
            "embed_dim": self.model.embed_dim,
            "frame_size": self.frame_size,
            "buffer_size": self.replay_buffer.max_size,
        }

        # Pass your hparams and an empty metrics dict
        metric_dict = {"Reward/episode": 0.0}
        exp, ssi, sei = hparams(hparam_dict, metric_dict)

        # Write them directly to the main file writer
        self.writer.file_writer.add_summary(exp)
        self.writer.file_writer.add_summary(ssi)
        self.writer.file_writer.add_summary(sei)

    def _make_eval_env(self):
        env = gym.make(self.env_name, frameskip=1, repeat_action_probability=0.)
        return AtariPreprocessing(
            env,
            frame_skip=4,
            grayscale_obs=False,
            scale_obs=False,
            screen_size=128,
            grayscale_newaxis=False,
            terminal_on_life_loss=True,
        )

    def record_evaluation(self, episode_num, seed=42, save_dir="./eval_replays"):
        eval_env = self._make_eval_env()
        state, info = eval_env.reset(seed=seed)

        if self.env_name.split("/")[-1] == "Breakout-v5":
            # For Breakout, we need to press the FIRE button to start the game
            state, reward, terminated, truncated, info = eval_env.step(1)  # FIRE action
            if terminated or truncated:
                state, info = eval_env.reset(seed=seed)

        num_channels = state.shape[2]  # Assuming state shape is (H, W, C)
        
        # Buffer manuale locale per ricostruire lo stack di 4 frame
        state_tensor = torch.from_numpy(state).to(torch.uint8).permute(2, 0, 1)
        state_stack = state_tensor.repeat(self.frame_stack, 1, 1)

        target_dir = os.path.join(self.run_dir, save_dir, self.env_name.split("/")[-1])
        os.makedirs(target_dir, exist_ok=True)
        
        actions = []
        done = False
        total_reward = 0
        
        while not done:

            # select the action deterministically for evaluation
            action = self._choose_action(state_stack, epsilon=0.0)
            actions.append(int(action))
            
            next_state, reward, terminated, truncated, info = eval_env.step(action)
            total_reward += reward
            done = terminated or truncated

            next_state = torch.from_numpy(next_state).to(torch.uint8).permute(2, 0, 1)

            # Update the state stack
            state_stack = torch.cat([state_stack[num_channels:], next_state], dim=0)
            
        eval_env.close()
        
        # Salvataggio del payload JSON
        payload = {
            "episode": episode_num,
            "seed": seed,
            "reward": float(total_reward),
            "actions": actions
        }
        
        with open(f"{target_dir}/eval_episode_{episode_num}.json", "w") as f:
            json.dump(payload, f)
            
        print(f"[Eval @ Step {episode_num}] Episode completed | Reward: {total_reward} | Actions recorded: {len(actions)}")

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

    def _clip_reward(self, reward):
        """Clip rewards to the range [-1, 1]."""
        return np.clip(reward, -1.0, 1.0)

    # TODO: I modified this so many times that it is now just horrible.
    # need to do a serious refactor
    def _choose_action(self, state_stack, epsilon, preproc=True):
        """Choose an action using epsilon-greedy strategy."""
        if np.random.rand() < epsilon:
            return self.env.action_space.sample()
        else:
            with torch.no_grad():
                if preproc:
                    state_tensor = state_stack.unsqueeze(0).to(self.device)
                else:
                    state_tensor = state_stack

                logits = self.model(state_tensor)
                if self.classes is not None:
                    probs = torch.softmax(logits, dim=-1)

                    expected_q_values = torch.sum(probs * self.loss.bin_centers, dim=-1)
                    action = torch.argmax(expected_q_values, dim=-1)
                    if preproc:
                        action = action.item()
                else:
                    action = torch.argmax(logits, dim=-1)

                    if preproc:
                        action = action.item()

            return action

    def _run_episode(self, episode):
        """Run a single training episode."""
        state, _ = self.env.reset()
        done = False

        if self.env_name.split("/")[-1] == "Breakout-v5":
            # For Breakout, we need to press the FIRE button to start the game
            state, reward, terminated, truncated, info = self.env.step(1)  # FIRE action
            if terminated or truncated:
                state, _ = self.env.reset()

        # 2. Convert to PyTorch tensor uint8
        state_tensor = torch.from_numpy(state).to(torch.uint8)

        # 3. Permute to PyTorch channel-first format: (3, H, W)
        state_tensor = state_tensor.permute(2, 0, 1)

        # 4. Initialize stack by repeating the first frame along dim=0
        # Resulting shape: (12, H, W) where 12 = 4 frames * 3 RGB channels
        state_stack = state_tensor.repeat(self.frame_stack, 1, 1)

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

        # every 10 episodes, run a record_evaluation to save a replay of the agent's performance
        if (episode + 1) % 10 == 0:
            self.record_evaluation(episode + 1, seed=42, save_dir="./eval_replays")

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
            self._save_final_checkpoint()  # Save best model checkpoint

    def _step(self, state_stack):
        """Execute a single training step."""

        # Epsilon-greedy action selection
        action = self._choose_action(state_stack, self.epsilon)
        # Environment step
        next_state, reward, terminated, truncated, _ = self.env.step(action)

        # 3. Convert to tensor & permute to channel-first (3, H, W)
        next_state = torch.from_numpy(next_state).to(torch.uint8).permute(2, 0, 1)

        next_state_stack = torch.cat([state_stack[3:], next_state], dim=0)

        if self.clip_reward:
            clipped_reward = self._clip_reward(reward)
        else:
            clipped_reward = reward

        done = terminated or truncated

        # Store in replay buffer
        self.replay_buffer.add(
            (
                state_stack,
                action,
                clipped_reward,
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

        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        # i will return the unclipped reward here so that the training loop can log
        # the actual reward received, while the clipped reward is used for training.
        # This allows for better monitoring of the agent's performance without
        # affecting the learning process.

        return next_state_stack, done, reward

    def _train_step(self):
        """Perform a single training update."""

        # TODO: rewrite the train_step to use the new loss function and handle the classes parameter correctly.
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states = self.aug(states)
        next_states = self.aug(next_states)

        actions = actions.view(-1, 1)
        dones = dones.view(-1)
        rewards = rewards.view(-1)

        if self.classes is None:
            # Compute current Q values
            current_q_values = self.model(states).gather(1, actions).squeeze(1)

            # Compute target Q values
            with torch.no_grad():
                next_action = self._choose_action(
                    next_states, epsilon=0.0, preproc=False
                )
                next_q_values = (
                    self.target_model(next_states)
                    .gather(1, next_action.view(-1, 1))
                    .squeeze(1)
                )
                target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

            loss = self.loss(current_q_values, target_q_values)

        else:
            all_logits = self.model(
                states
            )  # shape: (batch_size, num_actions, num_classes)

            action_indices = actions.unsqueeze(-1).expand(
                -1, -1, self.classes
            )  # shape: (batch_size, 1, num_classes)

            selected_logits = all_logits.gather(1, action_indices).squeeze(
                1
            )  # shape: (batch_size, num_classes)

            with torch.no_grad():
                next_actions = self._choose_action(
                    next_states, epsilon=0.0, preproc=False
                )

                next_logits = self.target_model(
                    next_states
                )  # shape: (batch_size, num_actions, num_classes)

                next_probs = torch.softmax(
                    next_logits, dim=-1
                )  # shape: (batch_size, num_actions, num_classes)

                expected_next_q_values = torch.sum(
                    next_probs * self.loss.bin_centers, dim=-1
                )  # shape: (batch_size, num_actions)

                target_q_values = expected_next_q_values.gather(
                    1, next_actions.view(-1, 1)
                ).squeeze(
                    1
                )  # shape: (batch_size)

                target_q_values = rewards + (
                    self.gamma * target_q_values * (1 - dones)
                )  # shape: (batch_size)

            loss = self.loss(selected_logits, target_q_values)

        # Clip loss value
        loss_value = loss.item()
        if self.loss_clip is not None:
            loss_value = np.clip(loss_value, 0.0, self.loss_clip)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.gradient_clip
            )

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        self.losses.append(loss_value)

        # Soft update of target network
        self.target_model.update_parameters(self.model)

        # Log metrics
        self._log_training_metrics(loss_value)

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

    def _calculate_model_parameters(self):
        """Calculate and log the total number of trainable parameters in the model."""
        total_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        self.logger.info(f"Total trainable parameters in the model: {total_params}")
        return total_params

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

    def load_checkpoint(self, checkpoint_path):
        """Load model and optimizer state from a checkpoint."""
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.episode_rewards = checkpoint.get("episode_rewards", [])
            self.losses = checkpoint.get("losses", [])
            self.epsilons = checkpoint.get("epsilons", [])
            self.best_reward = checkpoint.get("best_reward", float("-inf"))
            self.num_episodes = checkpoint.get("num_episodes", self.num_episodes)
            self.epsilon = checkpoint.get("epsilon", self.epsilon)
            self.logger.info(f"Checkpoint loaded from {checkpoint_path}")

            self.model.to(self.device)

        else:
            self.logger.warning(f"Checkpoint path {checkpoint_path} does not exist.")


class EfficientDQAgent(DQAgent):
    """
    Efficient DQN Agent that uses a more memory-efficient replay buffer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger.info(
            "Using Efficient DQN Agent with memory-efficient replay buffer."
        )

    def _run_episode(self, episode):
        """Run a single training episode."""
        frame, _ = self.env.reset()
        frame = frame.transpose(2, 0, 1).astype(
            np.uint8
        )  # Convert to channel-first format
        done = False

        # 2. Convert to PyTorch tensor uint8
        state_tensor = torch.from_numpy(frame).to(torch.uint8)

        # 4. Initialize stack by repeating the first frame along dim=0
        # Resulting shape: (12, H, W) where 12 = 4 frames * 3 RGB channels
        state_stack = state_tensor.repeat(self.frame_stack, 1, 1)

        episode_reward = 0
        self.logger.info(f"Episode {episode + 1}/{self.num_episodes}")

        while not done:
            frame, state_stack, done, reward = self._step(frame, state_stack)
            episode_reward += reward

        self.episode_rewards.append(episode_reward)
        self.epsilons.append(self.epsilon)

        # every 10 episodes, run a record_evaluation to save a replay of the agent's performance
        if (episode + 1) % 10 == 0:
            self.record_evaluation(episode + 1, seed=42, save_dir="./eval_replays")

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
            self._save_final_checkpoint()  # Save best model checkpoint

    def _step(self, frame, state_stack):
        """Execute a single step, push transition, and return updated frame + stack."""

        # 1. Action selection
        action = self._choose_action(state_stack, self.epsilon)

        # 2. Environment step
        next_frame, reward, terminated, truncated, _ = self.env.step(action)
        next_frame = next_frame.transpose(2, 0, 1).astype(np.uint8)  # Channel-first
        done = terminated or truncated

        if self.clip_reward:
            clipped_reward = self._clip_reward(reward)
        else:
            clipped_reward = reward

        # store in replay buffer
        # the new efficient buffer stores single frames and then stacks them
        # on the fly to create the current and next state stacks, which saves a lot of memory.
        # we store the current frame, then assign next_frame to frame for the next step
        self.replay_buffer.push(frame, action, clipped_reward, done)

        if (
            len(self.replay_buffer) % 1000 == 0
            and len(self.replay_buffer) > 0
            and not len(self.replay_buffer) == self.replay_buffer.max_size
        ):
            self.replay_buffer.log_memory_usage(self.logger)

        # 3. Update state stack
        next_frame_tensor = torch.from_numpy(next_frame).to(torch.uint8)
        next_state_stack = torch.cat([state_stack[3:], next_frame_tensor], dim=0)

        # TODO: implement log memory usage for the efficient buffer, similar to the original buffer
        # and add the logging here

        # 4. Train if enough experiences
        if len(self.replay_buffer) >= self.min_experiences:
            self._train_step()

        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        return next_frame, next_state_stack, done, reward

    def _log_buffer_memory(self):
        """
        Log expected replay buffer memory usage for the efficient buffer.
        Efficient buffer stores single frames and stacks them on-the-fly, so the memory
        usage should be calculated based on the number of frames, not the stacked states.
        """
        buffer_size = self.replay_buffer.max_size
        bytes_per_frame = self.frame_size * self.frame_size * 3  # RGB channels
        total_memory = buffer_size * bytes_per_frame
        self.logger.info(
            f"Expected replay buffer memory usage: {total_memory / (1024 ** 2):.2f} MB"
        )
