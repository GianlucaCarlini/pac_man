import cv2
import ale_py
from modules.modules import DQN
import torch
import numpy as np
import gymnasium as gym
from utils import pre_process_frame, ReplayBuffer
from utils.config import Config
import torch.nn as nn
import torch.nn.functional as F
import logging
import json
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter


def collect_experience(
    env,
    replay_buffer,
    model,
    target_model,
    optimizer,
    device,
    config,
    scheduler=None,
):
    # Create directories for logs and checkpoints
    log_dir = config.log_dir
    checkpoint_dir = config.checkpoint_dir

    # Setup logging
    log_file = os.path.join(log_dir, f"training.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    # Setup TensorBoard writer
    writer = SummaryWriter(log_dir=config.run_dir)
    writer.add_hparams(
        {
            "batch_size": config.get("training", "batch_size"),
            "min_experiences": config.get("training", "min_experiences"),
            "epsilon_start": config.get("training", "epsilon_start"),
            "epsilon_decay": config.get("training", "epsilon_decay"),
            "lr": config.get("training", "learning_rate"),
            "embed_dim": config.get("model", "embed_dim"),
            "frame_size": config.get("environment", "frame_size"),
            "buffer_size": config.get("training", "buffer_size"),
        },
        {},
    )

    # Metrics tracking
    losses = []
    episode_rewards = []
    epsilons = []
    best_reward = float("-inf")

    logger.info(
        f"Starting training for {config.get('training', 'num_episodes')} episodes"
    )
    logger.info(config.summary())
    logger.info(f"TensorBoard logs: {config.run_dir}")
    # Log expected buffer memory usage
    frame_size = config.get("environment", "frame_size")
    frame_stack = config.get("environment", "frame_stack")
    buffer_size = config.get("training", "buffer_size")
    bytes_per_frame = frame_size * frame_size  # uint8 = 1 byte per pixel
    bytes_per_stack = bytes_per_frame * frame_stack
    expected_buffer_mb = (buffer_size * bytes_per_stack * 2) / (
        1024 * 1024
    )  # state + next_state
    logger.info(
        f"Expected buffer memory: {expected_buffer_mb:.2f} MB (buffer_size={buffer_size}, frame_size={frame_size}, stack={frame_stack})"
    )
    num_episodes = config.get("training", "num_episodes")
    batch_size = config.get("training", "batch_size")
    min_experiences = config.get("training", "min_experiences")
    epsilon = config.get("training", "epsilon_start")
    epsilon_decay = config.get("training", "epsilon_decay")
    epsilon_min = config.get("training", "epsilon_min")
    gamma = config.get("training", "gamma")
    gradient_clip = config.get("training", "gradient_clip")
    loss_clip = config.get("training", "loss_clip")
    huber_delta = config.get("training", "huber_delta")
    target_update_tau = config.get("training", "target_update_tau")
    log_interval = config.get("training", "log_interval")

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False

        state = pre_process_frame(
            state,
            out_x=config.get("environment", "frame_size"),
            out_y=config.get("environment", "frame_size"),
            normalize=False,  # Keep as uint8 for buffer storage
        )

        state_stack = torch.stack(
            [state] * config.get("environment", "frame_stack"),
            dim=0,
        ).to(torch.uint8)

        episode_reward = 0

        logger.info(f"Episode {episode + 1}/{num_episodes}")

        while not done:
            network_input = state_stack.unsqueeze(0).to(device)
            # normalize for model input
            network_input = network_input.float() / 255.0

            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = model(network_input).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            next_state = pre_process_frame(
                next_state,
                out_x=config.get("environment", "frame_size"),
                out_y=config.get("environment", "frame_size"),
                normalize=False,  # Keep as uint8 for buffer storage
            )

            next_state_stack = torch.cat(
                [state_stack[1:], next_state.unsqueeze(0)], dim=0
            ).to(torch.uint8)

            replay_buffer.add(
                (
                    state_stack,  # Already uint8, no conversion needed
                    action,
                    reward,
                    next_state_stack,  # Already uint8, no conversion needed
                    done,
                )
            )

            # Log memory usage periodically (every 1000 steps)
            if len(replay_buffer) % 1000 == 0 and len(replay_buffer) > 0:
                replay_buffer.log_memory_usage(logger)

            if len(replay_buffer) >= min_experiences:

                states, actions, rewards, next_states, dones = replay_buffer.sample(
                    batch_size
                )

                current_q_values = (
                    model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                )

                with torch.no_grad():
                    next_q_values = target_model(next_states).max(1)[0]
                    target_q_values = rewards + (gamma * next_q_values * (1 - dones))

                # Compute loss with Huber loss (more robust to outliers than MSE)
                loss = F.huber_loss(
                    current_q_values, target_q_values, delta=huber_delta
                )

                # Clip loss value to prevent extreme updates
                loss_value = loss.item()
                loss_value = np.clip(loss_value, 0.0, loss_clip)

                optimizer.zero_grad()

                # Backward pass with gradient clipping
                loss.backward()

                # Clip gradients to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=gradient_clip
                )

                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                losses.append(loss_value)

                # Soft update of target network
                with torch.no_grad():
                    for target_param, param in zip(
                        target_model.parameters(), model.parameters()
                    ):
                        target_param.data.copy_(
                            (1 - target_update_tau) * target_param.data
                            + target_update_tau * param.data
                        )

                # Log metrics
                total_steps = len(losses)
                if total_steps % log_interval == 0:
                    writer.add_scalar("Loss/step", loss_value, total_steps)
                    writer.add_scalar(
                        "Loss/avg_100", np.mean(losses[-100:]), total_steps
                    )
                    # Track gradient norms for debugging
                    total_grad_norm = 0
                    for param in model.parameters():
                        if param.grad is not None:
                            total_grad_norm += param.grad.data.norm(2).item()
                    writer.add_scalar(
                        "Gradients/total_norm", total_grad_norm, total_steps
                    )
                    # Track learning rate
                    current_lr = optimizer.param_groups[0]["lr"]
                    writer.add_scalar("Training/learning_rate", current_lr, total_steps)

            epsilon = max(epsilon_min, epsilon * epsilon_decay)

            state_stack = next_state_stack
            episode_reward += reward

        episode_rewards.append(episode_reward)
        epsilons.append(epsilon)

        logger.info(
            f"Episode {episode + 1} finished with reward: {episode_reward}, epsilon: {epsilon:.4f}"
        )

        # Log to TensorBoard
        writer.add_scalar("Reward/episode", episode_reward, episode + 1)
        writer.add_scalar("Epsilon/value", epsilon, episode + 1)

        if len(losses) > 0:
            avg_loss = np.mean(losses[-100:])
            logger.info(f"  Average loss (last 100 steps): {avg_loss:.4f}")
            writer.add_scalar("Loss/avg_episode", avg_loss, episode + 1)

        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            logger.info(f"  New best reward: {best_reward}")
            writer.add_scalar("Reward/best_so_far", best_reward, episode + 1)

    # Save final checkpoint
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "episode_rewards": episode_rewards,
        "losses": losses,
        "epsilons": epsilons,
        "best_reward": best_reward,
        "num_episodes": num_episodes,
        "epsilon": epsilon,
        "config": config.config,
    }

    final_checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_final.pt")
    torch.save(checkpoint, final_checkpoint_path)
    logger.info(f"Final checkpoint saved to {final_checkpoint_path}")

    # Save best model separately
    best_checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_best.pt")
    torch.save(checkpoint, best_checkpoint_path)
    logger.info(f"Best model checkpoint saved to {best_checkpoint_path}")

    # Save metrics to JSON for easy plotting
    metrics = {
        "episode_rewards": episode_rewards,
        "losses": losses,
        "epsilons": epsilons,
        "best_reward": best_reward,
        "config": config.config,
    }
    metrics_path = os.path.join(log_dir, f"metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    # Print summary
    logger.info("=" * 50)
    logger.info("TRAINING SUMMARY")
    logger.info(f"  Total episodes: {num_episodes}")
    logger.info(f"  Best reward: {best_reward}")
    logger.info(f"  Final epsilon: {epsilon:.4f}")
    logger.info(
        f"  Average reward (last 10 episodes): {np.mean(episode_rewards[-10:]):.2f}"
    )
    logger.info(f"  Average loss (last 100 steps): {np.mean(losses[-100:]):.4f}")
    logger.info("=" * 50)

    # Final TensorBoard summary
    writer.add_scalar(
        "Reward/final_avg_10", np.mean(episode_rewards[-10:]), num_episodes
    )
    writer.add_scalar("Loss/final_avg_100", np.mean(losses[-100:]), num_episodes)
    writer.add_scalar("Reward/best", best_reward, num_episodes)
    writer.close()

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train DQN on Pac-Man")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dqn_baseline.json",
        help="Path to configuration file",
    )
    args = parser.parse_args()

    # Load configuration
    config = Config(args.config)
    print(f"\n{config.summary()}\n")
    print(f"Run ID: {config.run_id}")
    print(f"Config saved to: {config.save_config()}\n")

    # Set random seeds for reproducibility
    seed = config.get("experiment", "seed", default=42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Set device
    device_type = config.get("experiment", "device", default="cuda")
    device = torch.device(device_type if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    gym.register_envs(ale_py)

    env = gym.make(
        config.get("environment", "env_name"),
        render_mode=None,
        frameskip=config.get("environment", "frameskip"),
        repeat_action_probability=config.get(
            "environment", "repeat_action_probability"
        ),
    )

    action_space = env.action_space.n

    replay_buffer = ReplayBuffer(
        max_size=config.get("training", "buffer_size"), device=device
    )

    model = DQN(
        input_shape=(
            config.get("environment", "frame_stack"),
            config.get("environment", "frame_size"),
            config.get("environment", "frame_size"),
        ),
        num_actions=action_space,
        embed_dim=config.get("model", "embed_dim"),
        channel_multipliers=config.get("model", "channel_multipliers"),
        kernel_size=config.get("model", "kernel_size"),
    )
    model.to(device)

    target_model = DQN(
        input_shape=(
            config.get("environment", "frame_stack"),
            config.get("environment", "frame_size"),
            config.get("environment", "frame_size"),
        ),
        num_actions=action_space,
        embed_dim=config.get("model", "embed_dim"),
        channel_multipliers=config.get("model", "channel_multipliers"),
        kernel_size=config.get("model", "kernel_size"),
    )
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    target_model.to(device)

    min_experiences = config.get("training", "min_experiences")
    batch_size = config.get("training", "batch_size")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.get("training", "learning_rate")
    )

    # Setup scheduler
    scheduler_type = config.get("training", "scheduler", "type", default="cosine")
    t_max_multiplier = config.get(
        "training", "scheduler", "t_max_multiplier", default=1000
    )
    eta_min = config.get("training", "scheduler", "eta_min", default=1e-5)

    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.get("training", "num_episodes") * t_max_multiplier,
            eta_min=eta_min,
        )
    else:
        scheduler = None

    metrics = collect_experience(
        env,
        replay_buffer,
        model,
        target_model,
        optimizer,
        device,
        config,
        scheduler=scheduler,
    )
    env.close()
