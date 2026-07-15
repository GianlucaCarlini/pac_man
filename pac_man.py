import cv2
import ale_py
from modules.modules import DQN
import torch
import numpy as np
import gymnasium as gym
from utils import pre_process_frame, ReplayBuffer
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
    scheduler=None,
    num_episodes=10,
    batch_size=32,
    min_experiences=256,
    epsilon=1.0,
    epsilon_decay=0.995,
    log_dir="logs",
    checkpoint_dir="checkpoints",
):
    # Create directories for logs and checkpoints
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    # Setup TensorBoard writer
    writer = SummaryWriter(log_dir=f"runs/{timestamp}")
    writer.add_hparams(
        {
            "batch_size": batch_size,
            "min_experiences": min_experiences,
            "epsilon_start": epsilon,
            "epsilon_decay": epsilon_decay,
            "lr": 0.0001,
        },
        {},
    )

    # Metrics tracking
    losses = []
    episode_rewards = []
    epsilons = []
    best_reward = float("-inf")

    logger.info(f"Starting training for {num_episodes} episodes")
    logger.info(
        f"Hyperparameters: batch_size={batch_size}, min_experiences={min_experiences}, epsilon={epsilon}, epsilon_decay={epsilon_decay}"
    )
    logger.info(f"TensorBoard logs: runs/{timestamp}")

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False

        state = pre_process_frame(state, out_x=128, out_y=128)

        state_stack = torch.stack([state] * 4, dim=0)

        episode_reward = 0

        logger.info(f"Episode {episode + 1}/{num_episodes}")

        while not done:
            network_input = state_stack.unsqueeze(0).to(device)

            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = model(network_input).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            next_state = pre_process_frame(next_state, out_x=128, out_y=128)

            next_state_stack = torch.cat(
                [state_stack[1:], next_state.unsqueeze(0)], dim=0
            )

            replay_buffer.add(
                (
                    state_stack.numpy().astype(np.float32),
                    action,
                    reward,
                    next_state_stack.numpy().astype(np.float32),
                    done,
                )
            )

            if len(replay_buffer) >= min_experiences:

                states, actions, rewards, next_states, dones = replay_buffer.sample(
                    batch_size
                )

                current_q_values = (
                    model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                )

                with torch.no_grad():
                    next_q_values = target_model(next_states).max(1)[0]
                    target_q_values = rewards + (0.99 * next_q_values * (1 - dones))

                # Compute loss with Huber loss (more robust to outliers than MSE)
                loss = F.huber_loss(current_q_values, target_q_values, delta=1.0)

                # Clip loss value to prevent extreme updates
                loss_value = loss.item()
                loss_value = np.clip(loss_value, 0.0, 10.0)  # Cap loss at 10.0

                optimizer.zero_grad()

                # Backward pass with gradient clipping
                loss.backward()

                # Clip gradients to prevent exploding gradients
                # This is crucial for stable DQN training
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                losses.append(loss_value)

                # let's update the target model with exponential moving average of the main model's weights

                with torch.no_grad():
                    for target_param, param in zip(
                        target_model.parameters(), model.parameters()
                    ):
                        target_param.data.copy_(
                            0.99 * target_param.data + 0.01 * param.data
                        )

                # # let's try hard copying the weights every 100 steps
                # if len(losses) % 10000 == 0:
                #     target_model.load_state_dict(model.state_dict())
                #     logger.info(
                #         f"Updated target model at step {len(losses)} with loss {loss_value:.4f}"
                #     )

                # Log loss to TensorBoard (every 10 steps)
                total_steps = len(losses)
                if total_steps % 10 == 0:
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

            epsilon = max(0.05, epsilon * epsilon_decay)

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
    }

    final_checkpoint_path = os.path.join(
        checkpoint_dir, f"checkpoint_final_{timestamp}.pt"
    )
    torch.save(checkpoint, final_checkpoint_path)
    logger.info(f"Final checkpoint saved to {final_checkpoint_path}")

    # Save best model separately
    best_checkpoint_path = os.path.join(
        checkpoint_dir, f"checkpoint_best_{timestamp}.pt"
    )
    checkpoint["best_reward"] = best_reward
    torch.save(checkpoint, best_checkpoint_path)
    logger.info(f"Best model checkpoint saved to {best_checkpoint_path}")

    # Save metrics to JSON for easy plotting
    metrics = {
        "episode_rewards": episode_rewards,
        "losses": losses,
        "epsilons": epsilons,
        "best_reward": best_reward,
    }
    metrics_path = os.path.join(log_dir, f"metrics_{timestamp}.json")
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

    gym.register_envs(ale_py)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(
        "ALE/MsPacman-v5", render_mode=None, frameskip=4, repeat_action_probability=0.25
    )

    action_space = env.action_space.n

    replay_buffer = ReplayBuffer(max_size=4096, device=device)

    model = DQN(input_shape=(4, 128, 128), num_actions=action_space, embed_dim=64)
    model.to(device)

    target_model = DQN(
        input_shape=(4, 128, 128), num_actions=action_space, embed_dim=64
    )
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    target_model.to(device)

    N_EPISODES = 256

    min_experiences = 4096
    batch_size = 32

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=N_EPISODES * 1000, eta_min=1e-5
    )

    epsilon = 1.0
    epsilon_decay = 0.9995

    metrics = collect_experience(
        env,
        replay_buffer,
        model,
        target_model,
        optimizer,
        device,
        scheduler=scheduler,
        num_episodes=N_EPISODES,
        batch_size=batch_size,
        min_experiences=min_experiences,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
    )
    env.close()
