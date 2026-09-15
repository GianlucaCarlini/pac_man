import os
import re
import json
import time
import glob
import cv2
import argparse
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing
import ale_py
import numpy as np


def play_replay_folder(
    env_name,
    replays_dir=None,
    fps=60,
    start_episode=0,
    max_episodes=None,
    skip_every=1,
    show_best=False,
    end_at_best=False,
    loop=False,
):
    # Default replays_dir to env name without ALE/ prefix
    if replays_dir is None:
        env_clean = env_name.replace("ALE/", "")
        replays_dir = f"./{env_clean}"

    json_files = sorted(
        glob.glob(os.path.join(replays_dir, "*.json")),
        key=lambda x: (
            int(re.findall(r"\d+", os.path.basename(x))[0])
            if re.findall(r"\d+", os.path.basename(x))
            else 0
        ),
    )

    # Load all episode data first
    episodes_data = []
    for file_path in json_files:
        with open(file_path, "r") as f:
            data = json.load(f)
        episode = data.get("step", data.get("episode", "N/A"))
        target_reward = data.get("reward", 0)
        episodes_data.append(
            {
                "file_path": file_path,
                "episode": episode,
                "reward": target_reward,
                "data": data,
            }
        )

    # 1. Creiamo l'ambiente con il wrapper ufficiale per garantire IDENTICA logica di gioco
    base_env = gym.make(
        env_name, render_mode="rgb_array", frameskip=1, repeat_action_probability=0.0
    )

    # Impostiamo screen_size=(210, 160) o la risoluzione originale per NON deformatlo
    env = AtariPreprocessing(
        base_env,
        frame_skip=4,
        grayscale_obs=False,  # Manteniamo i colori RGB originali
        scale_obs=False,
        screen_size=(160, 210),  # Risoluzione nativa Pacman/Atari
        grayscale_newaxis=False,
        terminal_on_life_loss=False,
    )

    # Find overall best reward if end_at_best is True
    best_reward_overall = None
    best_episode_overall = None
    if end_at_best and episodes_data:
        # Filter episodes that would be shown based on other parameters
        filtered_episodes = []
        for ep in episodes_data:
            episode = ep["episode"]
            if episode < start_episode:
                continue
            if max_episodes is not None and episode >= start_episode + max_episodes:
                break
            if show_best and skip_every > 1:
                # For show_best, we need to check if this episode would be selected from its window
                window_start = (episode // skip_every) * skip_every
                if window_start < start_episode:
                    window_start = start_episode
                window_end = window_start + skip_every
                window_episodes = [
                    e
                    for e in episodes_data
                    if window_start <= e["episode"] < window_end
                ]
                if window_episodes:
                    best_in_window = max(
                        window_episodes, key=lambda x: (x["reward"], -x["episode"])
                    )
                    if best_in_window["episode"] == episode:
                        filtered_episodes.append(ep)
            else:
                if (episode - start_episode) % skip_every != 0:
                    continue
                filtered_episodes.append(ep)

        if filtered_episodes:
            best_overall = max(
                filtered_episodes, key=lambda x: (x["reward"], -x["episode"])
            )
            best_reward_overall = best_overall["reward"]
            best_episode_overall = best_overall["episode"]
            print(
                f"\n[INFO] Best overall reward: {best_reward_overall} (Episode {best_episode_overall})"
            )
            print(f"[INFO] Will stop after reaching this episode.\n")

    # If show_best is True, group episodes into windows and select the best from each
    if show_best and skip_every > 1:
        episodes_to_replay = []
        window_start = start_episode
        windows_shown = 0

        while True:
            window_end = window_start + skip_every
            # Find episodes in this window
            window_episodes = [
                ep for ep in episodes_data if window_start <= ep["episode"] < window_end
            ]

            if not window_episodes:
                # Check if we've passed all episodes
                max_episode_in_data = (
                    max(ep["episode"] for ep in episodes_data) if episodes_data else 0
                )
                if window_start > max_episode_in_data:
                    break
                window_start = window_end
                continue

            # Select the best episode (highest reward, first one in case of tie)
            best_episode = max(
                window_episodes, key=lambda x: (x["reward"], -x["episode"])
            )

            # Check max_episodes limit (limits number of windows shown)
            if max_episodes is not None and windows_shown >= max_episodes:
                break

            episodes_to_replay.append(best_episode)
            windows_shown += 1
            window_start = window_end

        episodes_to_replay.sort(key=lambda x: x["episode"])
    else:
        # Standard mode: filter episodes based on start_episode, max_episodes, and skip_every
        episodes_to_replay = []
        for ep in episodes_data:
            episode = ep["episode"]
            if episode < start_episode:
                continue
            if max_episodes is not None and episode >= start_episode + max_episodes:
                break
            if (episode - start_episode) % skip_every != 0:
                continue
            episodes_to_replay.append(ep)

    # Loop mode: repeat episodes indefinitely
    loop_count = 0
    while True:  # Outer loop for --loop feature
        for ep in episodes_to_replay:
            file_path = ep["file_path"]
            data = ep["data"]
            episode = ep["episode"]
            target_reward = ep["reward"]

            # Check if we've reached the best overall episode (end_at_best feature)
            if end_at_best and episode == best_episode_overall:
                print(
                    f"\n[INFO] Reached best episode {episode} with reward {target_reward}"
                )

            if show_best and skip_every > 1:
                print(
                    f"\n[Best Episode {episode}] Target Reward: {target_reward} (selected from window)"
                )
            else:
                print(f"\n[Episodio {episode}] Target Reward: {target_reward}")

            seed = data["seed"]
            actions = data["actions"]

            # Reset con lo STESSO seed dell'eval
            env.reset(seed=seed)
            actual_reward = 0.0

            for action in actions:
                # env.step qui esegue il frame-skip di 4 e il max-pooling nativo del wrapper
                obs, reward, terminated, truncated, _ = env.step(action)
                actual_reward += reward

                # Prendiamo il frame ad alta qualità restituito dal wrapper
                frame_bgr = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)

                # Ingrandiamo 4x per la demo
                h, w, _ = frame_bgr.shape
                frame_resized = cv2.resize(
                    frame_bgr, (w * 4, h * 4), interpolation=cv2.INTER_NEAREST
                )

                # Testo con Reward Attuale vs Target
                text_overlay = f"Episodio: {episode} | Reward: {int(target_reward)}"
                cv2.putText(
                    frame_resized,
                    text_overlay,
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("ATARI Demo - Exact Match", frame_resized)

                key = cv2.waitKey(int(1000 / fps)) & 0xFF
                if key in (27, ord("q")):
                    env.close()
                    cv2.destroyAllWindows()
                    return

                if terminated or truncated:
                    break

            print(f"Fine Episodio {episode} | Reward Finale Calcolata: {actual_reward}")
        time.sleep(1.0)

        # Check if we should stop after showing the best episode
        if end_at_best and episode == best_episode_overall:
            print("\n[INFO] Stopping after reaching the best episode.")
            break

        # If loop mode is enabled and we haven't been interrupted, restart
        if loop:
            loop_count += 1
            print(f"\n[Loop] Starting repetition #{loop_count + 1}...\n")
            continue  # Restart the while loop
        else:
            break  # Exit the while loop after one pass

    env.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay Atari evaluation episodes from JSON files"
    )
    parser.add_argument(
        "env_name",
        type=str,
        help="Name of the Atari environment (e.g., ALE/SpaceInvaders-v5)",
    )
    parser.add_argument(
        "--replays-dir",
        type=str,
        default=None,
        help="Directory containing replay JSON files (default: ./<env_name without ALE/>)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Frames per second for playback (default: 60)",
    )
    parser.add_argument(
        "--start-episode",
        type=int,
        default=0,
        help="Starting episode number (default: 0)",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to replay (default: all)",
    )
    parser.add_argument(
        "--skip-every",
        type=int,
        default=1,
        help="Show one episode every N episodes (default: 1, show all)",
    )
    parser.add_argument(
        "--show-best",
        action="store_true",
        help="Show only the best episode (highest reward) from each window of skip_every episodes",
    )
    parser.add_argument(
        "--end-at-best",
        action="store_true",
        help="Stop replay after showing the episode with the overall best reward",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously replay the selected episodes until interrupted (press 'q' or Esc)",
    )

    args = parser.parse_args()

    gym.register_envs(ale_py)
    play_replay_folder(
        env_name=args.env_name,
        replays_dir=args.replays_dir,
        fps=args.fps,
        start_episode=args.start_episode,
        max_episodes=args.max_episodes,
        skip_every=args.skip_every,
        show_best=args.show_best,
        end_at_best=args.end_at_best,
        loop=args.loop,
    )
