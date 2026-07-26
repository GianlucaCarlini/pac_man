# main.py
import os
from omegaconf import OmegaConf
from hydra.utils import instantiate
import argparse
from utils import get_next_run_number

parser = argparse.ArgumentParser(description="Train DQN on Pac-Man")
parser.add_argument(
    "--config",
    type=str,
    default="configs_yaml/dqn_baseline.yaml",
    help="Path to configuration file",
)


def main():
    # Load config
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    # Get unique run number for this experiment
    run_number = get_next_run_number(cfg.paths.log_dir)

    # Create unique directories for this run
    cfg.paths.log_dir = os.path.join(cfg.paths.log_dir, f"run-{run_number}")
    cfg.paths.checkpoint_dir = os.path.join(
        cfg.paths.checkpoint_dir, f"run-{run_number}"
    )
    cfg.paths.run_dir = os.path.join(cfg.paths.run_dir, f"run-{run_number}")

    # Ensure directories exist
    os.makedirs(cfg.paths.log_dir, exist_ok=True)
    os.makedirs(cfg.paths.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.paths.run_dir, exist_ok=True)
    cfg.agent.scheduler.T_max = cfg.agent.num_episodes * 1000

    # ONE LINE TO RULE THEM ALL
    agent = instantiate(cfg.agent)

    # start training
    agent.train()


if __name__ == "__main__":
    main()
