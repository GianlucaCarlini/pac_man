# main.py
import os
from omegaconf import OmegaConf
from hydra.utils import instantiate
import argparse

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

    # Ensure directories exist
    os.makedirs(cfg.paths.log_dir, exist_ok=True)
    os.makedirs(cfg.paths.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.paths.run_dir, exist_ok=True)

    # ONE LINE TO RULE THEM ALL
    agent = instantiate(cfg.agent)

    # start training
    agent.train()


if __name__ == "__main__":
    main()
