import json
import os
from datetime import datetime
from typing import Any, Dict


class Config:
    """Configuration manager for DQN training experiments."""

    def __init__(self, config_path: str):
        """
        Load configuration from JSON file.

        Args:
            config_path: Path to the JSON configuration file
        """
        with open(config_path, "r") as f:
            self.config = json.load(f)

        # Generate unique run ID
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{self.config['experiment']['name']}_{self.timestamp}"

        # Create directories with run ID
        self._create_directories()

    def _create_directories(self):
        """Create all necessary directories for this run."""
        paths = self.config["paths"]
        self.run_dir = os.path.join(paths["runs_dir"], self.run_id)
        self.log_dir = os.path.join(paths["log_dir"], self.run_id)
        self.checkpoint_dir = os.path.join(paths["checkpoint_dir"], self.run_id)

        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def get(self, *keys, default=None) -> Any:
        """
        Get a nested configuration value.

        Args:
            *keys: Sequence of keys to navigate nested dict
            default: Default value if key not found

        Returns:
            Configuration value or default

        Example:
            config.get('training', 'batch_size')  # Returns 32
            config.get('experiment', 'name')  # Returns 'dqn_baseline'
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

    def save_config(self):
        """Save a copy of the config to the run directory for reproducibility."""
        config_copy_path = os.path.join(self.run_dir, "config.json")
        with open(config_copy_path, "w") as f:
            json.dump(self.config, f, indent=2)
        return config_copy_path

    def __repr__(self):
        return f"Config(run_id='{self.run_id}')"

    def summary(self) -> str:
        """Return a human-readable summary of the configuration."""
        lines = [
            f"Experiment: {self.get('experiment', 'name')}",
            f"Run ID: {self.run_id}",
            f"Environment: {self.get('environment', 'env_name')}",
            f"Episodes: {self.get('training', 'num_episodes')}",
            f"Batch Size: {self.get('training', 'batch_size')}",
            f"Learning Rate: {self.get('training', 'learning_rate')}",
            f"Buffer Size: {self.get('training', 'buffer_size')}",
            f"Frame Size: {self.get('environment', 'frame_size')}x{self.get('environment', 'frame_size')}",
            f"Frame Stack: {self.get('environment', 'frame_stack')}",
            f"Embed Dim: {self.get('model', 'embed_dim')}",
        ]
        return "\n".join(lines)
