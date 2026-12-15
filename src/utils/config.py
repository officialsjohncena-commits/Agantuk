"""Configuration management for the intruder detector."""
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from loguru import logger


class Config:
    """Configuration loader with environment variable support."""

    _instance: Optional["Config"] = None
    _config: Dict[str, Any] = {}

    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config(config_path)
        return cls._instance

    def _load_config(self, config_path: Optional[str] = None):
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "configs" / "config.yaml"

        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

        # Override with environment variables
        self._override_from_env(self._config)

        logger.info(f"Configuration loaded from {config_path}")

    def _override_from_env(self, config: Dict[str, Any], prefix: str = ""):
        """Recursively override config values from environment variables."""
        for key, value in config.items():
            env_key = f"{prefix}_{key}".upper() if prefix else key.upper()
            if isinstance(value, dict):
                self._override_from_env(value, env_key)
            elif env_key in os.environ:
                env_value = os.environ[env_key]
                # Try to convert to appropriate type
                if isinstance(value, bool):
                    config[key] = env_value.lower() in ("true", "1", "yes")
                elif isinstance(value, int):
                    config[key] = int(env_value)
                elif isinstance(value, float):
                    config[key] = float(env_value)
                else:
                    config[key] = env_value
                logger.debug(f"Overrode {key} from environment variable {env_key}")

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation (e.g., 'detection.confidence_threshold')."""
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None


# Global config instance
config = Config()