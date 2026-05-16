"""Shared offline LeRobot-style mock dataset utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class MockEpisode:
    episode_index: int
    frame_index: np.ndarray
    timestamp: np.ndarray
    observation_image: np.ndarray
    observation_state: np.ndarray
    action: np.ndarray
    task: str


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_output_dir(config_path: Path, configured_dir: str) -> Path:
    output_dir = Path(configured_dir)
    if not output_dir.is_absolute():
        output_dir = config_path.parent.parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def resolve_project_path(config_path: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    if path.is_absolute():
        return path
    return config_path.parent.parent / path


def make_mock_image(height: int, width: int, center_x: float, center_y: float, frame_t: float) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[..., 0] = 0.10 + 0.12 * (x / max(width - 1, 1))
    image[..., 1] = 0.13 + 0.10 * (y / max(height - 1, 1))
    image[..., 2] = 0.18

    table_mask = y > height * 0.58
    image[table_mask] = np.array([0.55, 0.36, 0.20], dtype=np.float32)

    radius = 8 + 2 * np.sin(frame_t * np.pi)
    cube_mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius**2
    image[cube_mask] = np.array([0.88, 0.10, 0.08], dtype=np.float32)
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def generate_mock_episodes(config: dict[str, Any]) -> list[MockEpisode]:
    mock_cfg = config["mock"]
    episodes: list[MockEpisode] = []
    num_episodes = int(mock_cfg["episodes"])
    frames = int(mock_cfg["frames_per_episode"])
    height = int(mock_cfg["image_height"])
    width = int(mock_cfg["image_width"])
    state_dim = int(mock_cfg["state_dim"])
    action_dim = int(mock_cfg["action_dim"])

    for episode_index in range(num_episodes):
        t = np.linspace(0.0, 1.0, frames, dtype=np.float32)
        frame_index = np.arange(frames, dtype=np.int32)
        timestamp = frame_index.astype(np.float32) / 30.0

        tcp_x = 0.02 + 0.08 * t + episode_index * 0.01
        tcp_y = 0.01 + 0.06 * t
        tcp_z = 0.22 - 0.10 * t
        gripper = 0.04 * (1.0 - np.clip((t - 0.7) / 0.3, 0.0, 1.0))
        state = np.zeros((frames, state_dim), dtype=np.float32)
        state[:, 0] = tcp_x
        state[:, 1] = tcp_y
        state[:, 2] = tcp_z
        state[:, 3] = gripper
        state[:, 4] = np.sin(t * np.pi)
        state[:, 5] = np.cos(t * np.pi)
        state[:, 6] = episode_index

        action = np.zeros((frames, action_dim), dtype=np.float32)
        action[:-1, :3] = np.diff(state[:, :3], axis=0)
        action[:, 3] = -np.gradient(gripper)

        images = np.zeros((frames, height, width, 3), dtype=np.uint8)
        for i, step_t in enumerate(t):
            center_x = width * (0.30 + 0.35 * step_t)
            center_y = height * (0.70 - 0.10 * np.sin(step_t * np.pi))
            images[i] = make_mock_image(height, width, center_x, center_y, float(step_t))

        episodes.append(
            MockEpisode(
                episode_index=episode_index,
                frame_index=frame_index,
                timestamp=timestamp,
                observation_image=images,
                observation_state=state,
                action=action,
                task="mock_pick_cube",
            )
        )
    return episodes


def load_mock_episodes(config_path: Path) -> tuple[dict[str, Any], list[MockEpisode]]:
    config = load_yaml(config_path)
    dataset_cfg = config["dataset"]
    if dataset_cfg.get("mode") != "mock":
        raise NotImplementedError("The offline demo scripts currently implement mock mode only.")
    episodes = generate_mock_episodes(config)
    max_episodes = int(dataset_cfg.get("max_episodes", len(episodes)))
    return config, episodes[:max_episodes]


def describe_array(name: str, array: np.ndarray) -> str:
    return (
        f"{name}: shape={tuple(array.shape)}, dtype={array.dtype}, "
        f"min={float(np.min(array)):.6f}, max={float(np.max(array)):.6f}"
    )
