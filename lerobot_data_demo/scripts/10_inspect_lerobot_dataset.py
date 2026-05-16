"""Inspect a small LeRobot-style observation/state/action dataset."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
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


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "dataset_config.yaml"),
        help="LeRobot dataset inspection config.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_output_dir(config_path: Path, configured_dir: str) -> Path:
    output_dir = Path(configured_dir)
    if not output_dir.is_absolute():
        output_dir = config_path.parent.parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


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


def describe_array(name: str, array: np.ndarray) -> str:
    return (
        f"{name}: shape={tuple(array.shape)}, dtype={array.dtype}, "
        f"min={float(np.min(array)):.6f}, max={float(np.max(array)):.6f}"
    )


def write_dataset_structure(path: Path, episodes: list[MockEpisode], dataset_cfg: dict[str, Any]) -> None:
    first = episodes[0]
    lines = [
        "LeRobot-Style Dataset Structure",
        "===============================",
        f"dataset_mode: {dataset_cfg['mode']}",
        f"repo_id: {dataset_cfg['repo_id']}",
        f"num_episodes: {len(episodes)}",
        "",
        "fields:",
        "episode_index: int, identifies one rollout/trial",
        "frame_index: int, frame number inside an episode",
        "timestamp: float seconds",
        "observation.image: uint8 image observation",
        "observation.state: float robot/proprioceptive state",
        "action: float command applied after the observation",
        "task: string instruction/task label",
        "",
        "first_episode_arrays:",
        describe_array("frame_index", first.frame_index),
        describe_array("timestamp", first.timestamp),
        describe_array("observation.image", first.observation_image),
        describe_array("observation.state", first.observation_state),
        describe_array("action", first.action),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_episode_summary(path: Path, episodes: list[MockEpisode]) -> None:
    lines = ["Episode Summary", "===============", ""]
    for episode in episodes:
        state_delta = episode.observation_state[-1, :3] - episode.observation_state[0, :3]
        action_l2 = np.linalg.norm(episode.action[:, :3], axis=1)
        lines.extend(
            [
                f"episode_index: {episode.episode_index}",
                f"task: {episode.task}",
                f"frames: {len(episode.frame_index)}",
                f"duration_s: {float(episode.timestamp[-1] - episode.timestamp[0]):.3f}",
                f"state_start_xyz: {episode.observation_state[0, :3].tolist()}",
                f"state_end_xyz: {episode.observation_state[-1, :3].tolist()}",
                f"state_delta_xyz: {state_delta.tolist()}",
                f"mean_action_l2: {float(action_l2.mean()):.6f}",
                f"max_action_l2: {float(action_l2.max()):.6f}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def save_sample_observation(path: Path, episode: MockEpisode) -> None:
    index = len(episode.frame_index) // 2
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(episode.observation_image[index])
    ax.set_title(f"Sample observation image, episode {episode.episode_index}, frame {index}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_action_curve(path: Path, episode: MockEpisode) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for dim in range(episode.action.shape[1]):
        ax.plot(episode.timestamp, episode.action[:, dim], label=f"action[{dim}]")
    ax.set_title("Action curve over one episode")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("action value")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_state_curve(path: Path, episode: MockEpisode) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = ["tcp_x", "tcp_y", "tcp_z", "gripper"]
    for dim, label in enumerate(labels):
        ax.plot(episode.timestamp, episode.observation_state[:, dim], label=label)
    ax.set_title("Observation state curve over one episode")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("state value")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_frame_sequence_plot(path: Path, episodes: list[MockEpisode]) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for episode in episodes:
        y = np.full_like(episode.timestamp, episode.episode_index, dtype=np.float32)
        ax.scatter(episode.timestamp, y, s=14, label=f"episode {episode.episode_index}")
    ax.set_title("Episode/frame sequence")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("episode index")
    ax.set_yticks([episode.episode_index for episode in episodes])
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_summary(path: Path, figure_paths: dict[str, Path], log_paths: dict[str, Path], episodes: list[MockEpisode]) -> None:
    first = episodes[0]
    lines = [
        f"num_episodes: {len(episodes)}",
        f"frames_per_episode: {len(first.frame_index)}",
        f"image_shape: {tuple(first.observation_image.shape[1:])}",
        f"state_dim: {first.observation_state.shape[1]}",
        f"action_dim: {first.action.shape[1]}",
        f"sample_task: {first.task}",
    ]
    for name, path_item in figure_paths.items():
        lines.append(f"{name}: {path_item}")
    for name, path_item in log_paths.items():
        lines.append(f"{name}: {path_item}")
    lines.append("note: The dataset inspector uses an offline LeRobot-style mock dataset to learn dataset structure without requiring a download.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    dataset_cfg = config["dataset"]
    if dataset_cfg.get("mode") != "mock":
        raise NotImplementedError("The dataset inspector currently implements offline mock mode only.")

    episodes = generate_mock_episodes(config)
    max_episodes = int(dataset_cfg.get("max_episodes", len(episodes)))
    episodes = episodes[:max_episodes]

    output_cfg = config["output"]
    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])

    structure_path = log_dir / "dataset_structure.txt"
    episode_summary_path = log_dir / "episode_summary.txt"
    summary_path = log_dir / "dataset_inspection_summary.txt"
    sample_observation_path = figure_dir / "sample_observation_frame.png"
    action_curve_path = figure_dir / "action_curve.png"
    state_curve_path = figure_dir / "state_curve.png"
    frame_sequence_path = figure_dir / "trajectory_frame_sequence.png"

    write_dataset_structure(structure_path, episodes, dataset_cfg)
    write_episode_summary(episode_summary_path, episodes)
    save_sample_observation(sample_observation_path, episodes[0])
    save_action_curve(action_curve_path, episodes[0])
    save_state_curve(state_curve_path, episodes[0])
    save_frame_sequence_plot(frame_sequence_path, episodes)
    write_summary(
        summary_path,
        {
            "sample_observation_frame": sample_observation_path,
            "action_curve": action_curve_path,
            "state_curve": state_curve_path,
            "frame_sequence": frame_sequence_path,
        },
        {
            "dataset_structure": structure_path,
            "episode_summary": episode_summary_path,
        },
        episodes,
    )

    print(f"Wrote dataset structure to {structure_path}")
    print(f"Wrote episode summary to {episode_summary_path}")
    print(f"Saved sample observation to {sample_observation_path}")
    print(f"Saved action curve to {action_curve_path}")
    print(f"Saved state curve to {state_curve_path}")
    print(f"Saved trajectory frame sequence to {frame_sequence_path}")
    print(f"Wrote dataset inspection summary to {summary_path}")


if __name__ == "__main__":
    main()
