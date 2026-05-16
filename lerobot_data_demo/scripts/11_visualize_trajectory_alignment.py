"""Visualize observation/state/action alignment for one LeRobot-style episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mock_lerobot_dataset import load_mock_episodes, resolve_output_dir


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "dataset_config.yaml"),
        help="LeRobot dataset config.",
    )
    parser.add_argument("--episode-index", type=int, default=0, help="Episode index to visualize.")
    return parser.parse_args()


def selected_frame_indices(num_frames: int) -> list[int]:
    return sorted(set(int(round(x)) for x in np.linspace(0, num_frames - 1, 5)))


def save_alignment_figure(path: Path, episode: object, indices: list[int]) -> None:
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(3, 5, height_ratios=[1.1, 1.0, 1.0])

    for col, frame_idx in enumerate(indices):
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(episode.observation_image[frame_idx])
        ax.set_title(f"frame {frame_idx}\nt={episode.timestamp[frame_idx]:.2f}s")
        ax.axis("off")

    ax_state = fig.add_subplot(grid[1, :])
    state_labels = ["tcp_x", "tcp_y", "tcp_z", "gripper"]
    for dim, label in enumerate(state_labels):
        ax_state.plot(episode.timestamp, episode.observation_state[:, dim], label=label)
    for frame_idx in indices:
        ax_state.axvline(episode.timestamp[frame_idx], color="black", alpha=0.15)
    ax_state.set_title("Observation state aligned with selected image frames")
    ax_state.set_xlabel("time (s)")
    ax_state.set_ylabel("state value")
    ax_state.grid(alpha=0.25)
    ax_state.legend(loc="best", fontsize=8)

    ax_action = fig.add_subplot(grid[2, :])
    for dim in range(episode.action.shape[1]):
        ax_action.plot(episode.timestamp, episode.action[:, dim], label=f"action[{dim}]")
    for frame_idx in indices:
        ax_action.axvline(episode.timestamp[frame_idx], color="black", alpha=0.15)
    ax_action.set_title("Action values aligned to the same frame sequence")
    ax_action.set_xlabel("time (s)")
    ax_action.set_ylabel("action value")
    ax_action.grid(alpha=0.25)
    ax_action.legend(loc="best", fontsize=8)

    fig.suptitle("Observation-State-Action Alignment")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_text_report(path: Path, episode: object, indices: list[int], figure_path: Path) -> None:
    lines = [
        "# Trajectory Alignment",
        "",
        f"Figure: `{figure_path}`",
        "",
        f"- episode_index: `{episode.episode_index}`",
        f"- task: `{episode.task}`",
        f"- frames: `{len(episode.frame_index)}`",
        f"- selected_frames: `{indices}`",
        "",
        "At each selected frame, the image observation, robot state, and action are aligned on the same timestamp. This is the basic data relationship used by imitation learning.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, episode: object, indices: list[int], figure_path: Path) -> None:
    payload = {
        "episode_index": int(episode.episode_index),
        "task": episode.task,
        "num_frames": int(len(episode.frame_index)),
        "selected_frames": indices,
        "selected_timestamps_s": [float(episode.timestamp[i]) for i in indices],
        "selected_state_xyz": [episode.observation_state[i, :3].astype(float).tolist() for i in indices],
        "selected_action": [episode.action[i].astype(float).tolist() for i in indices],
        "figure_path": str(figure_path),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(path: Path, episode: object, indices: list[int], figure_path: Path, text_report_path: Path, json_path: Path) -> None:
    lines = [
        f"episode_index: {episode.episode_index}",
        f"task: {episode.task}",
        f"frames: {len(episode.frame_index)}",
        f"duration_s: {float(episode.timestamp[-1] - episode.timestamp[0]):.3f}",
        f"selected_frames: {indices}",
        f"image_shape: {tuple(episode.observation_image.shape[1:])}",
        f"state_shape: {tuple(episode.observation_state.shape)}",
        f"action_shape: {tuple(episode.action.shape)}",
        f"figure_path: {figure_path}",
        f"text_report: {text_report_path}",
        f"json_report: {json_path}",
        "note: The trajectory alignment step aligns image observations, robot state, and actions on one episode frame sequence.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config, episodes = load_mock_episodes(config_path)
    if args.episode_index >= len(episodes):
        raise IndexError(f"episode-index {args.episode_index} is out of range for {len(episodes)} episodes.")
    episode = episodes[args.episode_index]
    indices = selected_frame_indices(len(episode.frame_index))

    figure_dir = resolve_output_dir(config_path, config["output"]["figure_dir"])
    log_dir = resolve_output_dir(config_path, config["output"]["log_dir"])
    figure_path = figure_dir / "trajectory_alignment_report.png"
    text_report_path = log_dir / "trajectory_alignment_report.txt"
    json_path = log_dir / "trajectory_alignment_report.json"
    summary_path = log_dir / "trajectory_alignment_summary.txt"

    save_alignment_figure(figure_path, episode, indices)
    write_text_report(text_report_path, episode, indices, figure_path)
    write_json(json_path, episode, indices, figure_path)
    write_summary(summary_path, episode, indices, figure_path, text_report_path, json_path)

    print(f"Saved trajectory alignment figure to {figure_path}")
    print(f"Wrote text report to {text_report_path}")
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote trajectory alignment summary to {summary_path}")


if __name__ == "__main__":
    main()
