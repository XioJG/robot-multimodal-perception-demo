"""Prepare mock LeRobot-style policy batches with observation context and action chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from mock_lerobot_dataset import load_mock_episodes, load_yaml, resolve_output_dir, resolve_project_path


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "policy_batch.yaml"),
        help="Policy batch config.",
    )
    return parser.parse_args()


def compute_norm_stats(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate(arrays, axis=0).astype(np.float32)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def make_windows(episodes: list[object], context_frames: int, action_horizon: int, stride: int) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for episode in episodes:
        max_start = len(episode.frame_index) - context_frames - action_horizon + 1
        for start in range(0, max_start, stride):
            obs_slice = slice(start, start + context_frames)
            action_slice = slice(start + context_frames, start + context_frames + action_horizon)
            windows.append(
                {
                    "episode_index": int(episode.episode_index),
                    "start_frame": int(start),
                    "observation_images": episode.observation_image[obs_slice],
                    "observation_states": episode.observation_state[obs_slice],
                    "action_chunk": episode.action[action_slice],
                    "task": episode.task,
                }
            )
    return windows


def build_batch(windows: list[dict[str, Any]], batch_size: int, state_mean: np.ndarray, state_std: np.ndarray, action_mean: np.ndarray, action_std: np.ndarray) -> dict[str, Any]:
    selected = windows[:batch_size]
    images = np.stack([item["observation_images"] for item in selected]).astype(np.uint8)
    states = np.stack([item["observation_states"] for item in selected]).astype(np.float32)
    actions = np.stack([item["action_chunk"] for item in selected]).astype(np.float32)
    return {
        "episode_index": np.array([item["episode_index"] for item in selected], dtype=np.int32),
        "start_frame": np.array([item["start_frame"] for item in selected], dtype=np.int32),
        "observation_images": images,
        "observation_states": states,
        "normalized_states": (states - state_mean) / state_std,
        "action_chunks": actions,
        "normalized_action_chunks": (actions - action_mean) / action_std,
        "task": [item["task"] for item in selected],
    }


def save_figure(path: Path, batch: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(13, 6))
    grid = fig.add_gridspec(2, 4)

    for i in range(min(4, batch["observation_images"].shape[1])):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(batch["observation_images"][0, i])
        ax.set_title(f"context frame {i}")
        ax.axis("off")

    ax = fig.add_subplot(grid[1, :2])
    states = batch["normalized_states"][0]
    for dim in range(min(4, states.shape[1])):
        ax.plot(states[:, dim], marker="o", label=f"state[{dim}]")
    ax.set_title("Normalized context states")
    ax.set_xlabel("context step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(grid[1, 2:])
    actions = batch["normalized_action_chunks"][0]
    for dim in range(actions.shape[1]):
        ax.plot(actions[:, dim], marker="o", label=f"action[{dim}]")
    ax.set_title("Normalized future action chunk")
    ax.set_xlabel("future action step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Policy Batch Preview")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_json(path: Path, batch: dict[str, Any], stats: dict[str, Any], num_windows: int) -> None:
    payload = {
        "num_windows": num_windows,
        "batch_size": int(batch["observation_images"].shape[0]),
        "observation_images_shape": list(batch["observation_images"].shape),
        "observation_states_shape": list(batch["observation_states"].shape),
        "action_chunks_shape": list(batch["action_chunks"].shape),
        "episode_index": batch["episode_index"].tolist(),
        "start_frame": batch["start_frame"].tolist(),
        "state_mean": stats["state_mean"].astype(float).tolist(),
        "state_std": stats["state_std"].astype(float).tolist(),
        "action_mean": stats["action_mean"].astype(float).tolist(),
        "action_std": stats["action_std"].astype(float).tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_text_report(path: Path, batch: dict[str, Any], num_windows: int, figure_path: Path) -> None:
    lines = [
        "# Policy Batch Preparation",
        "",
        f"Figure: `{figure_path}`",
        "",
        f"- available training windows: `{num_windows}`",
        f"- batch observation image shape: `{tuple(batch['observation_images'].shape)}`",
        f"- batch observation state shape: `{tuple(batch['observation_states'].shape)}`",
        f"- batch action chunk shape: `{tuple(batch['action_chunks'].shape)}`",
        "",
        "The batch layout represents sequence learning: several context observations are used to predict a chunk of future actions.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(path: Path, batch: dict[str, Any], num_windows: int, figure_path: Path, text_report_path: Path, json_path: Path) -> None:
    lines = [
        f"num_windows: {num_windows}",
        f"batch_size: {batch['observation_images'].shape[0]}",
        f"context_frames: {batch['observation_images'].shape[1]}",
        f"action_horizon: {batch['action_chunks'].shape[1]}",
        f"observation_images_shape: {tuple(batch['observation_images'].shape)}",
        f"observation_states_shape: {tuple(batch['observation_states'].shape)}",
        f"action_chunks_shape: {tuple(batch['action_chunks'].shape)}",
        f"figure_path: {figure_path}",
        f"text_report: {text_report_path}",
        f"json_report: {json_path}",
        "note: The policy batch step prepares context-window and future-action-chunk tensors for policy learning.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    dataset_config_path = resolve_project_path(config_path, config["inputs"]["dataset_config"])
    dataset_config, episodes = load_mock_episodes(dataset_config_path)

    batch_cfg = config["batch"]
    windows = make_windows(
        episodes,
        context_frames=int(batch_cfg["context_frames"]),
        action_horizon=int(batch_cfg["action_horizon"]),
        stride=int(batch_cfg["stride"]),
    )
    if not windows:
        raise ValueError("No policy windows available. Reduce context_frames/action_horizon or increase episode length.")

    state_mean, state_std = compute_norm_stats([episode.observation_state for episode in episodes])
    action_mean, action_std = compute_norm_stats([episode.action for episode in episodes])
    batch = build_batch(
        windows,
        batch_size=int(batch_cfg["batch_size"]),
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )
    stats = {"state_mean": state_mean, "state_std": state_std, "action_mean": action_mean, "action_std": action_std}

    figure_dir = resolve_output_dir(config_path, config["output"]["figure_dir"])
    log_dir = resolve_output_dir(config_path, config["output"]["log_dir"])
    prefix = config["output"]["output_prefix"]
    figure_path = figure_dir / f"{prefix}.png"
    text_report_path = log_dir / f"{prefix}.txt"
    json_path = log_dir / f"{prefix}.json"
    summary_path = log_dir / "policy_batch_summary.txt"

    save_figure(figure_path, batch)
    write_text_report(text_report_path, batch, len(windows), figure_path)
    write_json(json_path, batch, stats, len(windows))
    write_summary(summary_path, batch, len(windows), figure_path, text_report_path, json_path)

    print(f"Saved policy batch preview to {figure_path}")
    print(f"Wrote text report to {text_report_path}")
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote policy batch summary to {summary_path}")


if __name__ == "__main__":
    main()
