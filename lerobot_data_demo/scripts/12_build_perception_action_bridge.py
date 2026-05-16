"""Build a LeRobot-style policy input example with structured perception features."""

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
        default=str(project_dir / "configs" / "perception_action_bridge.yaml"),
        help="Perception-to-action bridge config.",
    )
    return parser.parse_args()


def vector(values: list[float] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def build_policy_example(episode: object, grasping: dict[str, Any]) -> dict[str, Any]:
    frame_idx = len(episode.frame_index) // 2
    state = episode.observation_state[frame_idx].astype(np.float32)
    action = episode.action[frame_idx].astype(np.float32)

    perception_features = {
        "estimated_object_world_xyz_m": vector(grasping["estimated_object_world_xyz_m"]),
        "tcp_to_estimated_object_m": vector(grasping["tcp_to_estimated_object_m"]),
        "approach_target_world_xyz_m": vector(grasping["approach_target_world_xyz_m"]),
        "suggested_delta_position_m": vector(grasping["suggested_delta_position_m"]),
        "object_distance_m": np.array([float(grasping["object_distance_m"])], dtype=np.float32),
        "ready_to_close_gripper": np.array([float(grasping["ready_to_close_gripper"])], dtype=np.float32),
    }
    flat_perception = np.concatenate(list(perception_features.values())).astype(np.float32)

    return {
        "episode_index": int(episode.episode_index),
        "frame_index": int(frame_idx),
        "timestamp_s": float(episode.timestamp[frame_idx]),
        "task": episode.task,
        "image": episode.observation_image[frame_idx],
        "state": state,
        "action": action,
        "perception_features": perception_features,
        "flat_perception": flat_perception,
    }


def save_figure(path: Path, example: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(13, 5))
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(example["image"])
    ax.set_title("policy input: observation.image")
    ax.axis("off")

    ax = fig.add_subplot(1, 3, 2)
    state = example["state"]
    action = example["action"]
    x_state = np.arange(len(state))
    x_action = np.arange(len(action)) + len(state) + 1
    ax.bar(x_state, state, label="state", color="#4C78A8")
    ax.bar(x_action, action, label="action target", color="#E45756")
    ax.set_title("state and action target")
    ax.set_xlabel("dimension")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(1, 3, 3)
    flat = example["flat_perception"]
    ax.bar(np.arange(len(flat)), flat, color="#F58518")
    ax.set_title("structured perception features")
    ax.set_xlabel("feature dimension")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("LeRobot-style policy input with perception features")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def jsonable_example(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "episode_index": example["episode_index"],
        "frame_index": example["frame_index"],
        "timestamp_s": example["timestamp_s"],
        "task": example["task"],
        "observation_image_shape": list(example["image"].shape),
        "observation_state": example["state"].astype(float).tolist(),
        "action_target": example["action"].astype(float).tolist(),
        "perception_features": {key: value.astype(float).tolist() for key, value in example["perception_features"].items()},
        "flat_perception_shape": list(example["flat_perception"].shape),
        "flat_perception": example["flat_perception"].astype(float).tolist(),
    }


def write_text_report(path: Path, example: dict[str, Any], figure_path: Path) -> None:
    lines = [
        "# Perception-to-Action Bridge",
        "",
        f"Figure: `{figure_path}`",
        "",
        "Policy input example:",
        "",
        f"- observation.image shape: `{tuple(example['image'].shape)}`",
        f"- observation.state shape: `{tuple(example['state'].shape)}`",
        f"- structured perception shape: `{tuple(example['flat_perception'].shape)}`",
        f"- action target shape: `{tuple(example['action'].shape)}`",
        "",
        "This bridges the ManiSkill perception result into a LeRobot-style supervised-learning example: image/state/perception features are inputs, and action is the target.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(path: Path, example: dict[str, Any], figure_path: Path, text_report_path: Path, json_path: Path) -> None:
    lines = [
        f"episode_index: {example['episode_index']}",
        f"frame_index: {example['frame_index']}",
        f"timestamp_s: {example['timestamp_s']:.3f}",
        f"image_shape: {tuple(example['image'].shape)}",
        f"state_dim: {example['state'].shape[0]}",
        f"action_dim: {example['action'].shape[0]}",
        f"structured_perception_dim: {example['flat_perception'].shape[0]}",
        f"figure_path: {figure_path}",
        f"text_report: {text_report_path}",
        f"json_report: {json_path}",
        "note: The perception-to-action bridge shows how structured perception can become part of a policy input.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    dataset_config_path = resolve_project_path(config_path, config["inputs"]["dataset_config"])
    grasping_json_path = resolve_project_path(config_path, config["inputs"]["grasping_json"])
    if not grasping_json_path.exists():
        raise FileNotFoundError(f"Missing grasping JSON. Run 09_perception_for_grasping.py first: {grasping_json_path}")

    dataset_config, episodes = load_mock_episodes(dataset_config_path)
    grasping = json.loads(grasping_json_path.read_text(encoding="utf-8"))
    example = build_policy_example(episodes[0], grasping)

    figure_dir = resolve_output_dir(config_path, config["output"]["figure_dir"])
    log_dir = resolve_output_dir(config_path, config["output"]["log_dir"])
    prefix = config["output"]["output_prefix"]
    figure_path = figure_dir / f"{prefix}.png"
    text_report_path = log_dir / f"{prefix}.txt"
    json_path = log_dir / f"{prefix}.json"
    summary_path = log_dir / "perception_action_bridge_summary.txt"

    save_figure(figure_path, example)
    write_text_report(text_report_path, example, figure_path)
    json_path.write_text(json.dumps(jsonable_example(example), indent=2), encoding="utf-8")
    write_summary(summary_path, example, figure_path, text_report_path, json_path)

    print(f"Saved perception-action bridge figure to {figure_path}")
    print(f"Wrote text report to {text_report_path}")
    print(f"Wrote JSON example to {json_path}")
    print(f"Wrote perception-to-action bridge summary to {summary_path}")


if __name__ == "__main__":
    main()
