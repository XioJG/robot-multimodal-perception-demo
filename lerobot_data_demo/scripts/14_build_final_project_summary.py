"""Build the final project summary across ManiSkill and LeRobot demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from mock_lerobot_dataset import load_yaml, resolve_output_dir, resolve_project_path


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "final_project_summary.yaml"),
        help="Final summary config.",
    )
    return parser.parse_args()


def parse_key_value(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def require_inputs(paths: dict[str, Path]) -> None:
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing final summary inputs. Run the perception and LeRobot data pipelines first:\n" + "\n".join(missing))


def save_pipeline_map(path: Path) -> None:
    steps = list(range(1, 15))
    labels = [
        "repo/env",
        "obs/action",
        "RGB-D->PCD",
        "workspace",
        "object cloud",
        "center",
        "GT eval",
        "visual summary",
        "grasp vector",
        "dataset",
        "alignment",
        "input bridge",
        "policy batch",
        "final report",
    ]
    colors = ["#4C78A8"] * 9 + ["#F58518"] * 5

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(steps, [1] * len(steps), color=colors)
    for step, label in zip(steps, labels):
        ax.text(step, 0.52, f"S{step}\n{label}", ha="center", va="center", fontsize=8, color="white")
    ax.set_ylim(0, 1.25)
    ax.set_xticks(steps)
    ax.set_yticks([])
    ax.set_xlabel("pipeline step")
    ax.set_title("Robot multimodal perception project pipeline")
    ax.text(3.5, 1.12, "ManiSkill perception and grasp geometry", ha="center", fontsize=10)
    ax.text(11.5, 1.12, "LeRobot data and policy-input preparation", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_text_report(path: Path, figure_path: Path, metrics: dict[str, dict[str, str]]) -> None:
    maniskill = metrics["maniskill_summary"]
    grasping = metrics["grasping_summary"]
    dataset = metrics["dataset_summary"]
    batch = metrics["batch_summary"]

    lines = [
        "# Final Project Summary",
        "",
        f"Pipeline figure: `{figure_path}`",
        "",
        "## What Was Built",
        "",
        "This project builds a two-stage robot learning demo:",
        "",
        "1. ManiSkill RGB-D perception pipeline for PickCube.",
        "2. LeRobot-style data inspection and policy-input preparation.",
        "",
        "## ManiSkill Results",
        "",
        f"- valid RGB-D point cloud points: `{maniskill.get('valid_points', 'unknown')}`",
        f"- workspace cropped points: `{maniskill.get('cropped_points', 'unknown')}`",
        f"- extracted object points: `{maniskill.get('object_points', 'unknown')}`",
        f"- best center method: `{maniskill.get('best_method_by_camera_error', 'unknown')}`",
        f"- best center error: `{maniskill.get('best_camera_error_mm', 'unknown')} mm`",
        f"- TCP to object distance: `{grasping.get('object_distance_mm', 'unknown')} mm`",
        f"- TCP to approach distance: `{grasping.get('approach_distance_mm', 'unknown')} mm`",
        "",
        "## LeRobot-Style Data Results",
        "",
        f"- episodes: `{dataset.get('num_episodes', 'unknown')}`",
        f"- frames per episode: `{dataset.get('frames_per_episode', 'unknown')}`",
        f"- image shape: `{dataset.get('image_shape', 'unknown')}`",
        f"- state dim: `{dataset.get('state_dim', 'unknown')}`",
        f"- action dim: `{dataset.get('action_dim', 'unknown')}`",
        f"- policy batch image shape: `{batch.get('observation_images_shape', 'unknown')}`",
        f"- policy batch action chunk shape: `{batch.get('action_chunks_shape', 'unknown')}`",
        "",
        "## Current Boundary",
        "",
        "The project demonstrates perception, geometry, dataset inspection, and policy-input preparation. It does not yet train or deploy a closed-loop robot policy.",
        "",
        "## Natural Next Steps",
        "",
        "- Replace mock LeRobot data with a real downloaded dataset.",
        "- Train a small behavior cloning baseline.",
        "- Execute the clipped delta action inside ManiSkill and measure closed-loop improvement.",
        "- Replace supervised object extraction with segmentation or learned perception.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, figure_path: Path, text_report_path: Path, metrics: dict[str, dict[str, str]]) -> None:
    payload: dict[str, Any] = {
        "pipeline_figure": str(figure_path),
        "text_report": str(text_report_path),
        "metrics": metrics,
        "status": "final summary completed",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(path: Path, figure_path: Path, text_report_path: Path, json_path: Path, metrics: dict[str, dict[str, str]]) -> None:
    lines = [
        f"pipeline_figure: {figure_path}",
        f"text_report: {text_report_path}",
        f"json_report: {json_path}",
        f"best_center_error_mm: {metrics['maniskill_summary'].get('best_camera_error_mm', 'unknown')}",
        f"tcp_to_object_distance_mm: {metrics['grasping_summary'].get('object_distance_mm', 'unknown')}",
        f"num_episodes: {metrics['dataset_summary'].get('num_episodes', 'unknown')}",
        f"policy_batch_shape: {metrics['batch_summary'].get('observation_images_shape', 'unknown')}",
        "note: The final summary consolidates the robot multimodal perception and data-learning demo.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    input_paths = {name: resolve_project_path(config_path, value) for name, value in config["inputs"].items()}
    require_inputs(input_paths)

    metrics = {name: parse_key_value(path) for name, path in input_paths.items()}
    figure_dir = resolve_output_dir(config_path, config["output"]["figure_dir"])
    log_dir = resolve_output_dir(config_path, config["output"]["log_dir"])
    prefix = config["output"]["output_prefix"]

    figure_path = figure_dir / f"{prefix}_pipeline_map.png"
    text_report_path = log_dir / f"{prefix}_report.txt"
    json_path = log_dir / f"{prefix}.json"
    summary_path = log_dir / f"{prefix}.txt"

    save_pipeline_map(figure_path)
    write_text_report(text_report_path, figure_path, metrics)
    write_json(json_path, figure_path, text_report_path, metrics)
    write_summary(summary_path, figure_path, text_report_path, json_path, metrics)

    print(f"Saved final pipeline figure to {figure_path}")
    print(f"Wrote final text report to {text_report_path}")
    print(f"Wrote final JSON report to {json_path}")
    print(f"Wrote final summary to {summary_path}")


if __name__ == "__main__":
    main()
