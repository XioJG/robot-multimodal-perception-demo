"""Create a visual summary of the RGB-D perception pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

_DLL_DIRECTORY_HANDLES: list[Any] = []


def configure_windows_runtime() -> None:
    """Make Windows DLL loading robust for conda-forge robotics deps."""
    if os.name != "nt":
        return

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env_root = Path(sys.executable).resolve().parent
    candidate_dirs = [
        env_root / "Library" / "bin",
        env_root / "Lib" / "site-packages" / "torch" / "lib",
    ]
    for candidate_dir in candidate_dirs:
        if not candidate_dir.exists():
            continue
        os.environ["PATH"] = f"{candidate_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        if hasattr(os, "add_dll_directory"):
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(candidate_dir)))


configure_windows_runtime()

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "visualization_summary.yaml"),
        help="Visualization summary config.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(config_path: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    if path.is_absolute():
        return path
    return config_path.parent.parent / path


def resolve_output_dir(config_path: Path, configured_dir: str) -> Path:
    output_dir = resolve_project_path(config_path, configured_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def require_paths(paths: dict[str, Path]) -> None:
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required visualization inputs. Run the perception pipeline first:\n" + "\n".join(missing))


def parse_key_value_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in raw_line:
            continue
        key, value = raw_line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def read_comparison_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sample_points(points: np.ndarray, colors: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if points.shape[0] <= max_points:
        return points, colors
    rng = np.random.default_rng(42)
    indices = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[indices], colors[indices]


def plot_camera_cloud(
    ax: Any,
    points: np.ndarray,
    colors: np.ndarray,
    title: str,
    centers: dict[str, tuple[np.ndarray, str, str]] | None = None,
    point_size: float = 0.6,
) -> None:
    ax.scatter(points[:, 0], points[:, 2], -points[:, 1], c=colors, s=point_size, linewidths=0)
    if centers:
        for label, (center, color, marker) in centers.items():
            ax.scatter(center[0], center[2], -center[1], c=color, marker=marker, s=70, label=label)
        ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("X camera (m)")
    ax.set_ylabel("Z depth (m)")
    ax.set_zlabel("-Y camera (m)")
    ax.view_init(elev=20, azim=-70)
    ax.set_box_aspect((1, 1, 0.65))


def create_summary_figure(
    path: Path,
    rgb_path: Path,
    depth_path: Path,
    workspace_data: np.lib.npyio.NpzFile,
    object_data: np.lib.npyio.NpzFile,
    center_data: np.lib.npyio.NpzFile,
    comparison_rows: list[dict[str, str]],
    metrics: dict[str, str],
    max_workspace_points: int,
    max_object_points: int,
) -> None:
    rgb = mpimg.imread(rgb_path)
    depth = mpimg.imread(depth_path)

    workspace_points = workspace_data["cropped_points"].astype(np.float32)
    workspace_colors = workspace_data["cropped_colors"].astype(np.float32)
    object_points = object_data["object_points"].astype(np.float32)
    object_colors = object_data["object_colors"].astype(np.float32)
    preferred_method = str(center_data["preferred_method"])
    preferred_center = center_data["preferred_center_camera"].astype(np.float32)
    gt_center = center_data["gt_center_camera"].astype(np.float32)

    workspace_points, workspace_colors = sample_points(workspace_points, workspace_colors, max_workspace_points)
    object_points_plot, object_colors_plot = sample_points(object_points, object_colors, max_object_points)

    methods = [row["method"].replace("_center", "").replace("_", "\n") for row in comparison_rows]
    errors = [float(row["camera_error_l2_mm"]) for row in comparison_rows]
    colors = ["#E45756" if row["method"] == preferred_method else "#4C78A8" for row in comparison_rows]

    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(2, 3, 1)
    ax.imshow(rgb)
    ax.set_title("RGB observation")
    ax.axis("off")

    ax = fig.add_subplot(2, 3, 2)
    ax.imshow(depth)
    ax.set_title("Depth visualization")
    ax.axis("off")

    ax = fig.add_subplot(2, 3, 3, projection="3d")
    plot_camera_cloud(
        ax,
        workspace_points,
        workspace_colors,
        "Workspace cloud",
        centers={
            "GT center": (gt_center, "cyan", "x"),
            "estimated": (preferred_center, "yellow", "o"),
        },
        point_size=0.5,
    )

    ax = fig.add_subplot(2, 3, 4, projection="3d")
    plot_camera_cloud(
        ax,
        object_points_plot,
        object_colors_plot,
        "Object cloud + estimated center",
        centers={
            "GT center": (gt_center, "cyan", "x"),
            preferred_method: (preferred_center, "yellow", "o"),
        },
        point_size=8.0,
    )

    ax = fig.add_subplot(2, 3, 5)
    bars = ax.bar(methods, errors, color=colors)
    ax.set_title("Center error")
    ax.set_ylabel("Camera L2 error (mm)")
    ax.grid(axis="y", alpha=0.25)
    for bar, error in zip(bars, errors):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{error:.2f}", ha="center", va="bottom", fontsize=8)

    ax = fig.add_subplot(2, 3, 6)
    ax.axis("off")
    text = "\n".join(
        [
            "Pipeline summary",
            "",
            f"Raw points: {metrics.get('valid_points', 'unknown')}",
            f"Workspace points: {metrics.get('cropped_points', 'unknown')}",
            f"Object points: {metrics.get('object_points', 'unknown')}",
            f"Preferred method: {metrics.get('preferred_method', preferred_method)}",
            f"Best method: {metrics.get('best_method_by_camera_error', 'unknown')}",
            f"Best error: {metrics.get('best_camera_error_mm', 'unknown')} mm",
            "",
            "Coordinate frame:",
            "OpenCV camera frame",
            "x right, y down, z forward",
        ]
    )
    ax.text(0.02, 0.98, text, va="top", ha="left", fontsize=12, family="monospace")

    fig.suptitle("Robot Multimodal Perception Pipeline: RGB-D to Object Center", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_text_report(path: Path, figure_path: Path, comparison_rows: list[dict[str, str]], metrics: dict[str, str]) -> None:
    lines = [
        "# Perception Pipeline Visualization",
        "",
        f"Summary figure: `{figure_path}`",
        "",
        "## Pipeline",
        "",
        "```text",
        "RGB-D observation",
        "  -> raw point cloud",
        "  -> workspace crop / downsample",
        "  -> object point cloud extraction",
        "  -> object center estimation",
        "  -> ground-truth comparison",
        "```",
        "",
        "## Key Metrics",
        "",
        f"- raw valid points: `{metrics.get('valid_points', 'unknown')}`",
        f"- workspace cropped points: `{metrics.get('cropped_points', 'unknown')}`",
        f"- object points: `{metrics.get('object_points', 'unknown')}`",
        f"- preferred method: `{metrics.get('preferred_method', 'unknown')}`",
        f"- best method by camera error: `{metrics.get('best_method_by_camera_error', 'unknown')}`",
        f"- best camera error: `{metrics.get('best_camera_error_mm', 'unknown')} mm`",
        "",
        "## Method Ranking",
        "",
        "| method | camera L2 error mm | world L2 error mm |",
        "|---|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(f"| {row['method']} | {row['camera_error_l2_mm']} | {row['world_error_l2_mm']} |")
    lines.extend(
        [
            "",
            "This visualization does not create a new perception algorithm. It packages the perception pipeline into a single visual result for review and presentation.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, figure_path: Path, report_path: Path, comparison_rows: list[dict[str, str]], metrics: dict[str, str]) -> None:
    payload = {
        "figure_path": str(figure_path),
        "text_report_path": str(report_path),
        "metrics": metrics,
        "method_ranking": comparison_rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(path: Path, figure_path: Path, report_path: Path, json_path: Path, metrics: dict[str, str]) -> None:
    lines = [
        f"summary_figure: {figure_path}",
        f"text_report: {report_path}",
        f"json_report: {json_path}",
        f"valid_points: {metrics.get('valid_points', 'unknown')}",
        f"cropped_points: {metrics.get('cropped_points', 'unknown')}",
        f"object_points: {metrics.get('object_points', 'unknown')}",
        f"preferred_method: {metrics.get('preferred_method', 'unknown')}",
        f"best_method_by_camera_error: {metrics.get('best_method_by_camera_error', 'unknown')}",
        f"best_camera_error_mm: {metrics.get('best_camera_error_mm', 'unknown')}",
        "note: The visualization step packages the perception pipeline into a visual summary.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    input_cfg = config["inputs"]
    output_cfg = config["output"]
    vis_cfg = config["visualization"]

    input_paths = {name: resolve_project_path(config_path, value) for name, value in input_cfg.items()}
    require_paths(input_paths)

    pointcloud_summary = parse_key_value_file(input_paths["pointcloud_summary"])
    workspace_summary = parse_key_value_file(input_paths["workspace_summary"])
    object_summary = parse_key_value_file(input_paths["object_summary"])
    center_summary = parse_key_value_file(input_paths["center_summary"])
    gt_summary = parse_key_value_file(input_paths["gt_summary"])
    metrics = {
        **pointcloud_summary,
        **workspace_summary,
        **object_summary,
        **center_summary,
        **gt_summary,
    }

    workspace_data = np.load(input_paths["workspace_npz"])
    object_data = np.load(input_paths["object_npz"])
    center_data = np.load(input_paths["center_estimate_npz"])
    comparison_rows = read_comparison_csv(input_paths["gt_comparison_csv"])

    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])
    prefix = output_cfg["output_prefix"]

    figure_path = figure_dir / f"{prefix}.png"
    text_report_path = log_dir / f"{prefix}_report.txt"
    json_path = log_dir / f"{prefix}.json"
    summary_path = log_dir / f"{prefix}.txt"

    create_summary_figure(
        figure_path,
        input_paths["rgb_image"],
        input_paths["depth_image"],
        workspace_data,
        object_data,
        center_data,
        comparison_rows,
        metrics,
        max_workspace_points=int(vis_cfg["max_workspace_points"]),
        max_object_points=int(vis_cfg["max_object_points"]),
    )
    write_text_report(text_report_path, figure_path, comparison_rows, metrics)
    write_json(json_path, figure_path, text_report_path, comparison_rows, metrics)
    write_summary(summary_path, figure_path, text_report_path, json_path, metrics)

    print(f"Saved perception summary figure to {figure_path}")
    print(f"Wrote text report to {text_report_path}")
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
