"""Estimate the object center from the object point cloud."""

from __future__ import annotations

import argparse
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

import matplotlib.pyplot as plt
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "center_estimation.yaml"),
        help="Object center estimation config.",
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


def extrinsic_3x4_to_matrix(extrinsic_cv: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :4] = extrinsic_cv.astype(np.float32)
    return matrix


def camera_point_to_world(point_camera: np.ndarray, extrinsic_cv: np.ndarray) -> np.ndarray:
    world_to_camera = extrinsic_3x4_to_matrix(extrinsic_cv)
    camera_to_world = np.linalg.inv(world_to_camera)
    point_h = np.concatenate([point_camera.astype(np.float32), np.array([1.0], dtype=np.float32)])
    return (camera_to_world @ point_h)[:3].astype(np.float32)


def estimate_centers(points: np.ndarray, low: float, high: float) -> dict[str, np.ndarray]:
    min_xyz = points.min(axis=0)
    max_xyz = points.max(axis=0)
    lower = np.percentile(points, low, axis=0)
    upper = np.percentile(points, high, axis=0)
    trimmed_mask = np.all((points >= lower) & (points <= upper), axis=1)
    trimmed_points = points[trimmed_mask] if trimmed_mask.any() else points

    return {
        "mean_center": points.mean(axis=0),
        "median_center": np.median(points, axis=0),
        "aabb_center": (min_xyz + max_xyz) / 2.0,
        "trimmed_mean_center": trimmed_points.mean(axis=0),
        "percentile_box_center": (lower + upper) / 2.0,
    }


def save_preview(path: Path, points: np.ndarray, colors: np.ndarray, estimates: dict[str, np.ndarray], preferred: str) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 2], -points[:, 1], c=colors, s=10.0, linewidths=0)

    markers = {
        "mean_center": ("o", "cyan"),
        "median_center": ("^", "magenta"),
        "aabb_center": ("x", "yellow"),
        "trimmed_mean_center": ("s", "lime"),
        "percentile_box_center": ("D", "white"),
    }
    for name, center in estimates.items():
        marker, color = markers[name]
        size = 90 if name == preferred else 45
        ax.scatter(center[0], center[2], -center[1], marker=marker, c=color, s=size, label=name)

    ax.set_title("Object center estimates")
    ax.set_xlabel("X camera (m)")
    ax.set_ylabel("Z depth (m)")
    ax.set_zlabel("-Y camera (m)")
    ax.view_init(elev=20, azim=-70)
    ax.set_box_aspect((1, 1, 0.7))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_summary(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)

    input_npz = resolve_project_path(config_path, config["object_pointcloud"]["input_npz"])
    if not input_npz.exists():
        raise FileNotFoundError(f"Missing object point cloud. Run 05_extract_object_pointcloud.py first: {input_npz}")

    data = np.load(input_npz)
    points = data["object_points"].astype(np.float32)
    colors = data["object_colors"].astype(np.float32)
    gt_center_camera = data.get("object_center_camera")
    gt_center_world = data.get("object_center_world")
    extrinsic_cv = data.get("extrinsic_cv")

    if points.shape[0] == 0:
        raise ValueError("Cannot estimate a center from zero object points.")

    estimation_cfg = config["estimation"]
    estimates = estimate_centers(
        points,
        low=float(estimation_cfg["trimmed_percentile_low"]),
        high=float(estimation_cfg["trimmed_percentile_high"]),
    )
    preferred_method = config["object_pointcloud"]["preferred_method"]
    if preferred_method not in estimates:
        raise ValueError(f"preferred_method={preferred_method!r} is not available.")
    preferred_camera = estimates[preferred_method].astype(np.float32)

    world_estimates: dict[str, np.ndarray] = {}
    if extrinsic_cv is not None:
        for name, center in estimates.items():
            world_estimates[name] = camera_point_to_world(center, extrinsic_cv)

    output_cfg = config["output"]
    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])
    pointcloud_dir = resolve_output_dir(config_path, output_cfg["pointcloud_dir"])
    prefix = output_cfg["output_prefix"]

    preview_path = figure_dir / f"{prefix}_preview.png"
    estimate_npz = pointcloud_dir / f"{prefix}.npz"
    summary_path = log_dir / "object_center_estimation_summary.txt"

    save_preview(preview_path, points, colors, estimates, preferred_method)

    np.savez_compressed(
        estimate_npz,
        object_points=points,
        object_colors=colors,
        preferred_method=np.array(preferred_method),
        preferred_center_camera=preferred_camera,
        mean_center=estimates["mean_center"].astype(np.float32),
        median_center=estimates["median_center"].astype(np.float32),
        aabb_center=estimates["aabb_center"].astype(np.float32),
        trimmed_mean_center=estimates["trimmed_mean_center"].astype(np.float32),
        percentile_box_center=estimates["percentile_box_center"].astype(np.float32),
        gt_center_camera=np.array([] if gt_center_camera is None else gt_center_camera, dtype=np.float32),
        gt_center_world=np.array([] if gt_center_world is None else gt_center_world, dtype=np.float32),
        extrinsic_cv=np.array([] if extrinsic_cv is None else extrinsic_cv, dtype=np.float32),
    )

    min_xyz = points.min(axis=0)
    max_xyz = points.max(axis=0)
    extent = max_xyz - min_xyz
    lines = [
        f"input_npz: {input_npz}",
        f"object_points: {points.shape[0]}",
        f"preferred_method: {preferred_method}",
        f"preferred_center_camera_xyz_m: {preferred_camera.tolist()}",
        f"point_min_camera_xyz_m: {min_xyz.tolist()}",
        f"point_max_camera_xyz_m: {max_xyz.tolist()}",
        f"point_extent_xyz_m: {extent.tolist()}",
    ]

    for name, center in estimates.items():
        lines.append(f"{name}_camera_xyz_m: {center.astype(np.float32).tolist()}")
        if gt_center_camera is not None:
            error = float(np.linalg.norm(center - gt_center_camera))
            lines.append(f"{name}_camera_error_to_gt_m: {error:.6f}")
        if name in world_estimates:
            lines.append(f"{name}_world_xyz_m: {world_estimates[name].tolist()}")
            if gt_center_world is not None:
                world_error = float(np.linalg.norm(world_estimates[name] - gt_center_world))
                lines.append(f"{name}_world_error_to_gt_m: {world_error:.6f}")

    if gt_center_camera is not None:
        lines.append(f"gt_center_camera_xyz_m: {gt_center_camera.astype(np.float32).tolist()}")
        lines.append(f"preferred_camera_error_to_gt_m: {float(np.linalg.norm(preferred_camera - gt_center_camera)):.6f}")
    if gt_center_world is not None:
        lines.append(f"gt_center_world_xyz_m: {gt_center_world.astype(np.float32).tolist()}")
    if extrinsic_cv is not None and preferred_method in world_estimates:
        lines.append(f"preferred_center_world_xyz_m: {world_estimates[preferred_method].tolist()}")
    lines.extend(
        [
            f"estimate_npz: {estimate_npz}",
            f"preview_path: {preview_path}",
            "note: The center-estimation step estimates object center from object-level point cloud geometry.",
        ]
    )
    write_summary(summary_path, lines)

    print(f"Saved center estimates to {estimate_npz}")
    print(f"Saved center preview to {preview_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
