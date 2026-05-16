"""Crop and downsample the raw point cloud to a workspace region."""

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
import open3d as o3d
import yaml


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-npz",
        default=str(project_dir / "results" / "pointclouds" / "base_camera_raw_pointcloud.npz"),
        help="Raw point cloud NPZ file.",
    )
    parser.add_argument(
        "--bounds-config",
        default=str(project_dir / "configs" / "workspace_bounds.yaml"),
        help="Workspace crop and downsampling config.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_dir / "results" / "pointclouds"),
        help="Directory for cropped point cloud outputs.",
    )
    parser.add_argument(
        "--figure-dir",
        default=str(project_dir / "results" / "figures"),
        help="Directory for preview figure outputs.",
    )
    parser.add_argument(
        "--log-dir",
        default=str(project_dir / "results" / "logs"),
        help="Directory for text summaries.",
    )
    parser.add_argument(
        "--max-preview-points",
        type=int,
        default=8000,
        help="Maximum number of points drawn in each preview.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return cloud


def cloud_to_arrays(cloud: o3d.geometry.PointCloud) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(cloud.points).astype(np.float32)
    colors = np.asarray(cloud.colors).astype(np.float32)
    return points, colors


def workspace_mask(points: np.ndarray, bounds: dict[str, float]) -> np.ndarray:
    return (
        (points[:, 0] >= bounds["x_min"])
        & (points[:, 0] <= bounds["x_max"])
        & (points[:, 1] >= bounds["y_min"])
        & (points[:, 1] <= bounds["y_max"])
        & (points[:, 2] >= bounds["z_min"])
        & (points[:, 2] <= bounds["z_max"])
    )


def save_preview(
    path: Path,
    raw_points: np.ndarray,
    raw_colors: np.ndarray,
    cropped_points: np.ndarray,
    cropped_colors: np.ndarray,
    max_points: int,
) -> None:
    def sample(points: np.ndarray, colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if points.shape[0] <= max_points:
            return points, colors
        rng = np.random.default_rng(42)
        indices = rng.choice(points.shape[0], size=max_points, replace=False)
        return points[indices], colors[indices]

    raw_points, raw_colors = sample(raw_points, raw_colors)
    cropped_points, cropped_colors = sample(cropped_points, cropped_colors)

    fig = plt.figure(figsize=(12, 5))
    specs = [
        ("Raw camera point cloud", raw_points, raw_colors),
        ("Workspace crop", cropped_points, cropped_colors),
    ]
    for index, (title, points, colors) in enumerate(specs, start=1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        if points.shape[0] > 0:
            ax.scatter(points[:, 0], points[:, 2], -points[:, 1], c=colors, s=0.4, linewidths=0)
        ax.set_title(title)
        ax.set_xlabel("X camera (m)")
        ax.set_ylabel("Z depth (m)")
        ax.set_zlabel("-Y camera (m)")
        ax.view_init(elev=20, azim=-70)
        ax.set_box_aspect((1, 1, 0.6))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_summary(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_npz = Path(args.input_npz).resolve()
    bounds_config = Path(args.bounds_config).resolve()
    output_dir = ensure_dir(Path(args.output_dir).resolve())
    figure_dir = ensure_dir(Path(args.figure_dir).resolve())
    log_dir = ensure_dir(Path(args.log_dir).resolve())

    if not input_npz.exists():
        raise FileNotFoundError(f"Missing raw point cloud NPZ. Run 03_depth_to_pointcloud.py first: {input_npz}")

    data = np.load(input_npz)
    points = data["points"].astype(np.float32)
    colors = data["colors"].astype(np.float32)
    config = load_yaml(bounds_config)
    bounds = config["workspace"]
    pointcloud_cfg = config["pointcloud"]

    finite_mask = np.isfinite(points).all(axis=1)
    if pointcloud_cfg.get("remove_invalid_depth", True):
        finite_mask &= points[:, 2] > 0
    if "max_depth" in pointcloud_cfg:
        finite_mask &= points[:, 2] <= float(pointcloud_cfg["max_depth"])

    filtered_points = points[finite_mask]
    filtered_colors = colors[finite_mask]
    crop_mask = workspace_mask(filtered_points, bounds)
    cropped_points = filtered_points[crop_mask]
    cropped_colors = filtered_colors[crop_mask]

    if cropped_points.shape[0] == 0:
        raise ValueError("Workspace crop produced zero points. Check workspace_bounds.yaml.")

    cropped_cloud = make_cloud(cropped_points, cropped_colors)
    voxel_size = float(pointcloud_cfg.get("voxel_size", 0.0))
    if voxel_size > 0:
        downsampled_cloud = cropped_cloud.voxel_down_sample(voxel_size=voxel_size)
    else:
        downsampled_cloud = cropped_cloud
    downsampled_points, downsampled_colors = cloud_to_arrays(downsampled_cloud)

    cropped_ply = output_dir / "base_camera_workspace_cropped.ply"
    downsampled_ply = output_dir / "base_camera_workspace_downsampled.ply"
    cropped_npz = output_dir / "base_camera_workspace_cropped.npz"
    preview_path = figure_dir / "base_camera_workspace_crop_preview.png"
    summary_path = log_dir / "workspace_crop_summary.txt"

    o3d.io.write_point_cloud(str(cropped_ply), cropped_cloud)
    o3d.io.write_point_cloud(str(downsampled_ply), downsampled_cloud)
    np.savez_compressed(
        cropped_npz,
        cropped_points=cropped_points.astype(np.float32),
        cropped_colors=cropped_colors.astype(np.float32),
        downsampled_points=downsampled_points.astype(np.float32),
        downsampled_colors=downsampled_colors.astype(np.float32),
        crop_bounds=np.array(
            [
                bounds["x_min"],
                bounds["x_max"],
                bounds["y_min"],
                bounds["y_max"],
                bounds["z_min"],
                bounds["z_max"],
            ],
            dtype=np.float32,
        ),
    )
    save_preview(preview_path, points, colors, downsampled_points, downsampled_colors, args.max_preview_points)

    summary = [
        f"input_npz: {input_npz}",
        f"bounds_config: {bounds_config}",
        f"coordinate_frame: {config.get('coordinate_frame', 'OpenCV camera frame')}",
        f"input_points: {points.shape[0]}",
        f"finite_depth_filtered_points: {filtered_points.shape[0]}",
        f"cropped_points: {cropped_points.shape[0]}",
        f"downsampled_points: {downsampled_points.shape[0]}",
        f"voxel_size_m: {voxel_size}",
        f"x_range_m: [{bounds['x_min']}, {bounds['x_max']}]",
        f"y_range_m: [{bounds['y_min']}, {bounds['y_max']}]",
        f"z_range_m: [{bounds['z_min']}, {bounds['z_max']}]",
        f"cropped_ply: {cropped_ply}",
        f"downsampled_ply: {downsampled_ply}",
        f"cropped_npz: {cropped_npz}",
        f"preview_path: {preview_path}",
    ]
    write_summary(summary_path, summary)

    print(f"Saved cropped point cloud to {cropped_ply}")
    print(f"Saved downsampled point cloud to {downsampled_ply}")
    print(f"Saved crop preview to {preview_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
