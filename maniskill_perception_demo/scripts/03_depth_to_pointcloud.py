"""Convert a ManiSkill RGB-D observation into a raw camera-frame point cloud."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

_DLL_DIRECTORY_HANDLES: list[Any] = []


def configure_windows_runtime() -> None:
    """Make Windows DLL loading robust for torch + conda-forge robotics deps."""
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

import torch as _torch  # noqa: F401  Load torch DLLs before ManiSkill on Windows.

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/pickcube_rgbd.yaml",
        help="Path to the RGB-D capture config.",
    )
    parser.add_argument(
        "--camera",
        default="base_camera",
        help="Camera name inside obs['sensor_data'] and obs['sensor_param'].",
    )
    parser.add_argument(
        "--min-depth",
        type=float,
        default=0.05,
        help="Minimum valid metric depth in meters.",
    )
    parser.add_argument(
        "--max-depth",
        type=float,
        default=10.0,
        help="Maximum valid metric depth in meters.",
    )
    parser.add_argument(
        "--max-preview-points",
        type=int,
        default=8000,
        help="Maximum number of points drawn in the preview figure.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_output_dir(config_path: Path, configured_dir: str) -> Path:
    output_dir = Path(configured_dir)
    if not output_dir.is_absolute():
        output_dir = config_path.parent.parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def unwrap_reset(reset_result: Any) -> Any:
    if isinstance(reset_result, tuple):
        return reset_result[0]
    return reset_result


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def squeeze_batch(value: Any) -> np.ndarray:
    arr = to_numpy(value)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def squeeze_camera_matrix(value: Any) -> np.ndarray:
    arr = to_numpy(value)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def normalize_rgb(rgb: Any) -> np.ndarray:
    arr = squeeze_batch(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max(initial=0) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def normalize_depth_meters(depth: Any) -> np.ndarray:
    arr = squeeze_batch(depth)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    arr = arr.astype(np.float32)
    if np.issubdtype(to_numpy(depth).dtype, np.integer):
        arr = arr / 1000.0
    return arr


def camera_frame_pointcloud(
    depth_m: np.ndarray,
    rgb: np.ndarray,
    intrinsic: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project depth pixels into 3D points in OpenCV camera coordinates."""
    height, width = depth_m.shape
    fx = float(intrinsic[0, 0])
    fy = float(intrinsic[1, 1])
    cx = float(intrinsic[0, 2])
    cy = float(intrinsic[1, 2])

    u, v = np.meshgrid(np.arange(width), np.arange(height))
    z = depth_m
    x = (u.astype(np.float32) - cx) * z / fx
    y = (v.astype(np.float32) - cy) * z / fy

    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    colors = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    valid = np.isfinite(points).all(axis=1) & (z.reshape(-1) >= min_depth) & (z.reshape(-1) <= max_depth)
    return points[valid], colors[valid], valid.reshape(height, width)


def write_pointcloud(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    o3d.io.write_point_cloud(str(path), cloud)


def save_preview(path: Path, points: np.ndarray, colors: np.ndarray, max_points: int) -> None:
    if points.shape[0] == 0:
        raise ValueError("Cannot draw a point cloud preview with zero valid points.")

    if points.shape[0] > max_points:
        rng = np.random.default_rng(42)
        indices = rng.choice(points.shape[0], size=max_points, replace=False)
        points = points[indices]
        colors = colors[indices]

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 2], -points[:, 1], c=colors, s=0.4, linewidths=0)
    ax.set_xlabel("X camera (m)")
    ax.set_ylabel("Z depth (m)")
    ax.set_zlabel("-Y camera (m)")
    ax.view_init(elev=20, azim=-70)
    ax.set_box_aspect((1, 1, 0.6))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_summary(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_env(gym: Any, env_cfg: dict[str, Any]) -> Any:
    return gym.make(
        env_cfg["env_id"],
        obs_mode=env_cfg["obs_mode"],
        control_mode=env_cfg["control_mode"],
        render_mode=env_cfg.get("render_mode"),
        render_backend=env_cfg.get("render_backend", "gpu"),
        num_envs=env_cfg.get("num_envs", 1),
    )


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)

    env_cfg = config["env"]
    output_cfg = config["output"]
    pointcloud_dir = resolve_output_dir(config_path, output_cfg["pointcloud_dir"])
    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])

    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  Required for ManiSkill env registration.

    env = make_env(gym, env_cfg)
    try:
        obs = unwrap_reset(env.reset(seed=env_cfg.get("seed")))
        camera_data = obs["sensor_data"][args.camera]
        camera_param = obs["sensor_param"][args.camera]

        rgb = normalize_rgb(camera_data["rgb"])
        depth_m = normalize_depth_meters(camera_data["depth"])
        intrinsic = squeeze_camera_matrix(camera_param["intrinsic_cv"]).astype(np.float32)

        points, colors, valid_mask = camera_frame_pointcloud(
            depth_m=depth_m,
            rgb=rgb,
            intrinsic=intrinsic,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
        )

        ply_path = pointcloud_dir / f"{args.camera}_raw_pointcloud.ply"
        npz_path = pointcloud_dir / f"{args.camera}_raw_pointcloud.npz"
        preview_path = figure_dir / f"{args.camera}_raw_pointcloud_preview.png"
        summary_path = log_dir / "pointcloud_summary.txt"

        write_pointcloud(ply_path, points, colors)
        np.savez_compressed(
            npz_path,
            points=points.astype(np.float32),
            colors=colors.astype(np.float32),
            intrinsic=intrinsic.astype(np.float32),
            valid_mask=valid_mask,
        )
        save_preview(preview_path, points, colors, args.max_preview_points)

        summary = [
            f"env_id: {env_cfg['env_id']}",
            f"obs_mode: {env_cfg['obs_mode']}",
            f"camera: {args.camera}",
            f"rgb_shape: {tuple(rgb.shape)}",
            f"depth_shape: {tuple(depth_m.shape)}",
            f"intrinsic_cv: {intrinsic.tolist()}",
            f"depth_min_m: {float(np.nanmin(depth_m)):.6f}",
            f"depth_max_m: {float(np.nanmax(depth_m)):.6f}",
            f"valid_depth_range_m: [{args.min_depth}, {args.max_depth}]",
            f"valid_points: {points.shape[0]}",
            f"ply_path: {ply_path}",
            f"npz_path: {npz_path}",
            f"preview_path: {preview_path}",
            "coordinate_frame: OpenCV camera frame, x right, y down, z forward",
        ]
        write_summary(summary_path, summary)

        print(f"Saved point cloud to {ply_path}")
        print(f"Saved preview to {preview_path}")
        print(f"Wrote summary to {summary_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
