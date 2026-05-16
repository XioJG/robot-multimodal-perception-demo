"""Extract the PickCube object point cloud from the cropped workspace cloud."""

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
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-config",
        default=str(project_dir / "configs" / "pickcube_rgbd.yaml"),
        help="ManiSkill environment config.",
    )
    parser.add_argument(
        "--object-config",
        default=str(project_dir / "configs" / "object_extraction.yaml"),
        help="Object point cloud extraction config.",
    )
    parser.add_argument(
        "--max-preview-points",
        type=int,
        default=8000,
        help="Maximum number of workspace points drawn in the preview.",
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


def squeeze_camera_matrix(value: Any) -> np.ndarray:
    arr = to_numpy(value)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def squeeze_vector(value: Any) -> np.ndarray:
    arr = to_numpy(value)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def make_env(gym: Any, env_cfg: dict[str, Any], obs_mode: str) -> Any:
    return gym.make(
        env_cfg["env_id"],
        obs_mode=obs_mode,
        control_mode=env_cfg["control_mode"],
        render_mode=env_cfg.get("render_mode"),
        render_backend=env_cfg.get("render_backend", "gpu"),
        num_envs=env_cfg.get("num_envs", 1),
    )


def get_camera_extrinsic_cv(env_cfg: dict[str, Any], camera_name: str) -> np.ndarray:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  Required for ManiSkill env registration.

    env = make_env(gym, env_cfg, obs_mode="rgbd")
    try:
        obs = unwrap_reset(env.reset(seed=env_cfg.get("seed")))
        return squeeze_camera_matrix(obs["sensor_param"][camera_name]["extrinsic_cv"]).astype(np.float32)
    finally:
        env.close()


def get_object_pose(env_cfg: dict[str, Any]) -> np.ndarray:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  Required for ManiSkill env registration.

    env = make_env(gym, env_cfg, obs_mode="state_dict")
    try:
        obs = unwrap_reset(env.reset(seed=env_cfg.get("seed")))
        return squeeze_vector(obs["extra"]["obj_pose"]).astype(np.float32)
    finally:
        env.close()


def world_point_to_camera_cv(point_world: np.ndarray, extrinsic_cv: np.ndarray) -> np.ndarray:
    point_h = np.concatenate([point_world.astype(np.float32), np.array([1.0], dtype=np.float32)])
    return (extrinsic_cv @ point_h).astype(np.float32)


def object_mask(points: np.ndarray, center: np.ndarray, object_cfg: dict[str, Any], colors: np.ndarray) -> np.ndarray:
    crop_shape = object_cfg.get("crop_shape", "aabb")
    if crop_shape == "sphere":
        mask = np.linalg.norm(points - center, axis=1) <= float(object_cfg["radius_m"])
    elif crop_shape == "aabb":
        half_extent = float(object_cfg["half_extent_m"])
        mask = np.all(np.abs(points - center) <= half_extent, axis=1)
    else:
        raise ValueError(f"Unsupported crop_shape={crop_shape!r}. Use 'aabb' or 'sphere'.")

    if object_cfg.get("use_color_hint", False):
        hint = object_cfg["color_hint"]
        red_mask = (
            (colors[:, 0] >= float(hint["min_red"]))
            & (colors[:, 0] >= colors[:, 1] * float(hint["red_over_green"]))
            & (colors[:, 0] >= colors[:, 2] * float(hint["red_over_blue"]))
        )
        mask &= red_mask
    return mask


def make_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return cloud


def cloud_to_arrays(cloud: o3d.geometry.PointCloud) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(cloud.points).astype(np.float32)
    colors = np.asarray(cloud.colors).astype(np.float32)
    return points, colors


def sample_points(points: np.ndarray, colors: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if points.shape[0] <= max_points:
        return points, colors
    rng = np.random.default_rng(42)
    indices = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[indices], colors[indices]


def save_preview(
    path: Path,
    workspace_points: np.ndarray,
    workspace_colors: np.ndarray,
    object_points: np.ndarray,
    object_colors: np.ndarray,
    object_center_camera: np.ndarray,
    max_preview_points: int,
) -> None:
    workspace_points, workspace_colors = sample_points(workspace_points, workspace_colors, max_preview_points)

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(
        workspace_points[:, 0],
        workspace_points[:, 2],
        -workspace_points[:, 1],
        c=workspace_colors,
        s=0.4,
        linewidths=0,
    )
    ax.scatter(
        object_center_camera[0],
        object_center_camera[2],
        -object_center_camera[1],
        c="cyan",
        s=30,
        marker="x",
    )
    ax.set_title("Workspace cloud with object center")
    ax.set_xlabel("X camera (m)")
    ax.set_ylabel("Z depth (m)")
    ax.set_zlabel("-Y camera (m)")
    ax.view_init(elev=20, azim=-70)
    ax.set_box_aspect((1, 1, 0.6))

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.scatter(
        object_points[:, 0],
        object_points[:, 2],
        -object_points[:, 1],
        c=object_colors,
        s=8.0,
        linewidths=0,
    )
    ax.scatter(
        object_center_camera[0],
        object_center_camera[2],
        -object_center_camera[1],
        c="cyan",
        s=40,
        marker="x",
    )
    ax.set_title("Extracted object cloud")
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
    env_config_path = Path(args.env_config).resolve()
    object_config_path = Path(args.object_config).resolve()
    env_config = load_yaml(env_config_path)
    object_config = load_yaml(object_config_path)

    env_cfg = env_config["env"]
    object_cfg = object_config["object"]
    pointcloud_cfg = object_config["pointcloud"]
    output_cfg = object_config["output"]

    input_npz = resolve_project_path(object_config_path, pointcloud_cfg["input_npz"])
    if not input_npz.exists():
        raise FileNotFoundError(f"Missing cropped point cloud. Run 04_crop_workspace_pointcloud.py first: {input_npz}")

    data = np.load(input_npz)
    workspace_points = data["cropped_points"].astype(np.float32)
    workspace_colors = data["cropped_colors"].astype(np.float32)

    camera_name = object_cfg["camera"]
    extrinsic_cv = get_camera_extrinsic_cv(env_cfg, camera_name)
    obj_pose = get_object_pose(env_cfg)
    object_center_world = obj_pose[:3]
    object_center_camera = world_point_to_camera_cv(object_center_world, extrinsic_cv)

    mask = object_mask(workspace_points, object_center_camera, object_cfg, workspace_colors)
    object_points = workspace_points[mask]
    object_colors = workspace_colors[mask]
    if object_points.shape[0] == 0:
        raise ValueError("Object extraction produced zero points. Increase half_extent_m or radius_m.")

    object_cloud = make_cloud(object_points, object_colors)
    voxel_size = float(pointcloud_cfg.get("voxel_size", 0.0))
    if voxel_size > 0:
        downsampled_cloud = object_cloud.voxel_down_sample(voxel_size=voxel_size)
    else:
        downsampled_cloud = object_cloud
    downsampled_points, downsampled_colors = cloud_to_arrays(downsampled_cloud)

    pointcloud_dir = resolve_output_dir(object_config_path, output_cfg["pointcloud_dir"])
    figure_dir = resolve_output_dir(object_config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(object_config_path, output_cfg["log_dir"])

    prefix = pointcloud_cfg["output_prefix"]
    object_ply = pointcloud_dir / f"{prefix}.ply"
    downsampled_ply = pointcloud_dir / f"{prefix}_downsampled.ply"
    object_npz = pointcloud_dir / f"{prefix}.npz"
    preview_path = figure_dir / f"{prefix}_preview.png"
    summary_path = log_dir / "object_extraction_summary.txt"

    o3d.io.write_point_cloud(str(object_ply), object_cloud)
    o3d.io.write_point_cloud(str(downsampled_ply), downsampled_cloud)
    np.savez_compressed(
        object_npz,
        object_points=object_points.astype(np.float32),
        object_colors=object_colors.astype(np.float32),
        downsampled_points=downsampled_points.astype(np.float32),
        downsampled_colors=downsampled_colors.astype(np.float32),
        object_center_world=object_center_world.astype(np.float32),
        object_center_camera=object_center_camera.astype(np.float32),
        extrinsic_cv=extrinsic_cv.astype(np.float32),
    )
    save_preview(
        preview_path,
        workspace_points,
        workspace_colors,
        object_points,
        object_colors,
        object_center_camera,
        args.max_preview_points,
    )

    extracted_center_camera = object_points.mean(axis=0)
    summary = [
        f"env_id: {env_cfg['env_id']}",
        f"input_npz: {input_npz}",
        f"object_name: {object_cfg['name']}",
        f"camera: {camera_name}",
        f"extraction_method: supervised_pose_{object_cfg.get('crop_shape', 'aabb')}",
        f"use_color_hint: {object_cfg.get('use_color_hint', False)}",
        f"workspace_points: {workspace_points.shape[0]}",
        f"object_points: {object_points.shape[0]}",
        f"downsampled_object_points: {downsampled_points.shape[0]}",
        f"voxel_size_m: {voxel_size}",
        f"object_center_world_xyz_m: {object_center_world.tolist()}",
        f"object_center_camera_xyz_m: {object_center_camera.tolist()}",
        f"extracted_mean_center_camera_xyz_m: {extracted_center_camera.tolist()}",
        f"center_error_camera_m: {float(np.linalg.norm(extracted_center_camera - object_center_camera)):.6f}",
        f"extrinsic_cv: {extrinsic_cv.tolist()}",
        f"object_ply: {object_ply}",
        f"downsampled_ply: {downsampled_ply}",
        f"object_npz: {object_npz}",
        f"preview_path: {preview_path}",
        "note: this object-extraction method uses simulator object pose as a supervised extraction signal.",
    ]
    write_summary(summary_path, summary)

    print(f"Saved object point cloud to {object_ply}")
    print(f"Saved downsampled object point cloud to {downsampled_ply}")
    print(f"Saved object preview to {preview_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
