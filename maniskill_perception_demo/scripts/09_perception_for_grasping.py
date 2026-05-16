"""Connect the perceived object center to a simple TCP-to-object grasp vector."""

from __future__ import annotations

import argparse
import json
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
import yaml


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "grasping_plan.yaml"),
        help="Perception-for-grasping config.",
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


def squeeze_vector(value: Any) -> np.ndarray:
    arr = to_numpy(value)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return arr.astype(np.float32)


def extrinsic_3x4_to_matrix(extrinsic_cv: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :4] = extrinsic_cv.astype(np.float32)
    return matrix


def camera_point_to_world(point_camera: np.ndarray, extrinsic_cv: np.ndarray) -> np.ndarray:
    world_to_camera = extrinsic_3x4_to_matrix(extrinsic_cv)
    camera_to_world = np.linalg.inv(world_to_camera)
    point_h = np.concatenate([point_camera.astype(np.float32), np.array([1.0], dtype=np.float32)])
    return (camera_to_world @ point_h)[:3].astype(np.float32)


def make_env(gym: Any, env_cfg: dict[str, Any], obs_mode: str) -> Any:
    return gym.make(
        env_cfg["env_id"],
        obs_mode=obs_mode,
        control_mode=env_cfg["control_mode"],
        render_mode=env_cfg.get("render_mode"),
        render_backend=env_cfg.get("render_backend", "gpu"),
        num_envs=env_cfg.get("num_envs", 1),
    )


def read_robot_state(env_cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  Required for ManiSkill env registration.

    env = make_env(gym, env_cfg, obs_mode="state_dict")
    try:
        obs = unwrap_reset(env.reset(seed=env_cfg.get("seed")))
        extra = obs["extra"]
        return {
            "tcp_pose": squeeze_vector(extra["tcp_pose"]),
            "obj_pose_gt": squeeze_vector(extra["obj_pose"]),
            "goal_pos": squeeze_vector(extra["goal_pos"]),
            "tcp_to_obj_pos_gt": squeeze_vector(extra["tcp_to_obj_pos"]),
            "obj_to_goal_pos_gt": squeeze_vector(extra["obj_to_goal_pos"]),
        }
    finally:
        env.close()


def vector_list(value: np.ndarray) -> list[float]:
    return [float(x) for x in value.reshape(-1)]


def clipped_delta(vector: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= max_norm or norm == 0.0:
        return vector.astype(np.float32)
    return (vector / norm * max_norm).astype(np.float32)


def compute_plan(center_data: np.lib.npyio.NpzFile, robot_state: dict[str, np.ndarray], planning_cfg: dict[str, Any]) -> dict[str, Any]:
    method = planning_cfg["preferred_method"]
    if method not in center_data.files:
        raise ValueError(f"preferred_method={method!r} is not available in center estimate NPZ.")

    estimated_center_camera = center_data[method].astype(np.float32)
    extrinsic_cv = center_data["extrinsic_cv"].astype(np.float32)
    estimated_center_world = camera_point_to_world(estimated_center_camera, extrinsic_cv)

    tcp_pose = robot_state["tcp_pose"]
    tcp_world = tcp_pose[:3]
    object_gt_world = robot_state["obj_pose_gt"][:3]
    goal_world = robot_state["goal_pos"][:3]

    tcp_to_estimated_object = estimated_center_world - tcp_world
    tcp_to_gt_object = object_gt_world - tcp_world
    estimation_error_world = estimated_center_world - object_gt_world

    approach_height = float(planning_cfg["approach_height_m"])
    approach_target_world = estimated_center_world + np.array([0.0, 0.0, approach_height], dtype=np.float32)
    tcp_to_approach = approach_target_world - tcp_world

    max_delta = float(planning_cfg["max_delta_position_m"])
    suggested_delta_pos = clipped_delta(tcp_to_approach, max_delta)
    threshold = float(planning_cfg["grasp_distance_threshold_m"])

    return {
        "method": method,
        "tcp_world": tcp_world,
        "tcp_quat_wxyz": tcp_pose[3:],
        "estimated_center_camera": estimated_center_camera,
        "estimated_center_world": estimated_center_world,
        "gt_object_world": object_gt_world,
        "goal_world": goal_world,
        "tcp_to_estimated_object": tcp_to_estimated_object,
        "tcp_to_gt_object": tcp_to_gt_object,
        "estimation_error_world": estimation_error_world,
        "approach_target_world": approach_target_world,
        "tcp_to_approach": tcp_to_approach,
        "suggested_delta_pos": suggested_delta_pos,
        "object_distance_m": float(np.linalg.norm(tcp_to_estimated_object)),
        "approach_distance_m": float(np.linalg.norm(tcp_to_approach)),
        "gt_object_distance_m": float(np.linalg.norm(tcp_to_gt_object)),
        "estimation_error_m": float(np.linalg.norm(estimation_error_world)),
        "ready_to_close_gripper": bool(np.linalg.norm(tcp_to_estimated_object) <= threshold),
        "max_delta_position_m": max_delta,
        "grasp_distance_threshold_m": threshold,
        "approach_height_m": approach_height,
    }


def save_figure(path: Path, plan: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(12, 5))

    ax = fig.add_subplot(1, 2, 1)
    tcp = plan["tcp_world"]
    obj = plan["estimated_center_world"]
    gt = plan["gt_object_world"]
    goal = plan["goal_world"]
    approach = plan["approach_target_world"]

    ax.scatter(tcp[0], tcp[1], c="#4C78A8", s=80, label="TCP")
    ax.scatter(obj[0], obj[1], c="#E45756", s=80, label="estimated object")
    ax.scatter(gt[0], gt[1], c="#72B7B2", s=60, marker="x", label="GT object")
    ax.scatter(goal[0], goal[1], c="#54A24B", s=70, label="goal")
    ax.scatter(approach[0], approach[1], c="#F58518", s=70, marker="^", label="approach target")
    ax.arrow(
        tcp[0],
        tcp[1],
        plan["tcp_to_estimated_object"][0],
        plan["tcp_to_estimated_object"][1],
        color="#E45756",
        width=0.0015,
        length_includes_head=True,
        alpha=0.75,
    )
    ax.set_title("World XY: TCP to perceived object")
    ax.set_xlabel("world X (m)")
    ax.set_ylabel("world Y (m)")
    ax.axis("equal")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    ax = fig.add_subplot(1, 2, 2)
    labels = ["object", "approach", "GT object", "est. error"]
    values = [
        plan["object_distance_m"] * 1000.0,
        plan["approach_distance_m"] * 1000.0,
        plan["gt_object_distance_m"] * 1000.0,
        plan["estimation_error_m"] * 1000.0,
    ]
    colors = ["#E45756", "#F58518", "#72B7B2", "#4C78A8"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_title("Distances for grasp planning")
    ax.set_ylabel("distance (mm)")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Perception for Grasping")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_text_report(path: Path, plan: dict[str, Any]) -> None:
    lines = [
        "# Perception for Grasping",
        "",
        "## Core Vector",
        "",
        f"- TCP world xyz m: `{vector_list(plan['tcp_world'])}`",
        f"- estimated object world xyz m: `{vector_list(plan['estimated_center_world'])}`",
        f"- TCP to estimated object m: `{vector_list(plan['tcp_to_estimated_object'])}`",
        f"- TCP to approach target m: `{vector_list(plan['tcp_to_approach'])}`",
        f"- suggested clipped delta position m: `{vector_list(plan['suggested_delta_pos'])}`",
        "",
        "## Distances",
        "",
        f"- TCP to estimated object: `{plan['object_distance_m'] * 1000.0:.3f} mm`",
        f"- TCP to approach target: `{plan['approach_distance_m'] * 1000.0:.3f} mm`",
        f"- estimated center error vs GT: `{plan['estimation_error_m'] * 1000.0:.3f} mm`",
        f"- ready to close gripper: `{plan['ready_to_close_gripper']}`",
        "",
        "The suggested delta is a small Cartesian movement toward an approach point above the perceived object center. It is a planning diagnostic, not an executed robot command.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, plan: dict[str, Any]) -> None:
    payload = {
        "preferred_method": plan["method"],
        "tcp_world_xyz_m": vector_list(plan["tcp_world"]),
        "estimated_object_world_xyz_m": vector_list(plan["estimated_center_world"]),
        "estimated_object_camera_xyz_m": vector_list(plan["estimated_center_camera"]),
        "gt_object_world_xyz_m": vector_list(plan["gt_object_world"]),
        "goal_world_xyz_m": vector_list(plan["goal_world"]),
        "tcp_to_estimated_object_m": vector_list(plan["tcp_to_estimated_object"]),
        "tcp_to_gt_object_m": vector_list(plan["tcp_to_gt_object"]),
        "approach_target_world_xyz_m": vector_list(plan["approach_target_world"]),
        "tcp_to_approach_m": vector_list(plan["tcp_to_approach"]),
        "suggested_delta_position_m": vector_list(plan["suggested_delta_pos"]),
        "object_distance_m": plan["object_distance_m"],
        "approach_distance_m": plan["approach_distance_m"],
        "gt_object_distance_m": plan["gt_object_distance_m"],
        "estimation_error_m": plan["estimation_error_m"],
        "ready_to_close_gripper": plan["ready_to_close_gripper"],
        "max_delta_position_m": plan["max_delta_position_m"],
        "grasp_distance_threshold_m": plan["grasp_distance_threshold_m"],
        "approach_height_m": plan["approach_height_m"],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(path: Path, plan: dict[str, Any], figure_path: Path, text_report_path: Path, json_path: Path) -> None:
    lines = [
        f"preferred_method: {plan['method']}",
        f"tcp_world_xyz_m: {vector_list(plan['tcp_world'])}",
        f"estimated_object_world_xyz_m: {vector_list(plan['estimated_center_world'])}",
        f"gt_object_world_xyz_m: {vector_list(plan['gt_object_world'])}",
        f"tcp_to_estimated_object_m: {vector_list(plan['tcp_to_estimated_object'])}",
        f"tcp_to_approach_m: {vector_list(plan['tcp_to_approach'])}",
        f"suggested_delta_position_m: {vector_list(plan['suggested_delta_pos'])}",
        f"object_distance_mm: {plan['object_distance_m'] * 1000.0:.3f}",
        f"approach_distance_mm: {plan['approach_distance_m'] * 1000.0:.3f}",
        f"estimation_error_mm: {plan['estimation_error_m'] * 1000.0:.3f}",
        f"ready_to_close_gripper: {plan['ready_to_close_gripper']}",
        f"figure_path: {figure_path}",
        f"text_report: {text_report_path}",
        f"json_report: {json_path}",
        "note: The grasping step connects perceived object center to a simple TCP-to-object grasp planning vector.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)

    center_npz = resolve_project_path(config_path, config["inputs"]["center_estimate_npz"])
    if not center_npz.exists():
        raise FileNotFoundError(f"Missing center estimate file. Run 06_estimate_object_center.py first: {center_npz}")

    env_config_path = resolve_project_path(config_path, config["env"]["config"])
    env_config = load_yaml(env_config_path)

    center_data = np.load(center_npz)
    robot_state = read_robot_state(env_config["env"])
    plan = compute_plan(center_data, robot_state, config["planning"])

    output_cfg = config["output"]
    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])
    prefix = output_cfg["output_prefix"]

    figure_path = figure_dir / f"{prefix}.png"
    text_report_path = log_dir / f"{prefix}_report.txt"
    json_path = log_dir / f"{prefix}.json"
    summary_path = log_dir / f"{prefix}.txt"

    save_figure(figure_path, plan)
    write_text_report(text_report_path, plan)
    write_json(json_path, plan)
    write_summary(summary_path, plan, figure_path, text_report_path, json_path)

    print(f"Saved grasp vector figure to {figure_path}")
    print(f"Wrote text report to {text_report_path}")
    print(f"Wrote JSON report to {json_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
