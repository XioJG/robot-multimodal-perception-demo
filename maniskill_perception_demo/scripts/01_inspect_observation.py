"""Inspect ManiSkill observation, action, robot state, and object pose."""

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
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/pickcube_rgbd.yaml",
        help="Path to the ManiSkill config.",
    )
    parser.add_argument(
        "--state-obs-mode",
        default="state_dict",
        help="Extra observation mode used to inspect qpos/qvel/TCP/object pose.",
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


def unwrap_reset(reset_result: Any) -> tuple[Any, dict[str, Any]]:
    if isinstance(reset_result, tuple):
        obs, info = reset_result
        return obs, info
    return reset_result, {}


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def scalar_preview(arr: np.ndarray, max_items: int = 8) -> str:
    flat = arr.reshape(-1)
    if flat.size == 0:
        return "[]"
    shown = flat[:max_items]
    if arr.dtype == np.bool_:
        values = [str(bool(x)) for x in shown]
    elif np.issubdtype(arr.dtype, np.number):
        values = [f"{float(x):.4g}" for x in shown]
    else:
        values = [str(x) for x in shown]
    suffix = ", ..." if flat.size > max_items else ""
    return "[" + ", ".join(values) + suffix + "]"


def summarize_value(value: Any) -> str:
    if isinstance(value, dict):
        return f"dict keys={list(value.keys())}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__} len={len(value)}"
    if hasattr(value, "shape") or hasattr(value, "detach"):
        arr = to_numpy(value)
        parts = [f"type={type(value).__name__}", f"shape={tuple(arr.shape)}", f"dtype={arr.dtype}"]
        if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
            finite = np.isfinite(arr.astype(np.float64, copy=False))
            if finite.any():
                valid = arr[finite]
                parts.extend([f"min={float(valid.min()):.4g}", f"max={float(valid.max()):.4g}"])
        parts.append(f"preview={scalar_preview(arr)}")
        return ", ".join(parts)
    return f"type={type(value).__name__}, value={value!r}"


def walk_structure(value: Any, name: str = "obs", indent: int = 0) -> list[str]:
    prefix = "  " * indent
    lines = [f"{prefix}{name}: {summarize_value(value)}"]
    if isinstance(value, dict):
        for key, child in value.items():
            lines.extend(walk_structure(child, str(key), indent + 1))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            lines.extend(walk_structure(child, f"[{index}]", indent + 1))
    return lines


def describe_space(space: Any, name: str) -> list[str]:
    lines = [f"{name}: {space}"]
    for attr in ("shape", "dtype", "low", "high"):
        if hasattr(space, attr):
            value = getattr(space, attr)
            if attr in {"low", "high"}:
                arr = np.asarray(value)
                lines.append(f"{name}.{attr}: shape={arr.shape}, preview={scalar_preview(arr)}")
            else:
                lines.append(f"{name}.{attr}: {value}")
    return lines


def make_env(gym: Any, env_cfg: dict[str, Any], obs_mode: str | None = None) -> Any:
    return gym.make(
        env_cfg["env_id"],
        obs_mode=obs_mode or env_cfg["obs_mode"],
        control_mode=env_cfg["control_mode"],
        render_mode=env_cfg.get("render_mode"),
        render_backend=env_cfg.get("render_backend", "gpu"),
        num_envs=env_cfg.get("num_envs", 1),
    )


def write_report(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = [title, "=" * len(title), *lines]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    env_cfg = config["env"]
    log_dir = resolve_output_dir(config_path, config["output"]["log_dir"])

    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  Required for ManiSkill env registration.

    env = make_env(gym, env_cfg)
    try:
        obs, info = unwrap_reset(env.reset(seed=env_cfg.get("seed")))
        base_env = env.unwrapped

        observation_lines = [
            f"env_id: {env_cfg['env_id']}",
            f"obs_mode: {env_cfg['obs_mode']}",
            f"render_backend: {env_cfg.get('render_backend', 'gpu')}",
            "",
            "reset_info:",
            *walk_structure(info, "info", 1),
            "",
            "observation:",
            *walk_structure(obs, "obs", 1),
        ]

        action_lines = [
            f"control_mode: {base_env.control_mode}",
            f"reward_mode: {base_env.reward_mode}",
            "",
            *describe_space(env.action_space, "action_space"),
            "",
            *describe_space(getattr(base_env, "single_action_space", env.action_space), "single_action_space"),
            "",
            "controller_configs:",
            *walk_structure(base_env.agent.controller.configs, "configs", 1),
        ]
    finally:
        env.close()

    state_env = make_env(gym, env_cfg, obs_mode=args.state_obs_mode)
    try:
        state_obs, state_info = unwrap_reset(state_env.reset(seed=env_cfg.get("seed")))
        base_state_env = state_env.unwrapped
        robot_lines = [
            f"env_id: {env_cfg['env_id']}",
            f"state_obs_mode: {args.state_obs_mode}",
            f"control_mode: {base_state_env.control_mode}",
            "",
            "reset_info:",
            *walk_structure(state_info, "info", 1),
            "",
            "state_observation:",
            *walk_structure(state_obs, "obs", 1),
        ]

        if isinstance(state_obs, dict):
            agent_obs = state_obs.get("agent", {})
            extra_obs = state_obs.get("extra", {})
            robot_lines.extend(
                [
                    "",
                    "key_robot_fields:",
                    f"qpos: {summarize_value(agent_obs.get('qpos', 'missing'))}",
                    f"qvel: {summarize_value(agent_obs.get('qvel', 'missing'))}",
                    f"tcp_pose: {summarize_value(extra_obs.get('tcp_pose', 'missing'))}",
                    f"obj_pose: {summarize_value(extra_obs.get('obj_pose', 'missing'))}",
                    f"goal_pos: {summarize_value(extra_obs.get('goal_pos', 'missing'))}",
                    f"tcp_to_obj_pos: {summarize_value(extra_obs.get('tcp_to_obj_pos', 'missing'))}",
                    f"obj_to_goal_pos: {summarize_value(extra_obs.get('obj_to_goal_pos', 'missing'))}",
                    f"is_grasped: {summarize_value(extra_obs.get('is_grasped', 'missing'))}",
                ]
            )
    finally:
        state_env.close()

    write_report(log_dir / "observation_structure.txt", "Observation Structure", observation_lines)
    write_report(log_dir / "action_space.txt", "Action Space", action_lines)
    write_report(log_dir / "robot_state.txt", "Robot State and Object Pose", robot_lines)

    print(f"Wrote observation report to {log_dir / 'observation_structure.txt'}")
    print(f"Wrote action report to {log_dir / 'action_space.txt'}")
    print(f"Wrote robot/object report to {log_dir / 'robot_state.txt'}")


if __name__ == "__main__":
    main()
