"""Save one RGB-D observation from a ManiSkill PickCube environment."""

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

import torch as _torch  # noqa: F401  Load torch DLLs before OpenCV/ManiSkill on Windows.

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/pickcube_rgbd.yaml",
        help="Path to the RGB-D capture config.",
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


def first_existing(mapping: dict[str, Any], names: tuple[str, ...]) -> Any | None:
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def find_camera_payload(obs: Any) -> dict[str, Any]:
    """Return the first nested dict that looks like a camera observation."""
    if not isinstance(obs, dict):
        raise TypeError(f"Expected dict observation, got {type(obs).__name__}.")

    queue: list[dict[str, Any]] = [obs]
    while queue:
        current = queue.pop(0)
        if any(key in current for key in ("rgb", "Color", "color", "depth", "Depth", "segmentation")):
            return current
        for value in current.values():
            if isinstance(value, dict):
                queue.append(value)

    raise KeyError("Could not find rgb/depth camera data in the ManiSkill observation.")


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


def normalize_depth(depth: Any) -> np.ndarray:
    arr = squeeze_batch(depth).astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def save_depth(path: Path, depth: np.ndarray) -> None:
    finite = np.isfinite(depth)
    if not finite.any():
        depth_vis = np.zeros(depth.shape, dtype=np.uint8)
    else:
        valid = depth[finite]
        lo, hi = np.percentile(valid, [1, 99])
        if hi <= lo:
            hi = lo + 1e-6
        depth_vis = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
        depth_vis = (depth_vis * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(str(path), depth_color)


def save_segmentation(path: Path, segmentation: Any) -> None:
    arr = squeeze_batch(segmentation)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    plt.figure(figsize=(6, 4))
    plt.imshow(arr, cmap="tab20")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0)
    plt.close()


def write_summary(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_env(gym: Any, env_cfg: dict[str, Any]) -> tuple[Any, str, str | None]:
    common_kwargs = {
        "obs_mode": env_cfg["obs_mode"],
        "render_mode": env_cfg.get("render_mode"),
        "render_backend": env_cfg.get("render_backend", "gpu"),
        "num_envs": env_cfg.get("num_envs", 1),
    }
    requested_control_mode = env_cfg["control_mode"]
    fallback_control_mode = "pd_joint_delta_pos"

    try:
        env = gym.make(
            env_cfg["env_id"],
            control_mode=requested_control_mode,
            **common_kwargs,
        )
        return env, requested_control_mode, None
    except TypeError as exc:
        message = str(exc)
        if "NoneType" not in message or requested_control_mode == fallback_control_mode:
            raise
        fallback_reason = (
            f"Requested control_mode={requested_control_mode!r} failed, likely because "
            "Pinocchio is not installed. Falling back to pd_joint_delta_pos for "
            "RGB-D observation capture."
        )
        print(fallback_reason)
        env = gym.make(
            env_cfg["env_id"],
            control_mode=fallback_control_mode,
            **common_kwargs,
        )
        return env, fallback_control_mode, fallback_reason


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)

    env_cfg = config["env"]
    output_cfg = config["output"]
    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])

    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  Required for ManiSkill env registration.

    env, actual_control_mode, fallback_reason = make_env(gym, env_cfg)

    try:
        obs = unwrap_reset(env.reset(seed=env_cfg.get("seed")))
        camera = find_camera_payload(obs)
        rgb = first_existing(camera, ("rgb", "Color", "color"))
        depth = first_existing(camera, ("depth", "Depth"))
        segmentation = first_existing(camera, ("segmentation", "Segmentation", "seg"))

        if rgb is None:
            raise KeyError(f"Camera payload keys do not include RGB data: {sorted(camera.keys())}")
        if depth is None:
            raise KeyError(f"Camera payload keys do not include depth data: {sorted(camera.keys())}")

        rgb_arr = normalize_rgb(rgb)
        depth_arr = normalize_depth(depth)

        rgb_path = figure_dir / "rgb_frame.png"
        depth_path = figure_dir / "depth_frame.png"
        save_rgb(rgb_path, rgb_arr)
        save_depth(depth_path, depth_arr)

        summary = [
            f"env_id: {env_cfg['env_id']}",
            f"obs_mode: {env_cfg['obs_mode']}",
            f"render_backend: {env_cfg.get('render_backend', 'gpu')}",
            f"requested_control_mode: {env_cfg['control_mode']}",
            f"actual_control_mode: {actual_control_mode}",
            f"rgb_shape: {tuple(rgb_arr.shape)}",
            f"depth_shape: {tuple(depth_arr.shape)}",
            f"rgb_path: {rgb_path}",
            f"depth_path: {depth_path}",
        ]
        if fallback_reason:
            summary.append(f"fallback_reason: {fallback_reason}")

        if segmentation is not None and config.get("camera", {}).get("save_segmentation", True):
            segmentation_path = figure_dir / "segmentation_frame.png"
            save_segmentation(segmentation_path, segmentation)
            summary.append(f"segmentation_path: {segmentation_path}")
        else:
            summary.append("segmentation_path: not available in initial observation")

        summary_path = log_dir / "rgbd_capture_summary.txt"
        write_summary(summary_path, summary)
        print(f"Saved RGB-D frames to {figure_dir}")
        print(f"Wrote summary to {summary_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
