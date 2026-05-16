"""Compare Object center estimates with ManiSkill ground truth pose."""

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

import matplotlib.pyplot as plt
import numpy as np
import yaml


CENTER_METHODS = [
    "mean_center",
    "median_center",
    "aabb_center",
    "trimmed_mean_center",
    "percentile_box_center",
]


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(project_dir / "configs" / "gt_comparison.yaml"),
        help="Ground-truth comparison config.",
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


def vector_list(value: np.ndarray) -> list[float]:
    return [float(x) for x in value.reshape(-1)]


def build_metrics(data: np.lib.npyio.NpzFile) -> list[dict[str, Any]]:
    gt_camera = data["gt_center_camera"].astype(np.float32)
    gt_world = data["gt_center_world"].astype(np.float32)
    extrinsic_cv = data["extrinsic_cv"].astype(np.float32)

    rows: list[dict[str, Any]] = []
    for method in CENTER_METHODS:
        estimate_camera = data[method].astype(np.float32)
        estimate_world = camera_point_to_world(estimate_camera, extrinsic_cv)

        camera_error_vec = estimate_camera - gt_camera
        world_error_vec = estimate_world - gt_world
        camera_l2 = float(np.linalg.norm(camera_error_vec))
        world_l2 = float(np.linalg.norm(world_error_vec))

        rows.append(
            {
                "method": method,
                "estimate_camera": estimate_camera,
                "estimate_world": estimate_world,
                "gt_camera": gt_camera,
                "gt_world": gt_world,
                "camera_error_vec": camera_error_vec,
                "world_error_vec": world_error_vec,
                "camera_l2_m": camera_l2,
                "world_l2_m": world_l2,
                "camera_l2_mm": camera_l2 * 1000.0,
                "world_l2_mm": world_l2 * 1000.0,
                "camera_abs_xyz_mm": np.abs(camera_error_vec) * 1000.0,
                "world_abs_xyz_mm": np.abs(world_error_vec) * 1000.0,
            }
        )
    rows.sort(key=lambda row: row["camera_l2_m"])
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "method",
        "camera_error_l2_mm",
        "world_error_l2_mm",
        "camera_error_x_mm",
        "camera_error_y_mm",
        "camera_error_z_mm",
        "world_error_x_mm",
        "world_error_y_mm",
        "world_error_z_mm",
        "estimate_camera_xyz_m",
        "estimate_world_xyz_m",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "method": row["method"],
                    "camera_error_l2_mm": f"{row['camera_l2_mm']:.3f}",
                    "world_error_l2_mm": f"{row['world_l2_mm']:.3f}",
                    "camera_error_x_mm": f"{row['camera_abs_xyz_mm'][0]:.3f}",
                    "camera_error_y_mm": f"{row['camera_abs_xyz_mm'][1]:.3f}",
                    "camera_error_z_mm": f"{row['camera_abs_xyz_mm'][2]:.3f}",
                    "world_error_x_mm": f"{row['world_abs_xyz_mm'][0]:.3f}",
                    "world_error_y_mm": f"{row['world_abs_xyz_mm'][1]:.3f}",
                    "world_error_z_mm": f"{row['world_abs_xyz_mm'][2]:.3f}",
                    "estimate_camera_xyz_m": vector_list(row["estimate_camera"]),
                    "estimate_world_xyz_m": vector_list(row["estimate_world"]),
                }
            )


def write_json(path: Path, rows: list[dict[str, Any]], preferred_method: str) -> None:
    best = rows[0]
    payload = {
        "preferred_method": preferred_method,
        "best_method_by_camera_error": best["method"],
        "best_camera_error_mm": best["camera_l2_mm"],
        "gt_camera_xyz_m": vector_list(best["gt_camera"]),
        "gt_world_xyz_m": vector_list(best["gt_world"]),
        "methods": [
            {
                "method": row["method"],
                "camera_error_l2_mm": row["camera_l2_mm"],
                "world_error_l2_mm": row["world_l2_mm"],
                "camera_error_xyz_mm": vector_list(row["camera_error_vec"] * 1000.0),
                "world_error_xyz_mm": vector_list(row["world_error_vec"] * 1000.0),
                "estimate_camera_xyz_m": vector_list(row["estimate_camera"]),
                "estimate_world_xyz_m": vector_list(row["estimate_world"]),
            }
            for row in rows
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_text_report(path: Path, rows: list[dict[str, Any]], preferred_method: str) -> None:
    best = rows[0]
    lines = [
        "# Ground-Truth Pose Comparison",
        "",
        f"Preferred method from config: `{preferred_method}`",
        f"Best method by camera-frame L2 error: `{best['method']}`",
        f"Best camera-frame error: `{best['camera_l2_mm']:.3f} mm`",
        "",
        "Ground truth:",
        "",
        f"- camera xyz m: `{vector_list(best['gt_camera'])}`",
        f"- world xyz m: `{vector_list(best['gt_world'])}`",
        "",
        "| method | camera L2 mm | world L2 mm | camera abs xyz mm | world abs xyz mm |",
        "|---|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['method']} | "
            f"{row['camera_l2_mm']:.3f} | "
            f"{row['world_l2_mm']:.3f} | "
            f"{vector_list(row['camera_abs_xyz_mm'])} | "
            f"{vector_list(row['world_abs_xyz_mm'])} |"
        )
    lines.extend(
        [
            "",
            "Note: camera and world L2 errors match because the world/camera transform is rigid; the per-axis components differ because the axes are rotated between frames.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(path: Path, rows: list[dict[str, Any]], preferred_method: str, csv_path: Path, json_path: Path, report_path: Path, figure_path: Path) -> None:
    best = rows[0]
    preferred = next(row for row in rows if row["method"] == preferred_method)
    lines = [
        f"preferred_method: {preferred_method}",
        f"best_method_by_camera_error: {best['method']}",
        f"best_camera_error_mm: {best['camera_l2_mm']:.3f}",
        f"preferred_camera_error_mm: {preferred['camera_l2_mm']:.3f}",
        f"gt_camera_xyz_m: {vector_list(best['gt_camera'])}",
        f"gt_world_xyz_m: {vector_list(best['gt_world'])}",
    ]
    for row in rows:
        lines.extend(
            [
                f"{row['method']}_camera_error_l2_mm: {row['camera_l2_mm']:.3f}",
                f"{row['method']}_world_error_l2_mm: {row['world_l2_mm']:.3f}",
                f"{row['method']}_camera_error_xyz_mm: {vector_list(row['camera_error_vec'] * 1000.0)}",
                f"{row['method']}_world_error_xyz_mm: {vector_list(row['world_error_vec'] * 1000.0)}",
            ]
        )
    lines.extend(
        [
            f"csv_path: {csv_path}",
            f"json_path: {json_path}",
            f"text_report_path: {report_path}",
            f"figure_path: {figure_path}",
            "note: The ground-truth comparison step formalizes center-estimation accuracy against ManiSkill object pose.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(path: Path, rows: list[dict[str, Any]], preferred_method: str) -> None:
    labels = [row["method"].replace("_center", "").replace("_", "\n") for row in rows]
    camera_errors = [row["camera_l2_mm"] for row in rows]
    colors = ["#E45756" if row["method"] == preferred_method else "#4C78A8" for row in rows]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, camera_errors, color=colors)
    ax.set_ylabel("Camera-frame L2 error (mm)")
    ax.set_title("Center estimate error vs ManiSkill ground truth")
    ax.grid(axis="y", alpha=0.25)
    for bar, error in zip(bars, camera_errors):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{error:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    estimate_npz = resolve_project_path(config_path, config["center_estimates"]["input_npz"])
    preferred_method = config["center_estimates"]["preferred_method"]

    if not estimate_npz.exists():
        raise FileNotFoundError(f"Missing center estimate file. Run 06_estimate_object_center.py first: {estimate_npz}")

    data = np.load(estimate_npz)
    rows = build_metrics(data)
    if preferred_method not in {row["method"] for row in rows}:
        raise ValueError(f"preferred_method={preferred_method!r} is not available in center estimates.")

    output_cfg = config["output"]
    figure_dir = resolve_output_dir(config_path, output_cfg["figure_dir"])
    log_dir = resolve_output_dir(config_path, output_cfg["log_dir"])
    prefix = output_cfg["output_prefix"]

    csv_path = log_dir / f"{prefix}.csv"
    json_path = log_dir / f"{prefix}.json"
    report_path = log_dir / f"{prefix}.txt"
    figure_path = figure_dir / f"{prefix}_error_bar.png"
    summary_path = log_dir / "gt_pose_comparison_summary.txt"

    write_csv(csv_path, rows)
    write_json(json_path, rows, preferred_method)
    write_text_report(report_path, rows, preferred_method)
    save_figure(figure_path, rows, preferred_method)
    write_summary(summary_path, rows, preferred_method, csv_path, json_path, report_path, figure_path)

    print(f"Wrote CSV metrics to {csv_path}")
    print(f"Wrote JSON metrics to {json_path}")
    print(f"Wrote text report to {report_path}")
    print(f"Saved error figure to {figure_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
