# Robot Multimodal Perception and Perception-to-Action Demo

基于 ManiSkill 与 LeRobot-style 数据的机器人多模态感知与操作学习 Demo。

This is a compact learning and application project for RGB-D perception, point cloud processing, robot state analysis, object-center estimation, and perception-to-action data preparation. The repository has two connected modules:

1. `maniskill_perception_demo`: ManiSkill PickCube RGB-D perception pipeline.
2. `lerobot_data_demo`: offline LeRobot-style robot dataset and policy-input preparation demo.

Only this root `README.md` is kept as the project Markdown document. Script-generated reports are written as `.txt` files under ignored `results/logs/`.

## Key Results

Verified local outputs:

```text
raw RGB-D point cloud points: 16384
workspace cropped points: 10977
object point cloud points: 53
best object-center method: aabb_center
best center error: 1.181 mm
TCP to object distance: 189.993 mm
mock LeRobot episodes: 2
policy batch image shape: (4, 4, 96, 128, 3)
policy batch action chunk shape: (4, 8, 4)
```

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
|-- environment.yml
|-- requirements.txt
|-- assets/
|-- maniskill_perception_demo/
|   |-- configs/
|   |-- scripts/
|   `-- results/
`-- lerobot_data_demo/
    |-- configs/
    |-- scripts/
    `-- results/
```

Generated figures, logs, point clouds, and videos are ignored by git. Result folders keep only `.gitkeep` placeholders.

## Environment

Target setup: Windows native Conda, Python 3.12.

```powershell
conda env create -f environment.yml
conda activate robot-perception
python --version
python -c "import mani_skill, torch, cv2, open3d, yaml; print('ok')"
```

Notes:

- `pinocchio` is installed through conda-forge for end-effector pose control.
- `KMP_DUPLICATE_LIB_OK=TRUE` is set in `environment.yml` for the Windows PyTorch/conda-forge OpenMP runtime combination.
- ManiSkill rendering uses `render_backend: sapien_cpu` in the provided config for stability on this Windows setup.

## Run ManiSkill Perception

```powershell
conda activate robot-perception
python maniskill_perception_demo/scripts/02_save_rgbd_frames.py --config maniskill_perception_demo/configs/pickcube_rgbd.yaml
python maniskill_perception_demo/scripts/01_inspect_observation.py --config maniskill_perception_demo/configs/pickcube_rgbd.yaml
python maniskill_perception_demo/scripts/03_depth_to_pointcloud.py --config maniskill_perception_demo/configs/pickcube_rgbd.yaml
python maniskill_perception_demo/scripts/04_crop_workspace_pointcloud.py
python maniskill_perception_demo/scripts/05_extract_object_pointcloud.py
python maniskill_perception_demo/scripts/06_estimate_object_center.py
python maniskill_perception_demo/scripts/07_compare_with_gt_pose.py
python maniskill_perception_demo/scripts/08_visualize_perception_result.py
python maniskill_perception_demo/scripts/09_perception_for_grasping.py
```

Important outputs:

```text
maniskill_perception_demo/results/figures/perception_pipeline_summary.png
maniskill_perception_demo/results/figures/perception_for_grasping.png
maniskill_perception_demo/results/logs/perception_pipeline_summary.txt
maniskill_perception_demo/results/logs/perception_for_grasping.txt
```

## Run LeRobot-Style Data Pipeline

```powershell
conda activate robot-perception
python lerobot_data_demo/scripts/10_inspect_lerobot_dataset.py
python lerobot_data_demo/scripts/11_visualize_trajectory_alignment.py
python lerobot_data_demo/scripts/12_build_perception_action_bridge.py
python lerobot_data_demo/scripts/13_prepare_policy_batch.py
python lerobot_data_demo/scripts/14_build_final_project_summary.py
```

Important outputs:

```text
lerobot_data_demo/results/figures/trajectory_alignment_report.png
lerobot_data_demo/results/figures/perception_to_action_bridge.png
lerobot_data_demo/results/figures/policy_batch_preview.png
lerobot_data_demo/results/figures/final_project_summary_pipeline_map.png
lerobot_data_demo/results/logs/final_project_summary.txt
```

## Script Map

| Module | Purpose | Script |
|---|---|---|
| Environment inspection | Observation, action, state, RGB-D capture | `01_inspect_observation.py`, `02_save_rgbd_frames.py` |
| Point cloud perception | Depth back-projection, crop, object extraction | `03_depth_to_pointcloud.py`, `04_crop_workspace_pointcloud.py`, `05_extract_object_pointcloud.py` |
| Geometry evaluation | Center estimation, ground-truth comparison | `06_estimate_object_center.py`, `07_compare_with_gt_pose.py` |
| Manipulation geometry | Perception summary and TCP-to-object vector | `08_visualize_perception_result.py`, `09_perception_for_grasping.py` |
| Dataset inspection | Offline LeRobot-style dataset and trajectory alignment | `10_inspect_lerobot_dataset.py`, `11_visualize_trajectory_alignment.py` |
| Policy input prep | Perception-action bridge and action-chunk batches | `12_build_perception_action_bridge.py`, `13_prepare_policy_batch.py` |
| Final report | Project-level report and pipeline map | `14_build_final_project_summary.py` |

## Core Concepts

RGB-D means an RGB image plus a depth image. RGB gives texture/color, and depth gives distance. With camera intrinsics, each pixel can be back-projected into 3D:

```text
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
Z = depth
```

The ManiSkill module follows this pipeline:

```text
RGB-D observation
    -> raw point cloud
    -> workspace crop
    -> object point cloud
    -> object center estimate
    -> ground-truth error comparison
    -> TCP-to-object grasp vector
```

Current center-estimation methods include mean, median, AABB center, trimmed mean, and percentile-box center. For the current partial cube observation, `aabb_center` is preferred because visible surfaces bias simple averages.

The grasping bridge is a planning diagnostic, not a closed-loop policy:

```text
estimated object center
    -> transform to world frame
    -> read tcp_pose
    -> compute TCP-to-object vector
    -> compute pre-grasp approach target
    -> clip Cartesian delta-position suggestion
```

The LeRobot-style module represents robot data as:

```text
episode -> frame -> timestamp -> observation.image -> observation.state -> action -> task
```

For policy learning, the project prepares:

```text
policy input: observation.image + observation.state + structured perception features
policy target: future action chunk
```

Current batch shapes:

```text
observation_images: (4, 4, 96, 128, 3)
observation_states: (4, 4, 7)
action_chunks: (4, 8, 4)
```

## Known Risks

- Rendering may fail if Vulkan or the selected backend is unavailable.
- ManiSkill observation fields can differ across versions.
- Camera intrinsics and extrinsics must be read from the simulator observation, not guessed.
- Simulator depth is cleaner than real robot depth.
- Current object extraction uses simulator pose as a supervised cue; a real perception system would need segmentation, detection, or learned object localization.

## Project Summary

Built a robot learning demo using ManiSkill and LeRobot-style data. The ManiSkill module constructs a PickCube RGB-D perception pipeline that extracts point clouds, object-level geometry, center estimates, ground-truth evaluation metrics, and a TCP-to-object grasp vector. The LeRobot-style module inspects robot dataset structure, visualizes observation/action trajectories, bridges structured perception into policy inputs, and prepares context-window/action-chunk batches for imitation-learning workflows.

Technical stack: Python, PyTorch, ManiSkill, SAPIEN, LeRobot-style datasets, Open3D, OpenCV, NumPy, Matplotlib, YAML, RGB-D perception, point cloud processing, robot state analysis, object pose evaluation, observation-action trajectory analysis.

## Current Boundary

This is a reproducible learning and application demo. It does not yet train a full policy, deploy ROS2, or control a real robot.

Natural next steps:

- Replace the mock LeRobot dataset with a real downloaded dataset.
- Execute the clipped delta action inside ManiSkill and evaluate closed-loop progress.
- Replace supervised object extraction with segmentation or a learned perception model.
- Train a small behavior cloning baseline.
