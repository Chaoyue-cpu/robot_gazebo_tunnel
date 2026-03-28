# robot_gazebo

ROS Noetic + Gazebo tunnel simulation workspace for Scout robot lidar mapping and localization experiments.

## Overview

This repository contains a multi-stage tunnel scene, Scout simulation assets, and helper scripts for:

- recording lidar-only ROS bags in Gazebo
- exporting ground truth aligned to LiDAR timestamps
- stitching global point cloud maps from bags and poses
- evaluating frame-to-frame odometry and frame-to-map localization with APE/RPE

The current tunnel setup is organized around two main worlds:

- `scout_gazebo/worlds/tunnel_3seg.world`
  Mapping world. Used to build the reference map.
- `scout_gazebo/worlds/tunnel_3seg_localization.world`
  Localization world. Used to test robustness after scene changes.

Both worlds now share the same tunnel backbone, with the first side junction and all downstream geometry shifted 30 m deeper into the tunnel. The newly added tunnel sections also contain dense object and vehicle features to improve geometric and semantic richness.

## Environment

- Ubuntu 20.04
- ROS Noetic
- Gazebo classic
- PCL 1.9+
- Eigen 3.3.7+
- GTSAM 4.1

## Build

```bash
mkdir -p ~/robot_ws/src
cd ~/robot_ws/src
git clone https://github.com/linzs-online/robot_gazebo.git
cd ~/robot_ws
catkin_make
source ~/robot_ws/devel/setup.bash
```

## Core Worlds

### Mapping world

```bash
roslaunch scout_gazebo scout_gazebo.launch world:=tunnel_3seg.world gazebo_gui:=true joint_state_gui:=false
```

### Localization world

```bash
roslaunch scout_gazebo scout_gazebo.launch world:=tunnel_3seg_localization.world gazebo_gui:=true joint_state_gui:=false
```

## Bag Recording

Record a lidar-only dataset without camera topics and without `/odom` in the raw bag:

```bash
rosbag record -O <bag_path>.bag \
  /velodyne_points /tf /tf_static /clock /gazebo/model_states /cmd_vel
```

A convenient centerline follower is available for the first junction experiment:

```bash
roslaunch scout_gazebo follow_tunnel_centerline_varspeed.launch
```

## Ground Truth Export

Export base pose aligned to LiDAR timestamps:

```bash
python3 scout_gazebo/scripts/model_states_to_topic_tum.py \
  <bag_path>.bag \
  -o <gt_path>.tum \
  -m scout \
  --model-topic /gazebo/model_states \
  --sample-topic /velodyne_points \
  --sample-stamp-source header \
  --match-mode interpolate \
  --dedup-samples
```

## Global Map Stitching

Build a global point cloud map from a bag and timestamp-aligned TUM poses:

```bash
python3 scout_gazebo/scripts/stitch_global_map_from_bag_and_tum.py \
  --bag <bag_path>.bag \
  --tum <gt_path>.tum \
  --points-topic /velodyne_points \
  --timestamp-source header \
  --output <map_path>.pcd
```

## Typical Evaluation Flow

1. Record a mapping bag in `tunnel_3seg.world`.
2. Export GT aligned to LiDAR timestamps.
3. Stitch the global map and optionally divide it into Autoware map tiles.
4. Record a localization bag in `tunnel_3seg_localization.world`.
5. Run frame-to-map localization or frame-to-frame odometry.
6. Convert estimated poses to TUM and evaluate with `evo_ape` or `evo_rpe`.

## Notes

- For new Gazebo runs, use GUI mode by default when visual inspection matters.
- The raw recording bag should keep `/gazebo/model_states` for GT extraction.
- The raw recording bag should not include camera topics when the experiment is LiDAR-only.
- The localization world is intended for anti-change experiments, while the mapping world remains the reference scene.
