#!/usr/bin/env python3

import argparse
import bisect
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import rosbag


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Stitch a global point cloud by directly left-multiplying each LiDAR frame "
            "with the corresponding TUM pose (no sampling/downsampling)."
        )
    )
    parser.add_argument("--bag", required=True, help="Input ROS bag")
    parser.add_argument("--tum", required=True, help="Pose file in TUM format")
    parser.add_argument(
        "--points-topic",
        default="/velodyne_points",
        help="Point cloud topic (default: /velodyne_points)",
    )
    parser.add_argument(
        "--timestamp-source",
        choices=("header", "bag"),
        default="header",
        help="Use PointCloud2 header stamp or bag timestamp (default: header)",
    )
    parser.add_argument(
        "--match-mode",
        choices=("exact", "nearest"),
        default="exact",
        help="Pose timestamp matching mode (default: exact)",
    )
    parser.add_argument(
        "--max-time-diff",
        type=float,
        default=0.01,
        help="Max |dt| for nearest matching in seconds (default: 0.01)",
    )
    parser.add_argument(
        "--output-pcd",
        required=True,
        help="Output global map PCD path",
    )
    return parser.parse_args()


def normalize_quaternion(qx, qy, qz, qw):
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return qx / norm, qy / norm, qz / norm, qw / norm


def quat_to_rotmat(qx, qy, qz, qw):
    qx, qy, qz, qw = normalize_quaternion(qx, qy, qz, qw)
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def load_tum(tum_path):
    stamps = []
    rotations = []
    translations = []
    with open(tum_path, "r", encoding="ascii") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                continue
            stamp = float(parts[0])
            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            stamps.append(stamp)
            translations.append(np.array([tx, ty, tz], dtype=np.float64))
            rotations.append(quat_to_rotmat(qx, qy, qz, qw))

    if not stamps:
        raise RuntimeError(f"No valid TUM pose loaded from: {tum_path}")
    return np.array(stamps, dtype=np.float64), rotations, translations


def find_pose_index(stamp, tum_stamps, stamp_to_idx, match_mode, max_time_diff):
    if match_mode == "exact":
        key = round(stamp, 9)
        return stamp_to_idx.get(key, None)

    idx = bisect.bisect_left(tum_stamps, stamp)
    candidates = []
    if idx < len(tum_stamps):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    if not candidates:
        return None

    best_idx = min(candidates, key=lambda i: abs(tum_stamps[i] - stamp))
    if abs(tum_stamps[best_idx] - stamp) > max_time_diff:
        return None
    return best_idx


def point_cloud_stamp(msg, bag_time, source):
    if source == "bag":
        return bag_time.to_sec()
    if hasattr(msg, "header"):
        return msg.header.stamp.to_sec()
    return bag_time.to_sec()


def xyz_dtype_from_msg(msg):
    offsets = {field.name: field.offset for field in msg.fields}
    if "x" not in offsets or "y" not in offsets or "z" not in offsets:
        raise RuntimeError("PointCloud2 does not contain x/y/z fields")
    return np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": msg.point_step,
        }
    )


def extract_xyz(msg):
    count = msg.width * msg.height
    if count <= 0 or len(msg.data) == 0:
        return np.empty((0, 3), dtype=np.float32)

    dtype = xyz_dtype_from_msg(msg)
    cloud = np.frombuffer(msg.data, dtype=dtype, count=count)
    xyz = np.column_stack((cloud["x"], cloud["y"], cloud["z"])).astype(np.float64, copy=False)
    mask = np.isfinite(xyz).all(axis=1)
    return xyz[mask]


def write_binary_pcd(output_path, body_path, point_count):
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {point_count}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {point_count}\n"
        "DATA binary\n"
    )
    with open(output_path, "wb") as out_file:
        out_file.write(header.encode("ascii"))
        with open(body_path, "rb") as body_file:
            shutil.copyfileobj(body_file, out_file)


def main():
    args = parse_args()
    tum_stamps, rotations, translations = load_tum(args.tum)
    stamp_to_idx = {round(stamp, 9): index for index, stamp in enumerate(tum_stamps)}

    output_dir = os.path.dirname(os.path.abspath(args.output_pcd))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    tmp_handle = tempfile.NamedTemporaryFile(
        prefix="global_map_body_", suffix=".bin", dir=output_dir if output_dir else None, delete=False
    )
    tmp_body_path = tmp_handle.name
    tmp_handle.close()

    total_frames = 0
    used_frames = 0
    skipped_frames = 0
    total_points = 0

    try:
        with open(tmp_body_path, "wb") as body_file, rosbag.Bag(args.bag, "r") as bag:
            for _, msg, bag_time in bag.read_messages(topics=[args.points_topic]):
                total_frames += 1
                stamp = point_cloud_stamp(msg, bag_time, args.timestamp_source)
                pose_idx = find_pose_index(
                    stamp,
                    tum_stamps,
                    stamp_to_idx,
                    args.match_mode,
                    args.max_time_diff,
                )
                if pose_idx is None:
                    skipped_frames += 1
                    continue

                xyz_lidar = extract_xyz(msg)
                if xyz_lidar.shape[0] == 0:
                    skipped_frames += 1
                    continue

                # 点左乘 T_lidar_to_world（行向量实现：p_w = p_l @ R^T + t）
                rotation = rotations[pose_idx]
                translation = translations[pose_idx]
                xyz_world = (xyz_lidar @ rotation.T) + translation
                xyz_world = xyz_world.astype(np.float32, copy=False)
                body_file.write(xyz_world.tobytes(order="C"))

                used_frames += 1
                total_points += xyz_world.shape[0]

        if total_points <= 0:
            raise RuntimeError("No valid points written. Check topic/timestamps/pose matching.")

        write_binary_pcd(args.output_pcd, tmp_body_path, total_points)
    finally:
        if os.path.exists(tmp_body_path):
            os.remove(tmp_body_path)

    print(f"Output PCD: {args.output_pcd}")
    print(f"Point topic: {args.points_topic}")
    print(f"TUM: {args.tum}")
    print(f"Match mode: {args.match_mode}, max_time_diff={args.max_time_diff:.6f}s")
    print(f"Frames total/used/skipped: {total_frames}/{used_frames}/{skipped_frames}")
    print(f"Total points: {total_points}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
