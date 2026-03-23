#!/usr/bin/env python3
"""
这个脚本做的事情分成两步：

1. 读取一个“已经和雷达时间戳对齐”的真值 TUM 文件，并把它解释成 T_world_base。
   也就是说，这个 TUM 里的每一行都表示：
       base_link 坐标系在 world 坐标系下的真实位姿

   注意：
   T_world_base 不是在本脚本里估计出来的，而是直接从第二个输入参数 tum 文件读进来的。
   在当前项目里，这个 tum 通常由 model_states_to_topic_tum.py 先生成，来源链路是：
       /gazebo/model_states (scout 真值)
       -> 按 /velodyne_points 时间戳插值
       -> 写成 TUM

2. 再把固定外参 T_base_lidar 乘到 T_world_base 上，得到每一帧的 T_world_lidar，
   然后用这个 T_world_lidar 把该帧雷达点变换到 world 下，最后拼成全局点云。

也支持另一种更直接的模式：
如果输入 TUM 本身就已经表示 T_world_lidar，那么就不再额外乘固定外参，
而是直接用这一帧 T_world_lidar 去左乘该帧雷达点，然后拼接。
"""
import argparse
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import rosbag


def parse_args():
    parser = argparse.ArgumentParser(
        description="根据 ROS bag 点云和对应时间戳的 TUM 真值，离线拼接全局点云地图。"
    )
    parser.add_argument("bag", help="输入 bag 文件路径")
    parser.add_argument(
        "tum",
        help=(
            "输入 TUM 轨迹文件路径。默认把它解释成 T_world_base；"
            "如果配合 --tum-frame lidar 使用，就把它解释成 T_world_lidar"
        ),
    )
    parser.add_argument(
        "--tum-frame",
        choices=("base", "lidar"),
        default="base",
        help=(
            "输入 TUM 的位姿含义：base 表示 T_world_base，"
            "lidar 表示 T_world_lidar。默认 base"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        help="输出 PCD 文件路径，默认 <bag_basename>_global_map.pcd",
    )
    parser.add_argument(
        "--lidar-pose-output",
        help="可选：输出 T_world_lidar 的 TUM 文件路径",
    )
    parser.add_argument(
        "--point-topic",
        default="/velodyne_points",
        help="点云话题，默认 /velodyne_points",
    )
    parser.add_argument(
        "--stamp-source",
        choices=("header", "bag"),
        default="header",
        help="点云时间戳来源：header 或 bag，默认 header",
    )
    parser.add_argument(
        "--sensor-translation",
        nargs=3,
        type=float,
        metavar=("TX", "TY", "TZ"),
        default=(-0.2, 0.0, 0.36),
        help="固定外参 T_base_lidar 的平移部分，默认 -0.2 0 0.36",
    )
    parser.add_argument(
        "--sensor-quaternion",
        nargs=4,
        type=float,
        metavar=("QX", "QY", "QZ", "QW"),
        default=(0.0, 0.0, 0.0, 1.0),
        help="固定外参 T_base_lidar 的旋转四元数，默认单位四元数",
    )
    parser.add_argument(
        "--pose-tolerance-ns",
        type=int,
        default=1000,
        help="匹配位姿和点云时间戳时允许的最大误差，单位 ns，默认 1000",
    )
    return parser.parse_args()


def default_output_path(bag_path):
    stem = os.path.splitext(os.path.basename(bag_path))[0]
    return os.path.join(os.getcwd(), f"{stem}_global_map.pcd")


def default_lidar_pose_output_path(bag_path):
    stem = os.path.splitext(os.path.basename(bag_path))[0]
    return os.path.join(os.getcwd(), f"{stem}_gt_lidar_world.tum")


def normalize_quaternion(quat):
    norm = math.sqrt(sum(component * component for component in quat))
    if norm <= 1e-12:
        raise ValueError("Quaternion norm is zero.")
    return tuple(component / norm for component in quat)


def quaternion_to_rotation_matrix(quat):
    x, y, z, w = normalize_quaternion(quat)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quaternion(rotation_matrix):
    m00 = rotation_matrix[0, 0]
    m11 = rotation_matrix[1, 1]
    m22 = rotation_matrix[2, 2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / s
        qy = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / s
        qz = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / s
        qx = 0.25 * s
        qy = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s
        qz = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / s
        qx = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s
        qy = 0.25 * s
        qz = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / s
        qx = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s
        qy = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s
        qz = 0.25 * s

    return normalize_quaternion((qx, qy, qz, qw))


def make_transform_matrix(translation, quaternion):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_to_rotation_matrix(quaternion)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64)
    return transform


def load_tum_as_T_world_base_map(tum_path):
    timestamp_keys = []
    T_world_base_by_stamp = {}

    # 这里读取的 tum_path 就是本脚本里 T_world_base 的直接来源。
    # 它不是在这里通过 bag 再反推出来的，而是外部先准备好的输入真值文件。
    #
    # 在你当前这套流程里，通常这个文件来自：
    #   1) /gazebo/model_states 中 scout 的真值位姿
    #   2) 按 /velodyne_points 的时间戳进行插值对齐
    #   3) 写成 TUM 文件
    #
    # 因此，这个函数做的只是“读取并解释”：
    #   TUM 每一行 -> 一个时间戳对应的 T_world_base
    with open(tum_path, "r", encoding="ascii") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) != 8:
                raise RuntimeError(f"Invalid TUM line: {line}")

            stamp = float(parts[0])
            timestamp_key = int(round(stamp * 1e9))
            translation_world_base = (
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
            )
            quaternion = tuple(float(value) for value in parts[4:8])

            # 这里把一行 TUM 明确解释成 T_world_base：
            # 它表示“base_link 坐标系中的点，左乘这个变换后，会到 world 坐标系下”。
            #
            # 也可以更直白地理解成：
            #   这一行给出的 xyz + quaternion
            #   就是 base_link 在 world 中的真实位置与朝向。
            timestamp_keys.append(timestamp_key)
            T_world_base_by_stamp[timestamp_key] = make_transform_matrix(
                translation_world_base, quaternion
            )

    if not timestamp_keys:
        raise RuntimeError(f"No poses found in TUM file '{tum_path}'.")

    timestamp_keys.sort()
    return np.asarray(timestamp_keys, dtype=np.int64), T_world_base_by_stamp


def extract_stamp(msg, bag_time, stamp_source):
    if stamp_source == "bag":
        return bag_time.to_sec()

    header = getattr(msg, "header", None)
    if header is None:
        raise RuntimeError("Point cloud messages do not have a header; use --stamp-source bag.")

    return header.stamp.to_sec()


def lookup_T_world_base(timestamp_key, timestamp_keys, T_world_base_by_stamp, tolerance_ns):
    # 这里根据当前点云帧的时间戳，去查这一帧应该使用哪个 T_world_base。
    # 如果时间戳完全一致就直接取；否则在容差内取最近的那个。
    if timestamp_key in T_world_base_by_stamp:
        return T_world_base_by_stamp[timestamp_key]

    insert_idx = np.searchsorted(timestamp_keys, timestamp_key)
    candidates = []
    if insert_idx > 0:
        candidates.append(timestamp_keys[insert_idx - 1])
    if insert_idx < len(timestamp_keys):
        candidates.append(timestamp_keys[insert_idx])

    if not candidates:
        raise KeyError(timestamp_key)

    best_key = min(candidates, key=lambda candidate: abs(candidate - timestamp_key))
    if abs(best_key - timestamp_key) > tolerance_ns:
        raise KeyError(timestamp_key)
    return T_world_base_by_stamp[best_key]


def pointcloud_dtype(point_step, is_bigendian):
    endian = ">" if is_bigendian else "<"
    return np.dtype(
        {
            "names": ["x", "y", "z", "intensity"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [0, 4, 8, 12],
            "itemsize": point_step,
        }
    )


def pointcloud_to_xyzi(msg):
    dtype = pointcloud_dtype(msg.point_step, msg.is_bigendian)
    count = msg.width * msg.height
    raw = np.frombuffer(msg.data, dtype=dtype, count=count)
    xyz = np.column_stack((raw["x"], raw["y"], raw["z"])).astype(np.float32, copy=False)
    intensity = np.asarray(raw["intensity"], dtype=np.float32)

    valid_mask = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid_mask]
    intensity = intensity[valid_mask]
    # 这里保留所有有效雷达点，不做任何降采样。
    return xyz, intensity


def transform_points_with_T_world_lidar(T_world_lidar, xyz_lidar):
    # 左乘、列向量写法是：
    #   p_world = T_world_lidar * p_lidar
    #
    # 为了高效批量处理点，这里在 NumPy 中写成等价的矩阵形式：
    #   P_world = (R_world_lidar @ P_lidar^T)^T + t_world_lidar
    R_world_lidar = T_world_lidar[:3, :3].astype(np.float32, copy=False)
    t_world_lidar = T_world_lidar[:3, 3].astype(np.float32, copy=False)
    return (R_world_lidar @ xyz_lidar.T).T + t_world_lidar


def write_tum_pose(handle, stamp, T_world_lidar):
    translation_world_lidar = T_world_lidar[:3, 3]
    quaternion_world_lidar = rotation_matrix_to_quaternion(T_world_lidar[:3, :3])
    handle.write(
        f"{stamp:.9f} "
        f"{translation_world_lidar[0]:.9f} {translation_world_lidar[1]:.9f} {translation_world_lidar[2]:.9f} "
        f"{quaternion_world_lidar[0]:.9f} {quaternion_world_lidar[1]:.9f} "
        f"{quaternion_world_lidar[2]:.9f} {quaternion_world_lidar[3]:.9f}\n"
    )


def write_pcd_header(handle, point_count):
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {point_count}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {point_count}\n"
        "DATA binary\n"
    )
    handle.write(header.encode("ascii"))


def stitch_map(
    bag_path,
    tum_path,
    output_path,
    lidar_pose_output_path,
    tum_frame,
    point_topic,
    stamp_source,
    sensor_translation,
    sensor_quaternion,
    pose_tolerance_ns,
):
    timestamp_keys, T_world_pose_by_stamp = load_tum_as_T_world_base_map(tum_path)
    T_base_lidar = None
    if tum_frame == "base":
        T_base_lidar = make_transform_matrix(sensor_translation, sensor_quaternion)
        # base 模式：
        #   输入 TUM 表示 T_world_base
        #   需要再乘固定外参 T_base_lidar
        #   得到 T_world_lidar = T_world_base * T_base_lidar
    else:
        # lidar 模式：
        #   输入 TUM 直接表示 T_world_lidar
        #   不再做任何额外外参变换
        pass

    point_count = 0
    cloud_messages = 0
    missing_poses = 0
    written_lidar_poses = 0

    output_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(output_dir, exist_ok=True)
    if lidar_pose_output_path:
        lidar_pose_dir = os.path.dirname(os.path.abspath(lidar_pose_output_path)) or "."
        os.makedirs(lidar_pose_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        prefix="global_map_body_", suffix=".bin", dir=output_dir, delete=False
    ) as body_handle:
        temp_body_path = body_handle.name
        lidar_pose_handle = None

        try:
            if lidar_pose_output_path:
                lidar_pose_handle = open(lidar_pose_output_path, "w", encoding="ascii")

            with rosbag.Bag(bag_path, "r") as bag:
                for _, msg, bag_time in bag.read_messages(topics=[point_topic]):
                    cloud_messages += 1
                    stamp = extract_stamp(msg, bag_time, stamp_source)
                    timestamp_key = int(round(stamp * 1e9))

                    try:
                        T_world_pose = lookup_T_world_base(
                            timestamp_key,
                            timestamp_keys,
                            T_world_pose_by_stamp,
                            pose_tolerance_ns,
                        )
                    except KeyError:
                        missing_poses += 1
                        continue

                    if tum_frame == "base":
                        # 左乘、列向量习惯下：
                        #   T_world_lidar = T_world_base * T_base_lidar
                        T_world_lidar = T_world_pose @ T_base_lidar
                    else:
                        # 左乘、列向量习惯下：
                        #   p_world = T_world_lidar * p_lidar
                        # 这里输入 TUM 本身已经是 T_world_lidar。
                        T_world_lidar = T_world_pose

                    if lidar_pose_handle is not None:
                        write_tum_pose(lidar_pose_handle, stamp, T_world_lidar)
                        written_lidar_poses += 1

                    xyz_sensor, intensity = pointcloud_to_xyzi(msg)
                    if xyz_sensor.size == 0:
                        continue

                    xyz_world = transform_points_with_T_world_lidar(T_world_lidar, xyz_sensor)
                    xyzi = np.column_stack((xyz_world, intensity)).astype(np.float32, copy=False)
                    xyzi.tofile(body_handle)
                    point_count += xyzi.shape[0]

            with open(output_path, "wb") as output_handle, open(temp_body_path, "rb") as body_reader:
                write_pcd_header(output_handle, point_count)
                shutil.copyfileobj(body_reader, output_handle)
        finally:
            if lidar_pose_handle is not None:
                lidar_pose_handle.close()
            if os.path.exists(temp_body_path):
                os.remove(temp_body_path)

    return point_count, cloud_messages, missing_poses, written_lidar_poses


def main():
    args = parse_args()
    output_path = args.output or default_output_path(args.bag)
    lidar_pose_output_path = args.lidar_pose_output

    try:
        point_count, cloud_messages, missing_poses, written_lidar_poses = stitch_map(
            bag_path=args.bag,
            tum_path=args.tum,
            output_path=output_path,
            lidar_pose_output_path=lidar_pose_output_path,
            tum_frame=args.tum_frame,
            point_topic=args.point_topic,
            stamp_source=args.stamp_source,
            sensor_translation=args.sensor_translation,
            sensor_quaternion=args.sensor_quaternion,
            pose_tolerance_ns=args.pose_tolerance_ns,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Output: {output_path}")
    print(f"TUM frame: {args.tum_frame}")
    print(f"Point topic: {args.point_topic}")
    print(f"Cloud messages processed: {cloud_messages}")
    print(f"Missing poses: {missing_poses}")
    print(f"Written points: {point_count}")
    if lidar_pose_output_path:
        print(f"Lidar pose output: {lidar_pose_output_path}")
        print(f"Written lidar poses: {written_lidar_poses}")


if __name__ == "__main__":
    main()
