#!/usr/bin/env python3

import argparse
import math
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert a base-frame TUM trajectory to a LiDAR-frame TUM trajectory using "
            "a fixed T_base_lidar extrinsic."
        )
    )
    parser.add_argument("input_tum", help="Input base-frame TUM")
    parser.add_argument("output_tum", help="Output lidar-frame TUM")
    parser.add_argument("--tx", type=float, default=-0.2, help="T_base_lidar x (m)")
    parser.add_argument("--ty", type=float, default=0.0, help="T_base_lidar y (m)")
    parser.add_argument("--tz", type=float, default=0.45081, help="T_base_lidar z (m)")
    parser.add_argument("--qx", type=float, default=0.0, help="T_base_lidar qx")
    parser.add_argument("--qy", type=float, default=0.0, help="T_base_lidar qy")
    parser.add_argument("--qz", type=float, default=0.0, help="T_base_lidar qz")
    parser.add_argument("--qw", type=float, default=1.0, help="T_base_lidar qw")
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


def rotmat_to_quat(rotation):
    trace = rotation[0, 0] + rotation[1, 1] + rotation[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        qw = (rotation[2, 1] - rotation[1, 2]) / s
        qx = 0.25 * s
        qy = (rotation[0, 1] + rotation[1, 0]) / s
        qz = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        qw = (rotation[0, 2] - rotation[2, 0]) / s
        qx = (rotation[0, 1] + rotation[1, 0]) / s
        qy = 0.25 * s
        qz = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        qw = (rotation[1, 0] - rotation[0, 1]) / s
        qx = (rotation[0, 2] + rotation[2, 0]) / s
        qy = (rotation[1, 2] + rotation[2, 1]) / s
        qz = 0.25 * s
    return normalize_quaternion(qx, qy, qz, qw)


def main():
    args = parse_args()
    rotation_base_lidar = quat_to_rotmat(args.qx, args.qy, args.qz, args.qw)
    translation_base_lidar = np.array([args.tx, args.ty, args.tz], dtype=np.float64)

    written = 0
    with open(args.input_tum, "r", encoding="ascii") as src, open(
        args.output_tum, "w", encoding="ascii"
    ) as dst:
        for line in src:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                continue

            stamp = parts[0]
            tx, ty, tz = map(float, parts[1:4])
            qx, qy, qz, qw = map(float, parts[4:8])

            rotation_world_base = quat_to_rotmat(qx, qy, qz, qw)
            translation_world_base = np.array([tx, ty, tz], dtype=np.float64)

            rotation_world_lidar = rotation_world_base @ rotation_base_lidar
            translation_world_lidar = (
                rotation_world_base @ translation_base_lidar + translation_world_base
            )
            out_qx, out_qy, out_qz, out_qw = rotmat_to_quat(rotation_world_lidar)

            dst.write(
                f"{stamp} "
                f"{translation_world_lidar[0]:.9f} {translation_world_lidar[1]:.9f} {translation_world_lidar[2]:.9f} "
                f"{out_qx:.9f} {out_qy:.9f} {out_qz:.9f} {out_qw:.9f}\n"
            )
            written += 1

    print(f"Output: {args.output_tum}")
    print(f"Written poses: {written}")
    print(
        "Used T_base_lidar = "
        f"[t=({args.tx:.6f}, {args.ty:.6f}, {args.tz:.6f}), "
        f"q=({args.qx:.6f}, {args.qy:.6f}, {args.qz:.6f}, {args.qw:.6f})]"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
