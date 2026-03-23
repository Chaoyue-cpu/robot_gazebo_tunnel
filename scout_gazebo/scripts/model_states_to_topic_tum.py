#!/usr/bin/env python3
import argparse
import bisect
import math
import os
import sys

import rosbag


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Export a model pose from /gazebo/model_states to TUM format at the "
            "timestamps of another topic."
        )
    )
    parser.add_argument("bag", help="Input ROS bag file")
    parser.add_argument(
        "-o",
        "--output",
        help="Output TUM file path (default: <bag_basename>_<model>_at_<topic>.tum)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="scout",
        help="Model name in /gazebo/model_states (default: scout)",
    )
    parser.add_argument(
        "--model-topic",
        default="/gazebo/model_states",
        help="Model states topic name (default: /gazebo/model_states)",
    )
    parser.add_argument(
        "--sample-topic",
        default="/velodyne_points",
        help="Topic that provides output timestamps (default: /velodyne_points)",
    )
    parser.add_argument(
        "--sample-stamp-source",
        choices=("header", "bag"),
        default="header",
        help="Use message header stamp or bag time from the sample topic (default: header)",
    )
    parser.add_argument(
        "--match-mode",
        choices=("interpolate", "nearest"),
        default="interpolate",
        help=(
            "How to align dense model states to sample timestamps: interpolate or "
            "pick the nearest model state sample (default: interpolate)"
        ),
    )
    parser.add_argument(
        "--dedup-samples",
        action="store_true",
        help="Skip repeated or non-increasing sample timestamps",
    )
    return parser.parse_args()


def default_output_path(bag_path, model_name, sample_topic):
    stem = os.path.splitext(os.path.basename(bag_path))[0]
    topic_suffix = sample_topic.strip("/").replace("/", "_") or "topic"
    return os.path.join(
        os.getcwd(), f"{stem}_{model_name}_at_{topic_suffix}.tum"
    )


def normalize_quaternion(quat):
    norm = math.sqrt(sum(component * component for component in quat))
    if norm <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return tuple(component / norm for component in quat)


def slerp(q0, q1, ratio):
    q0 = normalize_quaternion(q0)
    q1 = normalize_quaternion(q1)

    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = tuple(-component for component in q1)
        dot = -dot

    if dot > 0.9995:
        blended = tuple(a + ratio * (b - a) for a, b in zip(q0, q1))
        return normalize_quaternion(blended)

    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * ratio
    sin_theta = math.sin(theta)

    scale0 = math.sin(theta_0 - theta) / sin_theta_0
    scale1 = sin_theta / sin_theta_0
    return tuple(scale0 * a + scale1 * b for a, b in zip(q0, q1))


def load_model_states(bag_path, topic_name, model_name):
    times = []
    poses = []
    skipped = 0
    seen_model = False

    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, t in bag.read_messages(topics=[topic_name]):
            if model_name not in msg.name:
                continue

            seen_model = True
            stamp = t.to_sec()
            if times and stamp <= times[-1]:
                skipped += 1
                continue

            idx = msg.name.index(model_name)
            pose = msg.pose[idx]
            times.append(stamp)
            poses.append(
                (
                    (pose.position.x, pose.position.y, pose.position.z),
                    (
                        pose.orientation.x,
                        pose.orientation.y,
                        pose.orientation.z,
                        pose.orientation.w,
                    ),
                )
            )

    if not seen_model:
        raise RuntimeError(
            f"Model '{model_name}' was not found on topic '{topic_name}' in bag '{bag_path}'."
        )
    if len(times) < 2:
        raise RuntimeError("Not enough model state samples to interpolate.")

    return times, poses, skipped


def extract_sample_stamp(msg, bag_time, stamp_source):
    if stamp_source == "bag":
        return bag_time.to_sec()

    header = getattr(msg, "header", None)
    if header is None:
        raise RuntimeError("Sample topic messages do not have a header; use --sample-stamp-source bag.")

    return header.stamp.to_sec()


def interpolate_pose(times, poses, stamp):
    index = bisect.bisect_left(times, stamp)
    if index <= 0:
        return poses[0]
    if index >= len(times):
        return poses[-1]

    t1 = times[index - 1]
    t2 = times[index]
    pose1 = poses[index - 1]
    pose2 = poses[index]

    if stamp <= t1:
        return pose1
    if stamp >= t2:
        return pose2

    ratio = (stamp - t1) / (t2 - t1)
    pos1, quat1 = pose1
    pos2, quat2 = pose2

    position = tuple(a + ratio * (b - a) for a, b in zip(pos1, pos2))
    orientation = slerp(quat1, quat2, ratio)
    return position, orientation


def nearest_pose(times, poses, stamp):
    index = bisect.bisect_left(times, stamp)
    if index <= 0:
        return poses[0]
    if index >= len(times):
        return poses[-1]

    before_idx = index - 1
    after_idx = index
    if abs(times[after_idx] - stamp) < abs(stamp - times[before_idx]):
        return poses[after_idx]
    return poses[before_idx]


def export_tum_at_topic(
    bag_path,
    model_topic,
    model_name,
    sample_topic,
    sample_stamp_source,
    match_mode,
    output_path,
    dedup_samples,
):
    times, poses, skipped_model_states = load_model_states(bag_path, model_topic, model_name)

    written = 0
    skipped_samples = 0
    last_sample_stamp = None
    sample_messages = 0

    with rosbag.Bag(bag_path, "r") as bag, open(output_path, "w", encoding="ascii") as out:
        for _, msg, bag_time in bag.read_messages(topics=[sample_topic]):
            sample_messages += 1
            stamp = extract_sample_stamp(msg, bag_time, sample_stamp_source)

            if dedup_samples and last_sample_stamp is not None and stamp <= last_sample_stamp:
                skipped_samples += 1
                continue

            if match_mode == "nearest":
                position, orientation = nearest_pose(times, poses, stamp)
            else:
                position, orientation = interpolate_pose(times, poses, stamp)
            out.write(
                f"{stamp:.9f} "
                f"{position[0]:.9f} {position[1]:.9f} {position[2]:.9f} "
                f"{orientation[0]:.9f} {orientation[1]:.9f} "
                f"{orientation[2]:.9f} {orientation[3]:.9f}\n"
            )
            last_sample_stamp = stamp
            written += 1

    if sample_messages == 0:
        raise RuntimeError(f"No messages found on sample topic '{sample_topic}'.")

    return written, skipped_model_states, skipped_samples


def main():
    args = parse_args()
    output_path = args.output or default_output_path(args.bag, args.model, args.sample_topic)

    try:
        written, skipped_model_states, skipped_samples = export_tum_at_topic(
            bag_path=args.bag,
            model_topic=args.model_topic,
            model_name=args.model,
            sample_topic=args.sample_topic,
            sample_stamp_source=args.sample_stamp_source,
            match_mode=args.match_mode,
            output_path=output_path,
            dedup_samples=args.dedup_samples,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Output: {output_path}")
    print(f"Model: {args.model}")
    print(f"Model topic: {args.model_topic}")
    print(f"Sample topic: {args.sample_topic}")
    print(f"Sample stamp source: {args.sample_stamp_source}")
    print(f"Match mode: {args.match_mode}")
    print(f"Written poses: {written}")
    print(f"Skipped duplicate/non-increasing model state timestamps: {skipped_model_states}")
    if args.dedup_samples:
        print(f"Skipped duplicate/non-increasing sample timestamps: {skipped_samples}")


if __name__ == "__main__":
    main()
