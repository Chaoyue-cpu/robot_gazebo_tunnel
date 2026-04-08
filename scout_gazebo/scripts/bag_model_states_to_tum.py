#!/usr/bin/env python3
import argparse
import os
import sys

import rosbag


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a model pose from /gazebo/model_states to TUM format."
    )
    parser.add_argument("bag", help="Input ROS bag file")
    parser.add_argument(
        "-o",
        "--output",
        help="Output TUM file path (default: <bag_basename>_<model>_model_states.tum)",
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
    return parser.parse_args()


def default_output_path(bag_path, model_name):
    stem = os.path.splitext(os.path.basename(bag_path))[0]
    return os.path.join(os.getcwd(), f"{stem}_{model_name}_model_states.tum")


def main():
    args = parse_args()
    output_path = args.output or default_output_path(args.bag, args.model)
    written = 0
    skipped = 0
    last_stamp = None
    seen_model = False

    with rosbag.Bag(args.bag, "r") as bag, open(output_path, "w", encoding="ascii") as out:
        for _, msg, t in bag.read_messages(topics=[args.model_topic]):
            if args.model not in msg.name:
                continue

            seen_model = True
            stamp = t.to_sec()
            if last_stamp is not None and stamp <= last_stamp:
                skipped += 1
                continue

            idx = msg.name.index(args.model)
            pose = msg.pose[idx]
            out.write(
                f"{stamp:.9f} "
                f"{pose.position.x:.9f} {pose.position.y:.9f} {pose.position.z:.9f} "
                f"{pose.orientation.x:.9f} {pose.orientation.y:.9f} "
                f"{pose.orientation.z:.9f} {pose.orientation.w:.9f}\n"
            )
            last_stamp = stamp
            written += 1

    if not seen_model:
        raise RuntimeError(
            f"Model '{args.model}' was not found on topic '{args.model_topic}' in bag '{args.bag}'."
        )

    print(f"Output: {output_path}")
    print(f"Written poses: {written}")
    print(f"Skipped duplicate/non-increasing timestamps: {skipped}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
