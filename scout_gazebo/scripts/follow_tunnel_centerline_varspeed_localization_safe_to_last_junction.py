#!/usr/bin/env python3

import math
import threading

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2

from follow_tunnel_centerline_varspeed import clamp
from follow_tunnel_centerline_varspeed_localization import (
    TunnelCenterlineFollowerVarSpeedLocalization,
)


class TunnelCenterlineFollowerVarSpeedLocalizationSafeToLastJunction(
    TunnelCenterlineFollowerVarSpeedLocalization
):
    def __init__(self):
        super().__init__()
        self.angular_accel_limit = float(rospy.get_param("~angular_accel_limit", 0.50))
        self.heading_deadband = float(rospy.get_param("~heading_deadband", 0.02))
        self.cross_track_deadband = float(rospy.get_param("~cross_track_deadband", 0.03))
        self.current_angular_cmd = 0.0
        self.velodyne_topic = rospy.get_param("~velodyne_topic", "/velodyne_points")
        self.enable_obstacle_guard = bool(rospy.get_param("~enable_obstacle_guard", True))
        self.obstacle_guard_forward_range = float(
            rospy.get_param("~obstacle_guard_forward_range", 7.0)
        )
        self.obstacle_guard_stop_distance = float(
            rospy.get_param("~obstacle_guard_stop_distance", 1.10)
        )
        self.obstacle_guard_slow_distance = float(
            rospy.get_param("~obstacle_guard_slow_distance", 2.80)
        )
        self.obstacle_guard_half_width = float(rospy.get_param("~obstacle_guard_half_width", 0.60))
        self.obstacle_guard_z_min = float(rospy.get_param("~obstacle_guard_z_min", -0.45))
        self.obstacle_guard_z_max = float(rospy.get_param("~obstacle_guard_z_max", 1.20))
        self.obstacle_guard_min_points = int(rospy.get_param("~obstacle_guard_min_points", 6))
        self.obstacle_guard_timeout = float(rospy.get_param("~obstacle_guard_timeout", 0.40))
        self._front_obstacle_distance = float("inf")
        self._front_obstacle_points = 0
        self._front_obstacle_stamp = None
        self._pc_lock = threading.Lock()

        if self.enable_obstacle_guard:
            self.pc_sub = rospy.Subscriber(
                self.velodyne_topic, PointCloud2, self._on_pointcloud, queue_size=1
            )
        self.use_nonperiodic_speed_profile = bool(
            rospy.get_param("~use_nonperiodic_speed_profile", True)
        )
        self.nonperiodic_bin_size = float(rospy.get_param("~nonperiodic_bin_size", 3.6))
        self.nonperiodic_jitter_amp = float(rospy.get_param("~nonperiodic_jitter_amp", 0.12))

        # [progress_ratio(0..1), speed_scale_multiplier]
        default_nonperiodic_knots = [
            [0.00, 0.95],
            [0.07, 1.30],
            [0.16, 0.72],
            [0.24, 1.36],
            [0.33, 0.78],
            [0.43, 1.40],
            [0.55, 0.70],
            [0.66, 1.34],
            [0.77, 0.74],
            [0.88, 1.22],
            [1.00, 0.92],
        ]
        raw_knots = rospy.get_param("~nonperiodic_speed_knots", default_nonperiodic_knots)
        self.nonperiodic_speed_knots = []
        for entry in raw_knots:
            if len(entry) != 2:
                continue
            ratio = clamp(float(entry[0]), 0.0, 1.0)
            scale = max(0.18, float(entry[1]))
            self.nonperiodic_speed_knots.append((ratio, scale))
        if not self.nonperiodic_speed_knots:
            self.nonperiodic_speed_knots = [(0.0, 1.0), (1.0, 1.0)]
        self.nonperiodic_speed_knots.sort(key=lambda x: x[0])
        if self.nonperiodic_speed_knots[0][0] > 0.0:
            self.nonperiodic_speed_knots.insert(0, (0.0, self.nonperiodic_speed_knots[0][1]))
        if self.nonperiodic_speed_knots[-1][0] < 1.0:
            self.nonperiodic_speed_knots.append((1.0, self.nonperiodic_speed_knots[-1][1]))

        default_windows = [
            # [s_min, s_max, linear_speed_cap, angular_speed_cap, lookahead_override]
            [106.0, 128.0, 0.52, 0.35, 3.2],
            [128.0, 152.0, 0.42, 0.28, 3.6],
        ]
        self.safety_windows = []
        raw_windows = rospy.get_param("~safety_windows", default_windows)
        for entry in raw_windows:
            if len(entry) != 5:
                continue
            s_min, s_max, speed_cap, angular_cap, lookahead_override = entry
            self.safety_windows.append(
                (
                    float(min(s_min, s_max)),
                    float(max(s_min, s_max)),
                    float(speed_cap),
                    float(angular_cap),
                    float(lookahead_override),
                )
            )
        rospy.loginfo(
            "Localization safe varspeed follower ready, safety_windows=%s, nonperiodic=%s",
            self.safety_windows,
            self.use_nonperiodic_speed_profile,
        )

    @staticmethod
    def _extract_xyz(msg):
        field_map = {f.name: f for f in msg.fields}
        if ("x" not in field_map) or ("y" not in field_map) or ("z" not in field_map):
            return np.empty((0, 3), dtype=np.float32)
        fx, fy, fz = field_map["x"], field_map["y"], field_map["z"]
        if fx.datatype != 7 or fy.datatype != 7 or fz.datatype != 7:
            return np.empty((0, 3), dtype=np.float32)
        n = int(msg.width) * int(msg.height)
        if n <= 0:
            return np.empty((0, 3), dtype=np.float32)
        endian = ">" if msg.is_bigendian else "<"
        x = np.ndarray(
            shape=(n,),
            dtype=np.dtype(endian + "f4"),
            buffer=msg.data,
            offset=fx.offset,
            strides=(msg.point_step,),
        )
        y = np.ndarray(
            shape=(n,),
            dtype=np.dtype(endian + "f4"),
            buffer=msg.data,
            offset=fy.offset,
            strides=(msg.point_step,),
        )
        z = np.ndarray(
            shape=(n,),
            dtype=np.dtype(endian + "f4"),
            buffer=msg.data,
            offset=fz.offset,
            strides=(msg.point_step,),
        )
        pts = np.column_stack((x, y, z))
        return pts[np.isfinite(pts).all(axis=1)]

    def _on_pointcloud(self, msg):
        pts = self._extract_xyz(msg)
        if pts.shape[0] == 0:
            with self._pc_lock:
                self._front_obstacle_distance = float("inf")
                self._front_obstacle_points = 0
                self._front_obstacle_stamp = rospy.Time.now()
            return
        mask = (
            (pts[:, 0] > 0.0)
            & (pts[:, 0] < self.obstacle_guard_forward_range)
            & (np.abs(pts[:, 1]) < self.obstacle_guard_half_width)
            & (pts[:, 2] > self.obstacle_guard_z_min)
            & (pts[:, 2] < self.obstacle_guard_z_max)
        )
        roi = pts[mask]
        min_dist = float(np.min(roi[:, 0])) if roi.shape[0] > 0 else float("inf")
        with self._pc_lock:
            self._front_obstacle_distance = min_dist
            self._front_obstacle_points = int(roi.shape[0])
            self._front_obstacle_stamp = msg.header.stamp if msg.header.stamp else rospy.Time.now()

    def obstacle_speed_cap_scale(self):
        if not self.enable_obstacle_guard:
            return 1.0
        now = rospy.Time.now()
        with self._pc_lock:
            d = self._front_obstacle_distance
            points = self._front_obstacle_points
            stamp = self._front_obstacle_stamp
        if stamp is None:
            return 0.45
        if (now - stamp).to_sec() > self.obstacle_guard_timeout:
            return 0.45
        if points < self.obstacle_guard_min_points:
            return 1.0
        if d <= self.obstacle_guard_stop_distance:
            return 0.0
        if d < self.obstacle_guard_slow_distance:
            ratio = (d - self.obstacle_guard_stop_distance) / max(
                self.obstacle_guard_slow_distance - self.obstacle_guard_stop_distance, 1e-3
            )
            return clamp(ratio, 0.0, 1.0)
        return 1.0

    def safety_profile_at_s(self, progress_s):
        for s_min, s_max, speed_cap, angular_cap, lookahead_override in self.safety_windows:
            if s_min <= progress_s <= s_max:
                return speed_cap, angular_cap, lookahead_override
        return None

    @staticmethod
    def _stable_hash01(index_value):
        value = math.sin(index_value * 12.9898 + 78.233) * 43758.5453
        return value - math.floor(value)

    def nonperiodic_scale_at_s(self, progress_s):
        progress_ratio = clamp(progress_s / max(self.total_length, 1e-3), 0.0, 1.0)
        knots = self.nonperiodic_speed_knots
        for i in range(1, len(knots)):
            r0, v0 = knots[i - 1]
            r1, v1 = knots[i]
            if progress_ratio <= r1:
                span = max(r1 - r0, 1e-6)
                alpha = (progress_ratio - r0) / span
                base = (1.0 - alpha) * v0 + alpha * v1
                break
        else:
            base = knots[-1][1]

        bin_id = int(progress_s / max(self.nonperiodic_bin_size, 1e-3))
        jitter = (self._stable_hash01(bin_id) - 0.5) * 2.0 * self.nonperiodic_jitter_amp
        return max(0.18, base * (1.0 + jitter))

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        if not self.use_nonperiodic_speed_profile:
            return super().compute_speed_profile_scale(progress_s, elapsed_time, remaining_distance)

        segment_index = self.segment_index_at_s(progress_s)
        base_scale = self.base_scale_for_segment(segment_index)
        if segment_index in self.variable_speed_segments:
            variation_scale = self.nonperiodic_scale_at_s(progress_s)
        else:
            variation_scale = 1.0

        return clamp(
            base_scale * variation_scale * self.transition_and_end_scale(progress_s, remaining_distance),
            0.18,
            self.speed_scale_max,
        )

    def apply_deadbands(self, heading_error, cross_track_error):
        if abs(heading_error) < self.heading_deadband:
            heading_error = 0.0
        if abs(cross_track_error) < self.cross_track_deadband:
            cross_track_error = 0.0
        return heading_error, cross_track_error

    def run(self):
        rate = rospy.Rate(self.control_rate)

        while not rospy.is_shutdown():
            if self.current_pose is None:
                rate.sleep()
                continue

            x, y, yaw = self.current_pose
            projected_s, cross_track_error = self.project_to_path(x, y)
            self.progress_s = max(self.progress_s, projected_s)

            safety_profile = self.safety_profile_at_s(self.progress_s)
            if safety_profile is None:
                speed_cap = self.max_linear_speed
                angular_cap = self.max_angular_speed
                active_lookahead = self.lookahead
            else:
                speed_cap, angular_cap, active_lookahead = safety_profile

            target_s = min(self.total_length, self.progress_s + active_lookahead)
            target_x, target_y = self.point_at_s(target_s)

            remaining_distance = self.total_length - self.progress_s
            goal_x, goal_y = self.waypoints[-1]
            goal_distance = math.hypot(goal_x - x, goal_y - y)

            if remaining_distance <= self.goal_tolerance and goal_distance <= self.goal_tolerance:
                self.stop_robot()
                rospy.loginfo("Localization safe varspeed follower finished.")
                return

            dx = target_x - x
            dy = target_y - y
            local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
            local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
            lookahead_distance = max(math.hypot(local_x, local_y), 0.25)
            heading_error = math.atan2(local_y, max(local_x, 0.05))
            curvature = 2.0 * local_y / max(lookahead_distance * lookahead_distance, 0.20)

            heading_error, cross_track_error = self.apply_deadbands(
                heading_error, cross_track_error
            )
            if heading_error == 0.0 and cross_track_error == 0.0:
                curvature = 0.0

            elapsed = (rospy.Time.now() - self.start_time).to_sec()
            profile_scale = self.compute_speed_profile_scale(
                self.progress_s, elapsed, remaining_distance
            )
            profile_speed = self.cruise_speed * profile_scale

            if abs(heading_error) > self.rotate_in_place_angle:
                target_linear_x = 0.0
            else:
                heading_scale = max(0.25, 1.0 - abs(heading_error) / self.rotate_in_place_angle)
                curvature_scale = 1.0 / (1.0 + self.curvature_speed_gain * abs(curvature))
                cross_track_scale = 1.0 / (
                    1.0 + self.cross_track_speed_gain * max(abs(cross_track_error), 0.0)
                )
                target_linear_x = profile_speed * heading_scale * curvature_scale * cross_track_scale
                if remaining_distance > self.goal_tolerance:
                    target_linear_x = max(self.min_linear_speed, target_linear_x)

            obstacle_scale = self.obstacle_speed_cap_scale()
            target_linear_x = clamp(target_linear_x * obstacle_scale, 0.0, speed_cap)
            if target_linear_x >= self.current_linear_cmd:
                self.current_linear_cmd = min(
                    target_linear_x,
                    self.current_linear_cmd + self.accel_limit * self.control_dt,
                )
            else:
                self.current_linear_cmd = max(
                    target_linear_x,
                    self.current_linear_cmd - self.decel_limit * self.control_dt,
                )
            linear_x = self.current_linear_cmd

            target_angular_z = linear_x * curvature + self.heading_gain * heading_error
            target_angular_z = clamp(target_angular_z, -angular_cap, angular_cap)
            max_angular_step = self.angular_accel_limit * self.control_dt
            if target_angular_z >= self.current_angular_cmd:
                self.current_angular_cmd = min(
                    target_angular_z, self.current_angular_cmd + max_angular_step
                )
            else:
                self.current_angular_cmd = max(
                    target_angular_z, self.current_angular_cmd - max_angular_step
                )
            angular_z = self.current_angular_cmd

            self.publish_command(linear_x, angular_z)
            rospy.loginfo_throttle(
                1.0,
                "safe varspeed progress=%.2f/%.2f m, cross_track=%.3f m, v_cmd=%.3f, w_cmd=%.3f, obs_scale=%.2f",
                self.progress_s,
                self.total_length,
                cross_track_error,
                linear_x,
                angular_z,
                obstacle_scale,
            )
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_localization_safe_to_last_junction")
    follower = TunnelCenterlineFollowerVarSpeedLocalizationSafeToLastJunction()
    follower.run()
