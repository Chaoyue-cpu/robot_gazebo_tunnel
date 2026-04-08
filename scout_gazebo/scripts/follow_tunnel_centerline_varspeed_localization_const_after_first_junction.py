#!/usr/bin/env python3

import math

import rospy

from follow_tunnel_centerline_varspeed import clamp
from follow_tunnel_centerline_varspeed_localization import (
    TunnelCenterlineFollowerVarSpeedLocalization,
)


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class TunnelCenterlineFollowerVarSpeedLocalizationConstAfterFirstJunction(
    TunnelCenterlineFollowerVarSpeedLocalization
):
    def __init__(self):
        super().__init__()
        # Keep the long third segment stable, and only switch to fixed-speed
        # centerline tracking after the actual first side junction.
        self.constant_speed_segment_start_index = int(
            rospy.get_param("~constant_speed_segment_start_index", 2)
        )
        self.constant_speed_start_s = float(rospy.get_param("~constant_speed_start_s", -1.0))
        self.constant_linear_speed = float(rospy.get_param("~constant_linear_speed", 0.70))
        self.constant_segment_lookahead = float(
            rospy.get_param("~constant_segment_lookahead", self.lookahead)
        )
        self.constant_heading_gain = float(
            rospy.get_param("~constant_heading_gain", self.heading_gain)
        )
        self.constant_lateral_gain = float(rospy.get_param("~constant_lateral_gain", 0.85))
        self.stabilized_segment_indices = set(
            int(idx) for idx in rospy.get_param("~stabilized_segment_indices", [2])
        )
        self.stabilized_lookahead = float(
            rospy.get_param("~stabilized_lookahead", max(self.lookahead, 3.8))
        )
        self.heading_deadband = float(rospy.get_param("~heading_deadband", 0.02))
        self.cross_track_deadband = float(rospy.get_param("~cross_track_deadband", 0.03))
        self.angular_accel_limit = float(rospy.get_param("~angular_accel_limit", 0.60))
        self.stabilized_max_angular_speed = float(
            rospy.get_param("~stabilized_max_angular_speed", 0.30)
        )
        self.dense_zone_s_min = float(rospy.get_param("~dense_zone_s_min", 123.3))
        self.dense_zone_s_max = float(rospy.get_param("~dense_zone_s_max", 143.3))
        self.dense_zone_speed_cap = float(rospy.get_param("~dense_zone_speed_cap", 0.50))
        self.current_angular_cmd = 0.0
        rospy.loginfo(
            "Localization mixed follower ready, const from s >= %.2f m (fallback segment >= %d) at %.2f m/s",
            self.constant_speed_start_s,
            self.constant_speed_segment_start_index,
            self.constant_linear_speed,
        )

    def in_constant_speed_region(self, progress_s):
        if self.constant_speed_start_s >= 0.0:
            return progress_s >= self.constant_speed_start_s
        return self.segment_index_at_s(progress_s) >= self.constant_speed_segment_start_index

    def in_stabilized_region(self, progress_s):
        return self.segment_index_at_s(progress_s) in self.stabilized_segment_indices

    def apply_deadbands(self, heading_error, cross_track_value):
        if abs(heading_error) < self.heading_deadband:
            heading_error = 0.0
        if abs(cross_track_value) < self.cross_track_deadband:
            cross_track_value = 0.0
        return heading_error, cross_track_value

    def apply_dense_zone_speed_cap(self, progress_s, target_linear_x):
        if self.dense_zone_s_min <= progress_s <= self.dense_zone_s_max:
            return min(target_linear_x, self.dense_zone_speed_cap)
        return target_linear_x

    def constant_segment_target(self, x, y):
        segment_index = min(
            self.constant_speed_segment_start_index, len(self.waypoints) - 2
        )
        x0, y0 = self.waypoints[segment_index]
        x1, y1 = self.waypoints[segment_index + 1]
        dx = x1 - x0
        dy = y1 - y0
        segment_length = max(math.hypot(dx, dy), 1e-9)

        along_ratio = ((x - x0) * dx + (y - y0) * dy) / (segment_length * segment_length)
        along_ratio = clamp(along_ratio, 0.0, 1.0)
        along_s = along_ratio * segment_length
        target_s = min(segment_length, along_s + self.constant_segment_lookahead)
        target_ratio = target_s / segment_length

        proj_x = x0 + along_ratio * dx
        proj_y = y0 + along_ratio * dy
        target_x = x0 + target_ratio * dx
        target_y = y0 + target_ratio * dy
        desired_yaw = math.atan2(dy, dx)
        # Positive when the robot is above the centerline for the horizontal third segment.
        signed_cross_track = ((y - y0) * dx - (x - x0) * dy) / segment_length

        return proj_x, proj_y, target_x, target_y, desired_yaw, signed_cross_track

    def run(self):
        rate = rospy.Rate(self.control_rate)

        while not rospy.is_shutdown():
            if self.current_pose is None:
                rate.sleep()
                continue

            x, y, yaw = self.current_pose
            projected_s, cross_track_error = self.project_to_path(x, y)
            self.progress_s = max(self.progress_s, projected_s)

            in_const_region = self.in_constant_speed_region(self.progress_s)
            in_stabilized_region = self.in_stabilized_region(self.progress_s)
            remaining_distance = self.total_length - self.progress_s
            goal_x, goal_y = self.waypoints[-1]
            goal_distance = math.hypot(goal_x - x, goal_y - y)

            if remaining_distance <= self.goal_tolerance and goal_distance <= self.goal_tolerance:
                self.stop_robot()
                rospy.loginfo("Localization mixed follower finished.")
                return

            if in_const_region:
                _, _, target_x, target_y, desired_yaw, signed_cross_track = (
                    self.constant_segment_target(x, y)
                )
                cross_track_error = abs(signed_cross_track)
                heading_error = normalize_angle(desired_yaw - yaw)
                heading_error, signed_cross_track = self.apply_deadbands(
                    heading_error, signed_cross_track
                )
                cross_track_error = abs(signed_cross_track)

                if abs(heading_error) > self.rotate_in_place_angle:
                    target_linear_x = 0.0
                else:
                    target_linear_x = self.constant_linear_speed
                    if remaining_distance < self.slowdown_distance:
                        target_linear_x *= max(0.18, remaining_distance / self.slowdown_distance)
                    if remaining_distance > self.goal_tolerance:
                        target_linear_x = max(self.min_linear_speed, target_linear_x)
                target_linear_x = self.apply_dense_zone_speed_cap(
                    self.progress_s, target_linear_x
                )
                max_linear_speed = self.constant_linear_speed
                const_angular_z = (
                    self.constant_heading_gain * heading_error
                    - self.constant_lateral_gain * signed_cross_track
                )
            else:
                active_lookahead = (
                    self.stabilized_lookahead if in_stabilized_region else self.lookahead
                )
                target_s = min(self.total_length, self.progress_s + active_lookahead)
                target_x, target_y = self.point_at_s(target_s)
                dx = target_x - x
                dy = target_y - y
                local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
                local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
                lookahead_distance = max(math.hypot(local_x, local_y), 0.25)
                heading_error = math.atan2(local_y, max(local_x, 0.05))
                curvature = 2.0 * local_y / max(lookahead_distance * lookahead_distance, 0.20)
                if in_stabilized_region:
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
                    heading_scale = max(
                        0.25, 1.0 - abs(heading_error) / self.rotate_in_place_angle
                    )
                    curvature_scale = 1.0 / (
                        1.0 + self.curvature_speed_gain * abs(curvature)
                    )
                    cross_track_scale = 1.0 / (
                        1.0 + self.cross_track_speed_gain * max(cross_track_error, 0.0)
                    )
                    target_linear_x = (
                        profile_speed * heading_scale * curvature_scale * cross_track_scale
                    )
                    if remaining_distance > self.goal_tolerance:
                        target_linear_x = max(self.min_linear_speed, target_linear_x)
                target_linear_x = self.apply_dense_zone_speed_cap(
                    self.progress_s, target_linear_x
                )
                max_linear_speed = self.max_linear_speed

            target_linear_x = clamp(target_linear_x, 0.0, max_linear_speed)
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

            if in_const_region:
                target_angular_z = const_angular_z
            else:
                target_angular_z = linear_x * curvature + self.heading_gain * heading_error
            max_angular_speed = (
                self.stabilized_max_angular_speed
                if in_stabilized_region
                else self.max_angular_speed
            )
            target_angular_z = clamp(
                target_angular_z, -max_angular_speed, max_angular_speed
            )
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
                "mode=%s, stable=%s, progress=%.2f/%.2f m, cross_track=%.3f m, v_cmd=%.3f, w_cmd=%.3f",
                "const" if in_const_region else "varspeed",
                "yes" if in_stabilized_region else "no",
                self.progress_s,
                self.total_length,
                cross_track_error,
                linear_x,
                angular_z,
            )
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_localization_const_after_first_junction")
    follower = TunnelCenterlineFollowerVarSpeedLocalizationConstAfterFirstJunction()
    follower.run()
