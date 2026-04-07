#!/usr/bin/env python3

import math

import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion


def clamp(value, low, high):
    return max(low, min(high, value))


class TunnelCenterlineFollowerVarSpeed:
    def __init__(self):
        # tunnel_3seg.world 默认中轴，终点设在最后一个主岔口中心附近
        default_waypoints = [
            [-10.0, 0.0],
            [14.0, 0.0],
            [18.658742812, 17.386664873],
            [175.158742812, 17.386664873],
        ]

        raw_waypoints = rospy.get_param("~waypoints", default_waypoints)
        if len(raw_waypoints) < 2:
            raise rospy.ROSInitException("~waypoints 至少需要两个点")

        self.waypoints = [(float(point[0]), float(point[1])) for point in raw_waypoints]
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        self.control_rate = float(rospy.get_param("~control_rate", 20.0))
        self.lookahead = float(rospy.get_param("~lookahead", 2.5))
        self.cruise_speed = float(rospy.get_param("~linear_speed", 0.95))
        self.max_linear_speed = float(rospy.get_param("~max_linear_speed", 1.35))
        self.min_linear_speed = float(rospy.get_param("~min_linear_speed", 0.18))
        self.max_angular_speed = float(rospy.get_param("~max_angular_speed", 1.0))
        self.heading_gain = float(rospy.get_param("~heading_gain", 1.4))
        self.goal_tolerance = float(rospy.get_param("~goal_tolerance", 0.4))
        self.slowdown_distance = float(rospy.get_param("~slowdown_distance", 4.0))
        self.rotate_in_place_angle = float(rospy.get_param("~rotate_in_place_angle", 1.0))
        self.curvature_speed_gain = float(rospy.get_param("~curvature_speed_gain", 1.1))
        self.cross_track_speed_gain = float(rospy.get_param("~cross_track_speed_gain", 0.7))
        self.accel_limit = float(rospy.get_param("~accel_limit", 0.75))
        self.decel_limit = float(rospy.get_param("~decel_limit", 1.10))

        # 明显变速参数：进度波 + 时间波 + 脉冲波
        self.speed_variation_period = float(rospy.get_param("~speed_variation_period", 22.0))
        self.speed_variation_phase = float(rospy.get_param("~speed_variation_phase", 0.35))
        self.speed_variation_amp_progress = float(
            rospy.get_param("~speed_variation_amp_progress", 0.30)
        )
        self.speed_variation_amp_time = float(rospy.get_param("~speed_variation_amp_time", 0.22))
        self.speed_variation_time_period = float(
            rospy.get_param("~speed_variation_time_period", 6.5)
        )
        self.speed_variation_amp_pulse = float(rospy.get_param("~speed_variation_amp_pulse", 0.10))
        self.speed_variation_pulse_period = float(
            rospy.get_param("~speed_variation_pulse_period", 3.2)
        )
        self.speed_scale_min = float(rospy.get_param("~speed_scale_min", 0.45))
        self.speed_scale_max = float(rospy.get_param("~speed_scale_max", 1.45))
        self.segment_transition_slowdown = float(
            rospy.get_param("~segment_transition_slowdown", 0.18)
        )
        self.segment_transition_window = float(
            rospy.get_param("~segment_transition_window", 5.5)
        )

        self.cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)

        self.current_pose = None
        self.current_linear_cmd = 0.0
        self.control_dt = 1.0 / max(self.control_rate, 1e-3)
        self.progress_s = 0.0
        self.start_time = rospy.Time.now()
        self.total_length, self.segment_lengths = self.build_path_cache()

        rospy.on_shutdown(self.stop_robot)
        rospy.loginfo(
            "Varspeed follower ready, path length = %.2f m (v_nom=%.2f, v_max=%.2f)",
            self.total_length,
            self.cruise_speed,
            self.max_linear_speed,
        )

    def build_path_cache(self):
        segment_lengths = []
        total_length = 0.0
        for index in range(len(self.waypoints) - 1):
            x0, y0 = self.waypoints[index]
            x1, y1 = self.waypoints[index + 1]
            length = math.hypot(x1 - x0, y1 - y0)
            if length <= 1e-6:
                raise rospy.ROSInitException("存在长度为 0 的路径段")
            segment_lengths.append(length)
            total_length += length
        return total_length, segment_lengths

    def odom_callback(self, msg):
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion(
            [orientation.x, orientation.y, orientation.z, orientation.w]
        )
        self.current_pose = (position.x, position.y, yaw)

    def project_to_path(self, x, y):
        best_distance_sq = float("inf")
        best_s = 0.0
        traversed = 0.0

        for index, segment_length in enumerate(self.segment_lengths):
            x0, y0 = self.waypoints[index]
            x1, y1 = self.waypoints[index + 1]
            dx = x1 - x0
            dy = y1 - y0
            t = ((x - x0) * dx + (y - y0) * dy) / (segment_length * segment_length)
            t = clamp(t, 0.0, 1.0)

            proj_x = x0 + t * dx
            proj_y = y0 + t * dy
            dist_sq = (x - proj_x) * (x - proj_x) + (y - proj_y) * (y - proj_y)

            if dist_sq < best_distance_sq:
                best_distance_sq = dist_sq
                best_s = traversed + t * segment_length

            traversed += segment_length

        return best_s, math.sqrt(best_distance_sq)

    def point_at_s(self, s_value):
        if s_value <= 0.0:
            return self.waypoints[0]
        if s_value >= self.total_length:
            return self.waypoints[-1]

        traversed = 0.0
        for index, segment_length in enumerate(self.segment_lengths):
            next_traversed = traversed + segment_length
            if s_value <= next_traversed:
                ratio = (s_value - traversed) / segment_length
                x0, y0 = self.waypoints[index]
                x1, y1 = self.waypoints[index + 1]
                return (x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0))
            traversed = next_traversed

        return self.waypoints[-1]

    def distance_to_nearest_segment_transition(self, s_value):
        traversed = 0.0
        best = float("inf")
        for segment_length in self.segment_lengths[:-1]:
            traversed += segment_length
            best = min(best, abs(s_value - traversed))
        return best

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        progress_wave = math.sin(
            (2.0 * math.pi / max(self.speed_variation_period, 1e-3)) * progress_s
            + self.speed_variation_phase
        )
        time_wave = math.sin(
            (2.0 * math.pi / max(self.speed_variation_time_period, 1e-3)) * elapsed_time
        )
        pulse_sign = 1.0 if math.sin(
            (2.0 * math.pi / max(self.speed_variation_pulse_period, 1e-3)) * elapsed_time
        ) >= 0.0 else -1.0

        variation_scale = (
            1.0
            + self.speed_variation_amp_progress * progress_wave
            + self.speed_variation_amp_time * time_wave
            + self.speed_variation_amp_pulse * pulse_sign
        )
        variation_scale = clamp(variation_scale, self.speed_scale_min, self.speed_scale_max)

        transition_dist = self.distance_to_nearest_segment_transition(progress_s)
        if transition_dist < self.segment_transition_window:
            ratio = transition_dist / max(self.segment_transition_window, 1e-3)
            transition_scale = 1.0 - self.segment_transition_slowdown * (1.0 - ratio)
        else:
            transition_scale = 1.0

        end_scale = 1.0
        if remaining_distance < self.slowdown_distance:
            end_scale = max(0.18, remaining_distance / self.slowdown_distance)

        return clamp(variation_scale * transition_scale * end_scale, 0.18, self.speed_scale_max)

    def stop_robot(self):
        self.current_linear_cmd = 0.0
        self.cmd_pub.publish(Twist())

    def publish_command(self, linear_x, angular_z):
        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        self.cmd_pub.publish(cmd)

    def run(self):
        rate = rospy.Rate(self.control_rate)

        while not rospy.is_shutdown():
            if self.current_pose is None:
                rate.sleep()
                continue

            x, y, yaw = self.current_pose
            projected_s, cross_track_error = self.project_to_path(x, y)
            self.progress_s = max(self.progress_s, projected_s)

            target_s = min(self.total_length, self.progress_s + self.lookahead)
            target_x, target_y = self.point_at_s(target_s)

            remaining_distance = self.total_length - self.progress_s
            goal_x, goal_y = self.waypoints[-1]
            goal_distance = math.hypot(goal_x - x, goal_y - y)

            if remaining_distance <= self.goal_tolerance and goal_distance <= self.goal_tolerance:
                self.stop_robot()
                rospy.loginfo("Varspeed follower finished.")
                return

            dx = target_x - x
            dy = target_y - y
            local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
            local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
            lookahead_distance = max(math.hypot(local_x, local_y), 0.25)
            heading_error = math.atan2(local_y, max(local_x, 0.05))
            curvature = 2.0 * local_y / max(lookahead_distance * lookahead_distance, 0.20)

            elapsed = (rospy.Time.now() - self.start_time).to_sec()
            profile_scale = self.compute_speed_profile_scale(self.progress_s, elapsed, remaining_distance)
            profile_speed = self.cruise_speed * profile_scale

            if abs(heading_error) > self.rotate_in_place_angle:
                target_linear_x = 0.0
            else:
                heading_scale = max(0.25, 1.0 - abs(heading_error) / self.rotate_in_place_angle)
                curvature_scale = 1.0 / (1.0 + self.curvature_speed_gain * abs(curvature))
                cross_track_scale = 1.0 / (1.0 + self.cross_track_speed_gain * max(cross_track_error, 0.0))
                target_linear_x = profile_speed * heading_scale * curvature_scale * cross_track_scale
                if remaining_distance > self.goal_tolerance:
                    target_linear_x = max(self.min_linear_speed, target_linear_x)

            target_linear_x = clamp(target_linear_x, 0.0, self.max_linear_speed)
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

            angular_z = linear_x * curvature + self.heading_gain * heading_error
            angular_z = clamp(angular_z, -self.max_angular_speed, self.max_angular_speed)

            self.publish_command(linear_x, angular_z)
            rospy.loginfo_throttle(
                1.0,
                "progress=%.2f/%.2f m, cross_track=%.2f m, v_profile=%.2f, v_cmd=%.2f",
                self.progress_s,
                self.total_length,
                cross_track_error,
                profile_speed,
                linear_x,
            )
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed")
    follower = TunnelCenterlineFollowerVarSpeed()
    follower.run()
