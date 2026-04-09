#!/usr/bin/env python3

import math

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from tf import TransformBroadcaster
from tf.transformations import quaternion_from_euler


def clamp(value, low, high):
    return max(low, min(high, value))


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class SafeKinematicTunnelDriver:
    def __init__(self):
        default_waypoints = [
            [-10.0, 0.0],
            [14.0, 0.0],
            [14.25, 0.92],
            [14.71, 2.65],
            [15.17, 4.38],
            [15.70, 6.33],
            [16.23, 8.33],
            [16.76, 10.33],
            [17.28, 12.28],
            [17.81, 14.28],
            [18.27, 16.01],
            [18.658742812, 17.386664873],
            [60.0, 17.386664873],
            [92.0, 17.386664873],
            [123.0, 17.386664873],
            [175.158742812, 17.386664873],
        ]

        raw_waypoints = rospy.get_param("~waypoints", default_waypoints)
        if len(raw_waypoints) < 2:
            raise rospy.ROSInitException("~waypoints 至少需要两个点")

        self.waypoints = [(float(p[0]), float(p[1])) for p in raw_waypoints]
        self.model_name = rospy.get_param("~model_name", "scout")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_link")
        self.world_frame = rospy.get_param("~world_frame", "world")
        self.control_rate = float(rospy.get_param("~control_rate", 20.0))
        self.start_delay = float(rospy.get_param("~start_delay", 8.0))
        self.linear_speed = float(rospy.get_param("~linear_speed", 0.35))
        self.end_slowdown_distance = float(rospy.get_param("~end_slowdown_distance", 4.0))
        self.min_end_speed = float(rospy.get_param("~min_end_speed", 0.08))
        self.use_variable_speed_profile = bool(
            rospy.get_param("~use_variable_speed_profile", True)
        )
        self.speed_variation_amp_progress = float(
            rospy.get_param("~speed_variation_amp_progress", 0.26)
        )
        self.speed_variation_amp_time = float(rospy.get_param("~speed_variation_amp_time", 0.16))
        self.speed_variation_amp_pulse = float(rospy.get_param("~speed_variation_amp_pulse", 0.10))
        self.speed_variation_time_period = float(
            rospy.get_param("~speed_variation_time_period", 6.0)
        )
        self.speed_variation_pulse_period = float(
            rospy.get_param("~speed_variation_pulse_period", 3.4)
        )
        self.speed_progress_cycles = float(rospy.get_param("~speed_progress_cycles", 3.8))
        self.speed_scale_min = float(rospy.get_param("~speed_scale_min", 0.55))
        self.speed_scale_max = float(rospy.get_param("~speed_scale_max", 1.45))
        self.fixed_z = rospy.get_param("~fixed_z", None)

        self.cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        self.odom_pub = rospy.Publisher(self.odom_topic, Odometry, queue_size=1)
        self.tf_broadcaster = TransformBroadcaster()

        rospy.wait_for_service("/gazebo/set_model_state")
        rospy.wait_for_service("/gazebo/get_model_state")
        self.set_model_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.get_model_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)

        self.total_length, self.segment_lengths = self.build_path_cache()
        self.start_time = rospy.get_time()
        self.reference_z = None
        self.last_pose = None
        self.last_stamp = None
        self.travel_s = 0.0
        self.last_control_time = None

        rospy.on_shutdown(self.stop_motion)
        rospy.loginfo(
            "Safe kinematic tunnel driver ready, path length = %.2f m, v_nom = %.2f m/s, varspeed=%s",
            self.total_length,
            self.linear_speed,
            self.use_variable_speed_profile,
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

    def lookup_reference_z(self):
        if self.fixed_z is not None:
            return float(self.fixed_z)
        if self.reference_z is not None:
            return self.reference_z
        response = self.get_model_state(self.model_name, "")
        if not response.success:
            raise rospy.ROSException(f"获取模型位姿失败: {response.status_message}")
        self.reference_z = response.pose.position.z
        return self.reference_z

    def pose_at_s(self, s_value):
        if s_value <= 0.0:
            x0, y0 = self.waypoints[0]
            x1, y1 = self.waypoints[1]
            return x0, y0, math.atan2(y1 - y0, x1 - x0)
        if s_value >= self.total_length:
            x0, y0 = self.waypoints[-2]
            x1, y1 = self.waypoints[-1]
            return x1, y1, math.atan2(y1 - y0, x1 - x0)

        traversed = 0.0
        for index, segment_length in enumerate(self.segment_lengths):
            next_traversed = traversed + segment_length
            if s_value <= next_traversed:
                ratio = (s_value - traversed) / segment_length
                x0, y0 = self.waypoints[index]
                x1, y1 = self.waypoints[index + 1]
                x = x0 + ratio * (x1 - x0)
                y = y0 + ratio * (y1 - y0)
                yaw = math.atan2(y1 - y0, x1 - x0)
                return x, y, yaw
            traversed = next_traversed

        x0, y0 = self.waypoints[-2]
        x1, y1 = self.waypoints[-1]
        return x1, y1, math.atan2(y1 - y0, x1 - x0)

    def speed_scale(self, traveled_s, elapsed_motion):
        if not self.use_variable_speed_profile:
            return 1.0
        progress_ratio = clamp(traveled_s / max(self.total_length, 1e-3), 0.0, 1.0)
        progress_wave = math.sin(2.0 * math.pi * self.speed_progress_cycles * progress_ratio + 0.41)
        time_wave = math.sin(
            (2.0 * math.pi / max(self.speed_variation_time_period, 1e-3)) * elapsed_motion
        )
        pulse_sign = 1.0 if math.sin(
            (2.0 * math.pi / max(self.speed_variation_pulse_period, 1e-3)) * elapsed_motion
        ) >= 0.0 else -1.0
        scale = (
            1.0
            + self.speed_variation_amp_progress * progress_wave
            + self.speed_variation_amp_time * time_wave
            + self.speed_variation_amp_pulse * pulse_sign
        )
        return clamp(scale, self.speed_scale_min, self.speed_scale_max)

    def commanded_speed(self, traveled_s, elapsed_motion):
        scale = self.speed_scale(traveled_s, elapsed_motion)
        base_speed = self.linear_speed * scale
        max_speed = self.linear_speed * self.speed_scale_max
        speed = clamp(base_speed, self.min_end_speed, max_speed)
        remaining = max(self.total_length - traveled_s, 0.0)
        if remaining < self.end_slowdown_distance:
            ratio = remaining / max(self.end_slowdown_distance, 1e-6)
            speed = min(speed, max(self.min_end_speed, speed * ratio))
        return speed

    def publish_state(self, stamp, x, y, z, yaw, linear_x, angular_z):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw)
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = z
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = linear_x
        odom.twist.twist.angular.z = angular_z
        self.odom_pub.publish(odom)
        self.tf_broadcaster.sendTransform(
            (x, y, z),
            (qx, qy, qz, qw),
            stamp,
            self.base_frame,
            self.odom_frame,
        )

        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        self.cmd_pub.publish(cmd)

    def set_pose(self, x, y, z, yaw):
        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw)
        state = ModelState()
        state.model_name = self.model_name
        state.reference_frame = self.world_frame
        state.pose.position.x = x
        state.pose.position.y = y
        state.pose.position.z = z
        state.pose.orientation.x = qx
        state.pose.orientation.y = qy
        state.pose.orientation.z = qz
        state.pose.orientation.w = qw
        self.set_model_state(state)

    def stop_motion(self):
        self.cmd_pub.publish(Twist())

    def run(self):
        rate = rospy.Rate(self.control_rate)
        path_start_x, path_start_y, path_start_yaw = self.pose_at_s(0.0)
        z_ref = self.lookup_reference_z()

        while not rospy.is_shutdown():
            now = rospy.Time.now()
            elapsed = rospy.get_time() - self.start_time

            if elapsed < self.start_delay:
                self.set_pose(path_start_x, path_start_y, z_ref, path_start_yaw)
                self.publish_state(now, path_start_x, path_start_y, z_ref, path_start_yaw, 0.0, 0.0)
                self.last_control_time = now
                rospy.loginfo_throttle(
                    1.0,
                    "Safe kinematic driver waiting %.1f/%.1f s before motion",
                    elapsed,
                    self.start_delay,
                )
                rate.sleep()
                continue

            if self.last_control_time is None:
                self.last_control_time = now
            dt = max((now - self.last_control_time).to_sec(), 1e-4)
            self.last_control_time = now

            elapsed_motion = elapsed - self.start_delay
            linear_x = self.commanded_speed(self.travel_s, elapsed_motion)
            self.travel_s = min(self.total_length, self.travel_s + linear_x * dt)
            target_x, target_y, target_yaw = self.pose_at_s(self.travel_s)

            angular_z = 0.0
            if self.last_pose is not None and self.last_stamp is not None:
                dt = max((now - self.last_stamp).to_sec(), 1e-6)
                prev_yaw = self.last_pose[2]
                angular_z = normalize_angle(target_yaw - prev_yaw) / dt

            self.set_pose(target_x, target_y, z_ref, target_yaw)
            self.publish_state(now, target_x, target_y, z_ref, target_yaw, linear_x, angular_z)

            self.last_pose = (target_x, target_y, target_yaw)
            self.last_stamp = now

            rospy.loginfo_throttle(
                1.0,
                "progress=%.2f/%.2f m, pose=(%.2f, %.2f), v=%.2f, w=%.2f",
                self.travel_s,
                self.total_length,
                target_x,
                target_y,
                linear_x,
                angular_z,
            )

            if self.travel_s >= self.total_length:
                self.stop_motion()
                rospy.loginfo("Safe kinematic tunnel driver finished.")
                return

            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("drive_tunnel_safe_kinematic")
    SafeKinematicTunnelDriver().run()
