#!/usr/bin/env python3

import math

import rospy

from follow_tunnel_centerline_varspeed import TunnelCenterlineFollowerVarSpeed, clamp


def smoothstep01(value):
    value = clamp(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def lerp(a_value, b_value, ratio):
    return a_value + (b_value - a_value) * ratio


class TunnelCenterlineFollowerVarSpeedFocusBurst(TunnelCenterlineFollowerVarSpeed):
    def __init__(self):
        super().__init__()
        self.focus_start_s = float(rospy.get_param("~focus_start_s", 34.0))
        self.focus_end_s = float(rospy.get_param("~focus_end_s", 98.0))
        self.focus_speed_high_1 = float(rospy.get_param("~focus_speed_high_1", 1.40))
        self.focus_speed_low = float(rospy.get_param("~focus_speed_low", 0.30))
        self.focus_speed_high_2 = float(rospy.get_param("~focus_speed_high_2", 1.50))
        self.outside_osc_amp = float(rospy.get_param("~outside_osc_amp", 0.08))
        self.outside_osc_period = float(rospy.get_param("~outside_osc_period", 7.0))
        self.outside_tri_amp = float(rospy.get_param("~outside_tri_amp", 0.05))
        self.outside_tri_period = float(rospy.get_param("~outside_tri_period", 30.0))

    def triangle_wave(self, phase):
        phase = phase - math.floor(phase)
        return 1.0 - 4.0 * abs(phase - 0.5)

    def compute_nominal_outside_speed(self, progress_s, elapsed_time):
        outside_scale = 1.0
        outside_scale += self.outside_osc_amp * math.sin(
            (2.0 * math.pi / max(self.outside_osc_period, 1e-3)) * elapsed_time
        )
        outside_scale += self.outside_tri_amp * self.triangle_wave(
            progress_s / max(self.outside_tri_period, 1e-3)
        )
        outside_scale = clamp(outside_scale, self.speed_scale_min, self.speed_scale_max)
        return self.cruise_speed * outside_scale

    def compute_focus_speed(self, progress_s, outside_speed):
        focus_length = max(self.focus_end_s - self.focus_start_s, 1e-3)
        focus_u = clamp((progress_s - self.focus_start_s) / focus_length, 0.0, 1.0)

        if focus_u < 0.25:
            ratio = smoothstep01(focus_u / 0.25)
            return lerp(outside_speed, self.focus_speed_high_1, ratio)
        if focus_u < 0.55:
            ratio = smoothstep01((focus_u - 0.25) / 0.30)
            return lerp(self.focus_speed_high_1, self.focus_speed_low, ratio)
        if focus_u < 0.82:
            ratio = smoothstep01((focus_u - 0.55) / 0.27)
            return lerp(self.focus_speed_low, self.focus_speed_high_2, ratio)

        ratio = smoothstep01((focus_u - 0.82) / 0.18)
        return lerp(self.focus_speed_high_2, outside_speed, ratio)

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        outside_speed = self.compute_nominal_outside_speed(progress_s, elapsed_time)
        target_speed = outside_speed

        if self.focus_start_s <= progress_s <= self.focus_end_s:
            target_speed = self.compute_focus_speed(progress_s, outside_speed)

        transition_dist = self.distance_to_nearest_segment_transition(progress_s)
        if transition_dist < self.segment_transition_window:
            ratio = transition_dist / max(self.segment_transition_window, 1e-3)
            transition_scale = 1.0 - self.segment_transition_slowdown * (1.0 - ratio)
        else:
            transition_scale = 1.0

        end_scale = 1.0
        if remaining_distance < self.slowdown_distance:
            end_scale = max(0.18, remaining_distance / self.slowdown_distance)

        target_speed *= transition_scale * end_scale
        target_speed = clamp(target_speed, self.min_linear_speed, self.max_linear_speed)
        return clamp(target_speed / max(self.cruise_speed, 1e-3), 0.18, self.speed_scale_max)


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_focusburst")
    follower = TunnelCenterlineFollowerVarSpeedFocusBurst()
    follower.run()
