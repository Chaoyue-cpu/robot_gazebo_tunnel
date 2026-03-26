#!/usr/bin/env python3

import math

import rospy

from follow_tunnel_centerline_varspeed import TunnelCenterlineFollowerVarSpeed, clamp


def triangle_wave(phase):
    phase = phase - math.floor(phase)
    return 1.0 - 4.0 * abs(phase - 0.5)


class TunnelCenterlineFollowerVarSpeedBurst(TunnelCenterlineFollowerVarSpeed):
    def __init__(self):
        super().__init__()
        self.burst_cycle_period = float(rospy.get_param("~burst_cycle_period", 11.5))
        self.burst_rise_ratio = float(rospy.get_param("~burst_rise_ratio", 0.22))
        self.burst_hold_ratio = float(rospy.get_param("~burst_hold_ratio", 0.30))
        self.burst_fall_ratio = float(rospy.get_param("~burst_fall_ratio", 0.28))
        self.burst_low_scale = float(rospy.get_param("~burst_low_scale", 0.58))
        self.burst_high_scale = float(rospy.get_param("~burst_high_scale", 1.34))
        self.straight_osc_amp = float(rospy.get_param("~straight_osc_amp", 0.14))
        self.straight_osc_period = float(rospy.get_param("~straight_osc_period", 5.8))
        self.progress_tri_amp = float(rospy.get_param("~progress_tri_amp", 0.12))
        self.progress_tri_period = float(rospy.get_param("~progress_tri_period", 34.0))

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        cycle_phase = (elapsed_time % max(self.burst_cycle_period, 1e-3)) / max(
            self.burst_cycle_period, 1e-3
        )
        rise_end = self.burst_rise_ratio
        hold_end = rise_end + self.burst_hold_ratio
        fall_end = hold_end + self.burst_fall_ratio

        if cycle_phase < rise_end:
            burst_gain = cycle_phase / max(rise_end, 1e-3)
        elif cycle_phase < hold_end:
            burst_gain = 1.0
        elif cycle_phase < fall_end:
            burst_gain = 1.0 - (cycle_phase - hold_end) / max(self.burst_fall_ratio, 1e-3)
        else:
            burst_gain = 0.0

        burst_scale = self.burst_low_scale + (self.burst_high_scale - self.burst_low_scale) * burst_gain
        straight_osc = self.straight_osc_amp * math.sin(
            (2.0 * math.pi / max(self.straight_osc_period, 1e-3)) * elapsed_time
        )
        progress_tri = self.progress_tri_amp * triangle_wave(progress_s / max(self.progress_tri_period, 1e-3))
        variation_scale = clamp(
            burst_scale + straight_osc + progress_tri, self.speed_scale_min, self.speed_scale_max
        )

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


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_burst")
    follower = TunnelCenterlineFollowerVarSpeedBurst()
    follower.run()
