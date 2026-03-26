#!/usr/bin/env python3

import math

import rospy

from follow_tunnel_centerline_varspeed import TunnelCenterlineFollowerVarSpeed, clamp


class TunnelCenterlineFollowerVarSpeedWave(TunnelCenterlineFollowerVarSpeed):
    def __init__(self):
        super().__init__()
        self.wave_progress_period = float(rospy.get_param("~wave_progress_period", 30.0))
        self.wave_time_period = float(rospy.get_param("~wave_time_period", 8.0))
        self.wave_mix_time_period = float(rospy.get_param("~wave_mix_time_period", 4.2))
        self.wave_mix_progress_period = float(rospy.get_param("~wave_mix_progress_period", 42.0))
        self.wave_amp_progress = float(rospy.get_param("~wave_amp_progress", 0.26))
        self.wave_amp_time = float(rospy.get_param("~wave_amp_time", 0.20))
        self.wave_amp_mix = float(rospy.get_param("~wave_amp_mix", 0.14))
        self.wave_phase = float(rospy.get_param("~wave_phase", 0.45))

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        progress_wave = math.sin(
            (2.0 * math.pi / max(self.wave_progress_period, 1e-3)) * progress_s + self.wave_phase
        )
        time_wave = math.sin((2.0 * math.pi / max(self.wave_time_period, 1e-3)) * elapsed_time)
        mix_wave = math.sin(
            (2.0 * math.pi / max(self.wave_mix_time_period, 1e-3)) * elapsed_time
            + (2.0 * math.pi / max(self.wave_mix_progress_period, 1e-3)) * progress_s
        )

        variation_scale = (
            1.0
            + self.wave_amp_progress * progress_wave
            + self.wave_amp_time * time_wave
            + self.wave_amp_mix * mix_wave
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


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_wave")
    follower = TunnelCenterlineFollowerVarSpeedWave()
    follower.run()
