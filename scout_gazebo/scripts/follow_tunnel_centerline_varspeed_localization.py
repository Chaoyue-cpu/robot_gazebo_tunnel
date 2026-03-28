#!/usr/bin/env python3

import math

import rospy

from follow_tunnel_centerline_varspeed import TunnelCenterlineFollowerVarSpeed, clamp


class TunnelCenterlineFollowerVarSpeedLocalization(TunnelCenterlineFollowerVarSpeed):
    def __init__(self):
        super().__init__()
        self.variable_speed_segments = set(
            int(idx) for idx in rospy.get_param("~variable_speed_segments", [2])
        )
        self.segment_base_speed_scales = [
            float(value)
            for value in rospy.get_param("~segment_base_speed_scales", [0.90, 0.72, 1.00])
        ]
        if not self.segment_base_speed_scales:
            self.segment_base_speed_scales = [1.0]
        rospy.loginfo(
            "Localization varspeed follower ready, variable_speed_segments=%s, base_scales=%s",
            sorted(self.variable_speed_segments),
            self.segment_base_speed_scales,
        )

    def segment_index_at_s(self, s_value):
        traversed = 0.0
        for index, segment_length in enumerate(self.segment_lengths):
            if s_value <= traversed + segment_length:
                return index
            traversed += segment_length
        return len(self.segment_lengths) - 1

    def transition_and_end_scale(self, progress_s, remaining_distance):
        transition_dist = self.distance_to_nearest_segment_transition(progress_s)
        if transition_dist < self.segment_transition_window:
            ratio = transition_dist / max(self.segment_transition_window, 1e-3)
            transition_scale = 1.0 - self.segment_transition_slowdown * (1.0 - ratio)
        else:
            transition_scale = 1.0

        end_scale = 1.0
        if remaining_distance < self.slowdown_distance:
            end_scale = max(0.18, remaining_distance / self.slowdown_distance)

        return transition_scale * end_scale

    def base_scale_for_segment(self, segment_index):
        if segment_index < len(self.segment_base_speed_scales):
            return self.segment_base_speed_scales[segment_index]
        return self.segment_base_speed_scales[-1]

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        segment_index = self.segment_index_at_s(progress_s)
        base_scale = self.base_scale_for_segment(segment_index)

        if segment_index in self.variable_speed_segments:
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
        else:
            variation_scale = 1.0

        return clamp(
            base_scale * variation_scale * self.transition_and_end_scale(progress_s, remaining_distance),
            0.18,
            self.speed_scale_max,
        )


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_localization")
    follower = TunnelCenterlineFollowerVarSpeedLocalization()
    follower.run()
