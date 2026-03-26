#!/usr/bin/env python3

import bisect
import math
import random

import rospy

from follow_tunnel_centerline_varspeed import TunnelCenterlineFollowerVarSpeed, clamp


class TunnelCenterlineFollowerVarSpeedRandom(TunnelCenterlineFollowerVarSpeed):
    def __init__(self):
        super().__init__()

        self.random_seed = int(rospy.get_param("~random_seed", 7))
        self.anchor_spacing_min = float(rospy.get_param("~anchor_spacing_min", 5.0))
        self.anchor_spacing_max = float(rospy.get_param("~anchor_spacing_max", 14.0))
        self.long_segment_threshold = float(rospy.get_param("~long_segment_threshold", 24.0))

        self.straight_scale_min = float(rospy.get_param("~straight_scale_min", 0.38))
        self.straight_scale_max = float(rospy.get_param("~straight_scale_max", 1.72))
        self.transition_scale_min = float(rospy.get_param("~transition_scale_min", 0.42))
        self.transition_scale_max = float(rospy.get_param("~transition_scale_max", 0.95))

        self.time_wave_period = float(rospy.get_param("~time_wave_period", 6.0))
        self.time_wave_amp = float(rospy.get_param("~time_wave_amp", 0.08))
        self.time_pulse_period = float(rospy.get_param("~time_pulse_period", 3.1))
        self.time_pulse_amp = float(rospy.get_param("~time_pulse_amp", 0.10))

        self.speed_scale_min = float(rospy.get_param("~speed_scale_min", 0.34))
        self.speed_scale_max = float(rospy.get_param("~speed_scale_max", 1.78))

        self.anchor_progresses, self.anchor_scales = self.build_random_profile()
        rospy.loginfo(
            "Random varspeed follower ready, anchors=%d, seed=%d",
            len(self.anchor_progresses),
            self.random_seed,
        )

    def is_long_straight_segment(self, segment_index):
        return self.segment_lengths[segment_index] >= self.long_segment_threshold

    def sample_scale_for_segment(self, rng, segment_index):
        if self.is_long_straight_segment(segment_index):
            return rng.uniform(self.straight_scale_min, self.straight_scale_max)
        return rng.uniform(self.transition_scale_min, self.transition_scale_max)

    def build_random_profile(self):
        rng = random.Random(self.random_seed)
        progresses = [0.0]
        scales = [self.sample_scale_for_segment(rng, 0)]

        traversed = 0.0
        for segment_index, segment_length in enumerate(self.segment_lengths):
            local_progress = 0.0
            while True:
                step = rng.uniform(self.anchor_spacing_min, self.anchor_spacing_max)
                next_progress = local_progress + step
                if next_progress >= segment_length:
                    break
                progresses.append(traversed + next_progress)
                scales.append(self.sample_scale_for_segment(rng, segment_index))
                local_progress = next_progress

            traversed += segment_length
            if traversed < self.total_length - 1e-6:
                progresses.append(traversed)
                next_segment = min(segment_index + 1, len(self.segment_lengths) - 1)
                scales.append(self.sample_scale_for_segment(rng, next_segment))

        if progresses[-1] < self.total_length:
            progresses.append(self.total_length)
            scales.append(self.sample_scale_for_segment(rng, len(self.segment_lengths) - 1))

        return progresses, scales

    def anchor_scale_at(self, progress_s):
        if progress_s <= self.anchor_progresses[0]:
            return self.anchor_scales[0]
        if progress_s >= self.anchor_progresses[-1]:
            return self.anchor_scales[-1]

        idx = bisect.bisect_right(self.anchor_progresses, progress_s)
        left_idx = max(0, idx - 1)
        right_idx = min(len(self.anchor_progresses) - 1, idx)

        left_s = self.anchor_progresses[left_idx]
        right_s = self.anchor_progresses[right_idx]
        left_scale = self.anchor_scales[left_idx]
        right_scale = self.anchor_scales[right_idx]

        if right_s <= left_s + 1e-6:
            return left_scale

        ratio = (progress_s - left_s) / (right_s - left_s)
        return left_scale + ratio * (right_scale - left_scale)

    def compute_speed_profile_scale(self, progress_s, elapsed_time, remaining_distance):
        anchor_scale = self.anchor_scale_at(progress_s)

        time_wave = math.sin((2.0 * math.pi / max(self.time_wave_period, 1e-3)) * elapsed_time)
        pulse_wave = math.sin((2.0 * math.pi / max(self.time_pulse_period, 1e-3)) * elapsed_time)
        pulse_sign = 1.0 if pulse_wave >= 0.0 else -1.0
        time_scale = 1.0 + self.time_wave_amp * time_wave + self.time_pulse_amp * pulse_sign

        transition_dist = self.distance_to_nearest_segment_transition(progress_s)
        if transition_dist < self.segment_transition_window:
            ratio = transition_dist / max(self.segment_transition_window, 1e-3)
            transition_scale = 1.0 - self.segment_transition_slowdown * (1.0 - ratio)
        else:
            transition_scale = 1.0

        end_scale = 1.0
        if remaining_distance < self.slowdown_distance:
            end_scale = max(0.18, remaining_distance / self.slowdown_distance)

        return clamp(
            anchor_scale * time_scale * transition_scale * end_scale,
            self.speed_scale_min,
            self.speed_scale_max,
        )


if __name__ == "__main__":
    rospy.init_node("follow_tunnel_centerline_varspeed_random")
    follower = TunnelCenterlineFollowerVarSpeedRandom()
    follower.run()
