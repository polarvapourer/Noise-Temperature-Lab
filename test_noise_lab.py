# @Author: Ibrahim Bashir
# @Date: 18 December 2026
# @Version: 1.0.0

import numpy as np

from noise_lab import SCORES, best_temperature, gumbel_shares, run_experiment, softmax


def test_softmax_sums_to_one():
    assert abs(softmax(SCORES, 0.7).sum() - 1.0) < 1e-9


def test_best_temperature_recovers_known_value():
    t, gap = best_temperature(softmax(SCORES, 1.3), SCORES)
    assert abs(t - 1.3) < 0.02 and gap < 0.001


def test_gumbel_control_matches_its_scale():
    shares = gumbel_shares(SCORES, 1.0, 100000, np.random.default_rng(1))
    t, gap = best_temperature(shares, SCORES)
    assert abs(t - 1.0) < 0.1 and gap < 0.02


def test_more_gaussian_noise_means_higher_temperature():
    rows = run_experiment([0.25, 1.0, 2.0], copies=20000)
    temps = [r["gauss_t"] for r in rows]
    assert temps == sorted(temps)
