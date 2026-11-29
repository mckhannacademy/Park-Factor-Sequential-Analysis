import numpy as np

from analysis_monitor_calibration import comparison_paths, matched_log_cutoffs


def test_matched_threshold_requires_strictly_exceeding_null_order_statistic():
    maxima = np.vstack([np.arange(39), 100 + np.arange(39)])
    limits = matched_log_cutoffs(maxima)
    np.testing.assert_array_equal(limits, np.nextafter([37., 137.], np.inf))
    np.testing.assert_array_equal((maxima >= limits[:, None]).sum(axis=1), [1, 1])


def test_season_end_scan_uses_the_same_statistic_only_at_season_ends():
    counts = np.array([5, 11, 10, 20, 11])
    means = np.array([8., 9., 9., 12., 11.])
    seasons = np.array([2025, 2025, 2026, 2026, 2026])
    paths, boundaries = comparison_paths(counts, means, seasons, .02, 2, 8)
    np.testing.assert_array_equal(paths[4][[1, 4]], paths[2][[1, 4]])
    assert np.isneginf(paths[4][[0, 2, 3]]).all()
    assert boundaries[4] == boundaries[2]
