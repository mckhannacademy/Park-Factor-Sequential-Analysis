import numpy as np
import pandas as pd

from analysis_chronological_replay import monitor_paths, prior_league_adjustment
from analysis_park_case_studies import rate_contrasts
from analysis_stadium_changes import detector_paths


def test_prior_adjustment_uses_only_earlier_finals_at_other_venues():
    games = pd.DataFrame({
        "venue_id": [1, 2, 2, 2, 1],
        "opener": pd.to_datetime(["2025-04-01", "2025-04-01", "2025-04-02", "2025-04-02", "2025-04-02"]),
        "date": pd.to_datetime(["2025-04-01", "2025-04-01", "2025-04-02", "2025-04-05", "2025-04-03"]),
        "usual_venue": [True, True, True, True, True],
        "observed": [1000, 20, 1000, 1000, 900],
        "frozen": [10., 10., 10., 10., 10.],
        "historical_count_per_game": 10.,
    })
    multipliers, latest, used = prior_league_adjustment(games, "observed")
    np.testing.assert_allclose(multipliers[[0, 1, 4]], [1., 1., 220 / 210])
    assert used[4] == 1
    assert latest[4] == np.datetime64("2025-04-01")


def test_season_restart_uses_only_its_own_season_and_final_only_waits():
    counts = np.array([4, 7, 15, 11])
    means = np.array([10., 12., 9., 10.])
    seasons = np.array([2025, 2025, 2026, 2026])
    (pooled, restart, series, final), boundaries = monitor_paths(counts, means, seasons, .02, 2, 8)
    early_series, early_pooled = detector_paths(counts[:2], means[:2], .02)
    _, late_pooled = detector_paths(counts[2:], means[2:], .02)
    np.testing.assert_array_equal(pooled[:2], early_pooled)
    np.testing.assert_array_equal(series[:2], early_series)
    np.testing.assert_array_equal(restart, np.r_[early_pooled, late_pooled])
    assert np.isneginf(final[:-1]).all()
    assert final[-1] == series[-1]
    assert boundaries == (40., 80., 320., 320.)


def test_home_road_contrast_accounts_for_a_parallel_rate_change():
    series = pd.DataFrame({
        "period": ["pre", "post", "pre", "post"],
        "location": ["home", "home", "road", "road"],
        "count": [10, 20, 25, 50],
        "exposure": [20, 20, 40, 40],
    })
    result = rate_contrasts(series, 1, 8, np.random.default_rng(2))
    assert result["home_relative_to_road_rate_ratio"] == result["bootstrap_low"] == result["bootstrap_high"] == 1.
