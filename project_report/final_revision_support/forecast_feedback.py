"""Separate forecast feedback from errors relative to the generating mean."""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis_chronological_replay import load_games
from analysis_monitor_calibration import load_replay
from analysis_stadium_changes import detector_paths
from project_report.final_revision_support.forecast_tolerance import OUT, paired_change, probability
from project_report.simulate_statistical_checks import replay_windows
from simulation_adjusted_parks import gamma_multiplier


SEED = 2026120604
TRIALS = 5_000
BATCH = 250
DELTAS = np.array([0., .05])
DESIGNS = (("fixed_truth", "fixed_forecast"), ("fixed_truth", "rolling_forecast"),
           ("predictable_rolling_truth", "rolling_forecast"))


def feedback_counts(series, forecasts, game_series, windows, anchor, denominator, shocks, rng):
    """Sample at each opener, revealing a simulated game only after its listed final date."""
    earlier_indices = windows.indices
    offsets = windows.indptr
    dates = series.opener.to_numpy()
    assert (dates[game_series[earlier_indices]] < np.repeat(dates, np.diff(offsets))).all()
    games = np.empty((len(forecasts), shocks.shape[0]), dtype=np.int64)
    multiplier = np.empty_like(shocks)
    # replay_windows sorts game rows by the series index, so indices are contiguous.
    game_ends = np.r_[np.flatnonzero(np.diff(game_series)) + 1, len(forecasts)]
    game_starts = np.r_[0, game_ends[:-1]]
    for i in np.argsort(dates, kind="stable"):
        previous = games[earlier_indices[offsets[i]:offsets[i+1]]].sum(axis=0)
        multiplier[:, i] = (anchor+previous)/denominator[i]
        group = slice(game_starts[i], game_ends[i])
        games[group] = rng.poisson(forecasts[group, None]*multiplier[:, i]*shocks[:, i])
    return games.T, multiplier


def simulate_feedback():
    _, streams, dispersions, size, horizon = load_replay(Path("output_chronological_park_replay"))
    sides, _ = load_games(Path("data_2021_present/open_air_games.csv"), Path(".venv/statcast_cache"))
    extrema = np.full((len(DESIGNS), len(DELTAS), TRIALS), -np.inf)
    max_predictable_forecast_error = np.zeros(TRIALS)
    outside_counts = np.zeros(len(DELTAS), dtype=np.int64)
    monitored_cells = 0
    children = iter(np.random.SeedSequence(SEED).spawn(6))
    for metric, phi in dispersions.items():
        series, forecasts, game_series, starts, baseline, windows, anchor, denominator = replay_windows(sides, streams, metric)
        shocks_rng, fixed_rng, adaptive_rng = [np.random.default_rng(child) for child in (next(children), next(children), next(children))]
        parks = list(series.groupby("home_team").indices.values())
        for start in range(0, TRIALS, BATCH):
            end = min(TRIALS, start+BATCH)
            shocks = gamma_multiplier(shocks_rng, phi, (end-start, len(series)))
            fixed_games = fixed_rng.poisson(forecasts*shocks[:, game_series])
            fixed_counts = np.add.reduceat(fixed_games, starts, axis=1)
            rolling_ratios = (anchor+(windows @ fixed_games.T).T)/denominator
            errors = np.abs(1/rolling_ratios-1)
            np.maximum(max_predictable_forecast_error[start:end], errors.max(axis=1),
                       out=max_predictable_forecast_error[start:end])
            for i, delta in enumerate(DELTAS):
                outside_counts[i] += np.count_nonzero(errors > delta+1e-12)
            monitored_cells += errors.size
            rolling_games, positive_ratios = feedback_counts(series, forecasts, game_series, windows, anchor,
                                                              denominator, shocks, adaptive_rng)
            dynamic_counts = np.add.reduceat(rolling_games, starts, axis=1)
            datasets = [(fixed_counts, np.broadcast_to(baseline, fixed_counts.shape)),
                        (fixed_counts, rolling_ratios*baseline), (dynamic_counts, positive_ratios*baseline)]
            for kind, (y, mu) in enumerate(datasets):
                for indices in parks:
                    for i, delta in enumerate(DELTAS):
                        path = detector_paths(y[:, indices], mu[:, indices], phi, forecast_tolerance=delta)[0]
                        out = extrema[kind, i, start:end]
                        np.maximum(out, path.max(axis=1), out=out)
        print(f"Feedback: {metric} complete", flush=True)
    return extrema, max_predictable_forecast_error, outside_counts/monitored_cells, size*horizon/.05


def summarize_feedback(result):
    extrema, max_predictable_forecast_error, fraction_outside, analytic = result
    calibrated = (pd.read_csv(OUT / "forecast_tolerance_calibration.csv")
                  .drop_duplicates("delta").set_index("delta").reindex(DELTAS).alarm_threshold.to_numpy())
    policies = {"analytic": np.repeat(analytic, len(DELTAS)), "calibrated": calibrated}
    rows = []
    for policy, cutoffs in policies.items():
        events = extrema >= np.log(cutoffs)[None, :, None]
        for kind, (truth, forecast) in enumerate(DESIGNS):
            for i, delta in enumerate(DELTAS):
                mismatch = kind == 1
                fields = {"truth": truth, "forecast": forecast, "delta": delta, "policy": policy,
                          "alarm_threshold": cutoffs[i],
                          "formal_null": "can_leave_band" if mismatch else "inside",
                          "fraction_series_means_outside_band": fraction_outside[i] if mismatch else 0.,
                          "fraction_families_ever_outside_band":
                              (max_predictable_forecast_error > delta+1e-12).mean() if mismatch else 0.}
                paired = paired_change(events[kind, i], events[0, i]) if mismatch else {}
                if paired:
                    paired["paired_difference_vs_fixed_forecast"] = paired.pop("difference_vs_delta_0")
                rows.append(fields | probability(events[kind, i]) | paired)
    pd.DataFrame(rows).to_csv(OUT / "forecast_feedback.csv", index=False)


if __name__ == "__main__":
    summarize_feedback(simulate_feedback())
