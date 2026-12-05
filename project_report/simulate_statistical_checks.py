"""Reproduce the added diagnostics from the repository's saved data and caches.

Run from the repository root:
    .venv/Scripts/python.exe -m project_report.simulate_statistical_checks
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from analysis_chronological_replay import ANCHOR_GAMES, WINDOW_DAYS, forecast_year, load_games
from analysis_monitor_calibration import comparison_paths, load_replay, log_crossings
from analysis_stadium_changes import detector_paths
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


REPLAY = Path("output_chronological_park_replay")
CALIBRATION = Path("output_monitor_calibration")
REPORT = Path("project_report")
REPLICATES = 5_000
SEED = 20261202
BATCH_SIZE = 200
KEYS = ["season", "series_id", "home_team", "venue_id"]


def replay_windows(sides, streams, metric):
    """Create the exact opener-date windows on the replay's game records."""
    series = pd.concat([block for (_, outcome), block in streams.items() if outcome == metric])
    series = series.reset_index(drop=True)
    series["series_index"] = np.arange(len(series))
    games = pd.concat([forecast_year(sides, metric, season, 2024) for season in (2025, 2026)])
    games = games.loc[games["included"]].merge(series[KEYS + ["series_index"]], on=KEYS)
    games = games.sort_values("series_index").reset_index(drop=True)

    forecasts = games["frozen"].to_numpy()
    game_series = games["series_index"].to_numpy()
    start = np.flatnonzero(np.r_[True, np.diff(game_series) != 0])
    np.testing.assert_array_equal(game_series[start], series["series_index"])
    series_means = np.add.reduceat(forecasts, start)
    np.testing.assert_allclose(series_means, series["frozen"], atol=1e-9)
    # Check every included adjustment game can be recovered from the replay family.
    eligible = games["usual_venue"].to_numpy()
    game_dates = games["date"].to_numpy()
    game_seasons = games["season"].to_numpy()
    game_venues = games["venue_id"].to_numpy()
    rows = []
    for item in series.itertuples(index=False):
        opener = item.opener.to_datetime64()
        rows.append(np.flatnonzero(eligible & (game_seasons == item.season)
                                   & (game_venues != item.venue_id)
                                   & (game_dates >= opener - np.timedelta64(WINDOW_DAYS, "D"))
                                   & (game_dates < opener)))
    offsets = np.r_[0, np.cumsum([len(row) for row in rows])]
    windows = csr_matrix((np.ones(offsets[-1]), np.concatenate(rows), offsets),
                         shape=(len(series), len(games)))
    anchor = ANCHOR_GAMES * games["historical_count_per_game"].iloc[0]
    denominator = anchor + windows @ forecasts
    np.testing.assert_allclose(np.diff(offsets), series["prior_league_games"])
    reconstructed = series_means * (anchor + windows @ games["observed"]) / denominator
    np.testing.assert_allclose(reconstructed, series["prior_league"], atol=1e-9)
    return series, forecasts, game_series, start, series_means, windows, anchor, denominator


def rolling_experiment(sides, streams, dispersions, cutoffs, rng):
    """Measure crossings at unchanged parks while propagating simulated scores."""
    calibration = [
        replay_windows(sides, streams, "runs"),
        replay_windows(sides, streams, "home_runs"),
    ]
    limits = np.log(cutoffs.loc["series_restart", ["report", "matched_simulated_size"]].to_numpy())
    results = {}
    for scenario in ("all_unchanged", "kauffman_runs_shift"):
        events = np.zeros((REPLICATES, 2, len(limits)), dtype=bool)
        for metric, inputs in zip(("runs", "home_runs"), calibration, strict=True):
            series, game_means, game_series, start, baseline, windows, anchor, denominator = inputs
            indices_by_park = series.groupby("home_team").indices
            dispersion = dispersions[metric]
            affected = scenario == "kauffman_runs_shift" and metric == "runs"
            true_game_means = game_means.copy()
            if affected:
                royals = indices_by_park["KCR"]
                true_game_means[np.isin(game_series, royals[12:])] *= 1.30
                indices_by_park = {park: indices for park, indices in indices_by_park.items()
                                   if park != "KCR"}

            for offset in range(0, REPLICATES, BATCH_SIZE):
                size = min(BATCH_SIZE, REPLICATES - offset)
                shocks = gamma_multiplier(rng, dispersion, (size, len(series)))
                game_counts = rng.poisson(true_game_means * shocks[:, game_series])
                counts = np.add.reduceat(game_counts, start, axis=1)
                rolling = baseline * (anchor + (windows @ game_counts.T).T) / denominator
                for indices in indices_by_park.values():
                    for kind, means in enumerate((baseline[indices], rolling[:, indices])):
                        statistic, _ = detector_paths(counts[:, indices], means, dispersion)
                        events[offset:offset + size, kind] |= statistic.max(axis=1)[:, None] >= limits

        results[scenario] = {}
        for kind, name in enumerate(("fixed_baseline", "rolling_forecast")):
            results[scenario][name] = {
                cutoff: [float(value) for value in summarize_binary(events[:, kind, column])]
                for column, cutoff in enumerate(("analytic", "original_simulated"))
            }
    return results


def power_experiment(streams, dispersions, family_size, horizon, cutoffs, rng):
    """Count detections by deadline across all paths, retaining non-detections."""
    methods = ("pooled_start", "season_restart", "series_restart", "final_only", "season_end_scan")
    limits = np.log(cutoffs.loc[list(methods), "matched_simulated_size"].to_numpy())
    information = (
        ("persistent_runs", "KCR", "runs", 12, None, 1.20),
        ("temporary_home_runs", "BAL", "home_runs", 0, 26, 1.30),
    )
    results = {}
    for scenario, team, metric, start, end, ratio in information:
        series = streams[team, metric]
        baseline = series["prior_league"].to_numpy()
        true_means = baseline.copy()
        if end is not None:
            assert series["season"].eq(2025).sum() == end
        true_means[start:end] *= ratio
        shocks = gamma_multiplier(rng, dispersions[metric], (REPLICATES, len(series)))
        counts = rng.poisson(true_means * shocks)
        paths, _ = comparison_paths(counts, baseline, series["season"].to_numpy(),
                                    dispersions[metric], family_size, horizon)
        results[scenario] = {}
        for name, path, limit in zip(methods, paths, limits, strict=True):
            stops = log_crossings(path, limit)
            detections = stops[(stops >= start) & (stops < len(series))] - start + 1
            by_deadline = np.bincount(detections, minlength=len(series) - start + 1).cumsum()
            results[scenario][name] = (by_deadline / REPLICATES).tolist()
    return results


def camden_forecast_sensitivity(streams, dispersions, cutoffs):
    series = streams["BAL", "home_runs"]
    cutoff = cutoffs.loc["series_restart", "report"]
    results = {}
    for multiplier in (1.0, 1.01):
        statistic, _ = detector_paths(
            series["observed"], multiplier * series["prior_league"], dispersions["home_runs"]
        )
        relative = np.exp(statistic - np.log(cutoff))
        results[str(multiplier)] = {
            "peak_over_cutoff": float(relative.max()),
            "crossing_dates": series.loc[relative >= 1, "series_complete"].dt.strftime("%Y-%m-%d").tolist(),
        }
    return results


def draw_detection_curves(results):
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 8, "axes.titlesize": 8.6,
        "pdf.fonttype": 42,
    })
    styles = {
        "pooled_start": ("Pooled start", "#345b9b", "--"),
        "season_restart": ("Season restart", "#4e4e4e", ":"),
        "series_restart": ("Every-series restart", "#a44232", "-"),
        "season_end_scan": ("Both season ends", "#326c53", "-."),
        "final_only": ("End of 2026 only", "#794989", (0, (5, 2))),
    }
    figure, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
    figure.subplots_adjust(left=.13, right=.985, top=.87, bottom=.40, wspace=.22)
    titles = ("Persistent shift at Kauffman", "Temporary shift at Camden")
    for ax, methods, title in zip(axes, results.values(), titles, strict=True):
        for name, (label, color, linestyle) in styles.items():
            probabilities = np.asarray(methods[name]) * 100
            ax.step(np.arange(len(probabilities)), probabilities, where="post",
                    lw=1.4, label=label, color=color, linestyle=linestyle)
        ax.set_title(title)
        ax.set_ylim(-1, 76)
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Detected by deadline (%)")
    axes[1].axvline(26.5, color="#777777", lw=.75, alpha=.65)
    axes[1].text(27.9, 66, "2026 begins", fontsize=7, color="#555555")
    figure.supxlabel("Series since onset (including the onset series)", y=.215, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.1,
                  handlelength=2.5, columnspacing=1.1)
    figure.savefig(REPORT / "review_detection_deadlines.pdf", metadata={"CreationDate": None})


def main():
    sides, _ = load_games(Path("data_2021_present/open_air_games.csv"), Path(".venv/statcast_cache"))
    _, streams, dispersions, family_size, horizon = load_replay(REPLAY)
    cutoffs = pd.read_csv(CALIBRATION / "cutoffs.csv", index_col="method")
    rolling_seed, power_seed = np.random.SeedSequence(SEED).spawn(2)
    rolling = rolling_experiment(sides, streams, dispersions, cutoffs, np.random.default_rng(rolling_seed))
    power = power_experiment(streams, dispersions, family_size, horizon, cutoffs, np.random.default_rng(power_seed))
    results = {
        "replicates": REPLICATES,
        "seed": SEED,
        "camden_forecast_sensitivity": camden_forecast_sensitivity(streams, dispersions, cutoffs),
        "rolling": rolling,
        "detection_by_deadline": power,
    }
    (REPORT / "review_simulation_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draw_detection_curves(power)
    print(json.dumps(rolling, indent=2))
    for scenario, methods in power.items():
        print(scenario)
        for name, path in methods.items():
            print(name, {deadline: round(100 * path[deadline], 2)
                         for deadline in (20, 26, len(path) - 1)})


if __name__ == "__main__":
    main()

