"""Replay venue-level e-detectors on player-adjusted Statcast scoring."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from adjusted_park_factors import load_open_air_season
from analysis_open_air import FAMILY_ALPHA
from analysis_statcast_park_targets import fit_players, game_expectations, load_turns
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


REFERENCE_YEARS = (2022, 2023, 2024)
REPLAY_YEARS = (2025, 2026)
METRICS = ("runs", "home_runs")
KEYS = ["team", "venue_id"]
# Fixed two-season budget per stream, including room for makeup series.
HORIZON = 64
RATE_RATIOS = np.array([1 / 1.50, 1 / 1.25, 1 / 1.10, 1.10, 1.25, 1.50])
KNOWN_CHANGES = {
    2: (2025, "https://www.mlb.com/orioles/ballpark/ground-rules"),
    7: (2026, "https://www.mlb.com/royals/press-release/royals-announce-new-dimensions-for-kauffman-stadium"),
}
SEED = 20261124


def series_counts(schedule, turns, metric):
    historical = turns.loc[turns.season.isin(REFERENCE_YEARS)]
    model, fit = fit_players(historical, metric)
    expected = f"expected_opponent_{metric}"
    totals = game_expectations(turns, model, metric)
    totals["observed"] = totals["statcast_runs" if metric == "runs" else "home_runs_against"]
    scores = schedule.set_index("mlb_game_pk").loc[totals.mlb_game_pk]
    official = np.where(totals.is_home_batter, scores.home_score, scores.away_score)
    if not np.array_equal(totals.statcast_runs, official):
        raise ValueError("Cached Statcast scores disagree with the game schedule")
    games = totals.groupby("mlb_game_pk").agg(
        observed=("observed", "sum"), expected=(expected, "sum"), sides=("is_home_batter", "size"),
    )
    if not games.sides.eq(2).all() or games.expected.le(0).any():
        raise ValueError("Expected a positive scoring exposure for both sides of each verified game")
    games = schedule.join(games, on="mlb_game_pk", validate="one_to_one")
    series = games.groupby(["season", *KEYS, "series_id"], as_index=False).agg(
        venue=("venue", "last"), first_game_date=("date", "min"), date=("date", "max"),
        scheduled_games=("mlb_game_pk", "size"), verified_games=("observed", "count"),
        observed=("observed", "sum"), expected=("expected", "sum"),
    )
    return series.sort_values(["date", "first_game_date", "series_id"]), fit


def fit_reference(series):
    past = series.loc[series.season.isin(REFERENCE_YEARS) & series.verified_games.gt(0)]
    references = past.groupby(KEYS).agg(
        venue=("venue", "last"), reference_years=("season", "nunique"),
        reference_games=("verified_games", "sum"), reference_observed=("observed", "sum"),
        reference_expected=("expected", "sum"),
    )
    references = references.loc[references.reference_years.eq(len(REFERENCE_YEARS))].copy()
    if references.empty or references.reference_observed.le(0).any():
        raise ValueError("Historical venue calibration requires positive counts and a complete reference window")
    references["reference_multiplier"] = references.reference_observed / references.reference_expected
    past = past.join(references.reference_multiplier, on=KEYS, how="inner")
    mean = past.expected * past.reference_multiplier
    # Pooled moment estimate for Var(Y | mu) = mu + dispersion * mu**2.
    dispersion = max(0., float(np.sum((past.observed - mean)**2 - mean) / np.sum(mean**2)))
    return references, dispersion


def log_factors(count, mean, dispersion, *, forecast_tolerance=0.):
    """Use the null band edge in the direction of each rate alternative."""
    count = np.asarray(count)[..., None]
    mean = np.asarray(mean)[..., None]
    ratios = RATE_RATIOS
    if not 0 <= forecast_tolerance < np.min(np.abs(ratios - 1)):
        raise ValueError("The forecast tolerance must leave every alternative outside the null band")
    null_ratios = np.where(ratios > 1, 1 + forecast_tolerance, 1 - forecast_tolerance)
    log_rate_ratio = np.log(ratios / null_ratios)
    change = ratios - null_ratios
    if dispersion == 0:
        return count * log_rate_ratio - mean * change
    scaled_mean = dispersion * mean
    log_denominator_ratio = np.log1p(scaled_mean * change / (1 + scaled_mean * null_ratios))
    return count * log_rate_ratio - (count + 1 / dispersion) * log_denominator_ratio


def detector_paths(count, mean, dispersion, *, forecast_tolerance=0.):
    """Return log e-SR and fixed-start log e-process along the last input axis."""
    increments = log_factors(count, mean, dispersion, forecast_tolerance=forecast_tolerance)
    fixed_start = np.cumsum(increments, axis=-2)
    log_sr = np.full_like(increments[..., 0, :], -np.inf, dtype=float)
    sr = np.empty_like(increments)
    for look in range(increments.shape[-2]):
        log_sr = np.logaddexp(log_sr, 0.) + increments[..., look, :]
        sr[..., look, :] = log_sr
    log_size = np.log(len(RATE_RATIOS))
    return logsumexp(sr, axis=-1) - log_size, logsumexp(fixed_start, axis=-1) - log_size


def first_alarm(paths, threshold):
    """Return the zero-based crossing index, using the path length for censoring."""
    crossed = paths >= np.log(threshold)
    return np.where(crossed.any(axis=-1), crossed.argmax(axis=-1), crossed.shape[-1])


def replay(series, references, dispersion, family_size):
    holdout = series.loc[series.season.isin(REPLAY_YEARS)].join(references.reference_multiplier, on=KEYS)
    unmonitored = holdout.loc[holdout.reference_multiplier.isna()].groupby(["season", *KEYS], as_index=False).agg(
        venue=("venue", "last"), games=("scheduled_games", "sum"),
    )
    holdout = holdout.loc[holdout.reference_multiplier.notna() & holdout.verified_games.gt(0)].copy()
    holdout["null_mean"] = holdout.expected * holdout.reference_multiplier
    group_paths, summaries = [], []
    for (team, venue_id), group in holdout.groupby(KEYS):
        group = group.head(HORIZON).copy()
        sr, fixed = detector_paths(group.observed, group.null_mean, dispersion)
        group["series_number"] = np.arange(1, len(group) + 1)
        group["log_e_sr"], group["log_fixed_start_e"] = sr, fixed
        summary = {"team": team, "venue_id": venue_id, "venue": group.venue.iloc[-1],
                   "monitored_series": len(group), "verified_games": group.verified_games.sum()}
        for label, path, threshold in (("e_sr", sr, HORIZON * family_size / FAMILY_ALPHA),
                                       ("fixed_start", fixed, family_size / FAMILY_ALPHA)):
            crossing = first_alarm(path, threshold).item()
            summary[f"peak_{label}"] = np.exp(path.max())
            summary[f"first_{label}_alarm"] = group.date.iloc[crossing] if crossing < len(group) else pd.NaT
        group_paths.append(group)
        summaries.append(summary)
    return pd.concat(group_paths), pd.DataFrame(summaries), unmonitored


def simulate(paths, dispersion, family_size, replicates, rng):
    """Measure false alarms and power with fitted exposures held fixed."""
    thresholds = (HORIZON * family_size / FAMILY_ALPHA, family_size / FAMILY_ALPHA)
    groups = [group for _, group in paths.groupby(KEYS)]
    results = []

    def run(group, multiplier=1., onset=0, extra_variance=0.):
        mean = group.null_mean.to_numpy()
        true_mean = mean.copy()
        true_mean[onset:] *= multiplier
        size = (replicates, len(mean))
        shocks = gamma_multiplier(rng, dispersion, size)
        if extra_variance:
            shocks *= gamma_multiplier(rng, extra_variance, size)
        count = rng.poisson(true_mean * shocks)
        return [first_alarm(path, threshold) for path, threshold in
                zip(detector_paths(count, mean, dispersion), thresholds, strict=True)]

    def record(method, scenario, alarms, venue="All monitored venues", onset_season=None, ratio=1.):
        estimate, low, high = summarize_binary(alarms)
        results.append({"method": method, "scenario": scenario, "venue": venue, "onset_season": onset_season,
                        "true_to_fitted_rate_ratio": ratio, "replicates": replicates,
                        "alarm_rate": estimate, "mc_ci_low": low, "mc_ci_high": high})

    methods = ("e_sr", "fixed_start")
    for scenario, multiplier, extra_variance in (("working null", 1., 0.), ("extra series variation", 1., .05),
                                                 ("true rate 15% above baseline", 1.15, 0.)):
        any_alarm = np.zeros((len(methods), replicates), dtype=bool)
        for group in groups:
            any_alarm |= np.asarray(run(group, multiplier, extra_variance=extra_variance)) < len(group)
        for method, alarms in zip(methods, any_alarm, strict=True):
            record(method, scenario, alarms, ratio=multiplier)

    for group in groups:
        change = KNOWN_CHANGES.get(group.venue_id.iloc[0])
        if change is None or not group.season.eq(change[0]).any():
            continue
        season, _ = change
        onset = np.flatnonzero(group.season.eq(season))[0]
        for ratio in (.8, 1.2, 1.4):
            for method, first in zip(methods, run(group, ratio, onset), strict=True):
                caught = (first >= onset) & (first < len(group))
                record(method, "persistent shift", caught, group.venue.iloc[-1], season, ratio)
                results[-1].update(pre_change_alarm_rate=float(np.mean(first < onset)),
                                   median_delay_series=float(np.median(first[caught] - onset + 1)) if caught.any() else None)
    return pd.DataFrame(results)


def plot_cases(paths, family_size, output):
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True, sharey=True, layout="constrained")
    ticks = [pd.Timestamp(year, month, 1) for year in REPLAY_YEARS for month in (4, 6, 8, 10)]
    for row, (venue_id, (season, _)) in enumerate(KNOWN_CHANGES.items()):
        for col, metric in enumerate(METRICS):
            axis = axes[row, col]
            park = paths.loc[paths.venue_id.eq(venue_id) & paths.metric.eq(metric)]
            if park.empty:
                axis.set_visible(False)
                continue
            for index, (_, year) in enumerate(park.groupby("season")):
                axis.plot(year.date, year.log_e_sr / np.log(10), color="C0",
                          label="e-Shiryaev–Roberts" if index == 0 else None)
                axis.plot(year.date, year.log_fixed_start_e / np.log(10), color="C1",
                          label="Fixed-start e-process" if index == 0 else None)
            for boundary, color in ((HORIZON * family_size / FAMILY_ALPHA, "C0"), (family_size / FAMILY_ALPHA, "C1")):
                axis.axhline(np.log10(boundary), linestyle=":", color=color)
            change_date = park.loc[park.season.eq(season), "first_game_date"].min()
            if pd.notna(change_date):
                axis.axvline(change_date, linestyle="--", color="0.35", label="First home game after fence change")
            axis.set_title(f"{park.venue.iloc[-1]} · {metric.replace('_', ' ')}")
            axis.set_ylabel("log₁₀ statistic")
            axis.set_xticks(ticks, [tick.strftime("%b %y") for tick in ticks])
    handles, labels = next((axis.get_legend_handles_labels() for axis in axes.flat if axis.get_visible()), ([], []))
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    figure.suptitle("Scoring shifts against 2022–2024 venue baselines\nCompleted home series, 2025–2026 · dotted lines show family alarm thresholds")
    figure.savefig(output, dpi=150)
    plt.close(figure)


def run_analysis(source, cache, output, replicates):
    years = REFERENCE_YEARS + REPLAY_YEARS
    seasons = {year: load_open_air_season(source, year) for year in years}
    schedule = pd.concat(seasons.values(), ignore_index=True).rename(columns={"home_team": "team"})
    turns = pd.concat([load_turns(cache, games, year) for year, games in seasons.items()], ignore_index=True)
    fitted = {}
    for metric in METRICS:
        series, fit = series_counts(schedule, turns, metric)
        references, dispersion = fit_reference(series)
        fitted[metric] = (series, fit, references, dispersion)
    family_size = sum(len(result[2]) for result in fitted.values())
    settings = {"reference_years": REFERENCE_YEARS, "replay_years": REPLAY_YEARS, "family_alpha": FAMILY_ALPHA,
                "family_size": family_size, "max_series_per_stream": HORIZON, "rate_ratios": RATE_RATIOS.tolist(),
                "e_sr_boundary": HORIZON * family_size / FAMILY_ALPHA, "fixed_start_boundary": family_size / FAMILY_ALPHA,
                "known_changes": KNOWN_CHANGES, "simulation_seed": SEED, "simulation_replicates": replicates,
                "model": "Series Gamma-Poisson with frozen player-adjusted exposure, venue multiplier, and pooled dispersion.",
                "exposure": "Both clubs' recorded batting turns. Verified games enter when their series is complete.",
                "error_scope": "Separate family budgets for the e-SR analysis and fixed-start comparison, each across both metrics and all historical venue streams. Bounds require valid conditional likelihood ratios.",
                "fit": {}}
    outputs = {name: [] for name in ("series_paths", "venue_alarms", "historical_references", "season_rates", "simulation")}
    rng = np.random.default_rng(SEED)
    for metric, (series, fit, references, dispersion) in fitted.items():
        paths, summary, unmonitored = replay(series, references, dispersion, family_size)
        annual = series.join(references.reference_multiplier, on=KEYS, how="inner")
        annual["null_mean"] = annual.expected * annual.reference_multiplier
        annual = annual.groupby(["season", *KEYS], as_index=False).agg(
            venue=("venue", "last"), scheduled_games=("scheduled_games", "sum"), verified_games=("verified_games", "sum"),
            observed=("observed", "sum"), null_mean=("null_mean", "sum"),
        )
        annual["observed_to_reference_pct"] = 100 * annual.observed / annual.null_mean
        settings["fit"][metric] = {"player_model": fit, "series_dispersion": dispersion,
                                  "venue_seasons_without_reference": unmonitored.to_dict(orient="records")}
        for name, frame in (("series_paths", paths), ("venue_alarms", summary), ("historical_references", references.reset_index()),
                            ("season_rates", annual), ("simulation", simulate(paths, dispersion, family_size, replicates, rng))):
            outputs[name].append(frame.assign(metric=metric))
    output.mkdir(parents=True, exist_ok=True)
    for name, pieces in outputs.items():
        pd.concat(pieces, ignore_index=True).to_csv(output / f"{name}.csv", index=False)
    (output / "analysis_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    plot_cases(pd.concat(outputs["series_paths"]), family_size, output / "known_changes.png")
    return pd.concat(outputs["venue_alarms"], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".venv/statcast_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_stadium_changes_2025_2026"))
    parser.add_argument("--replicates", type=int, default=2_000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    summary = run_analysis(args.source, args.cache, args.output_dir, args.replicates)
    print(summary.loc[summary.venue_id.isin(KNOWN_CHANGES)].to_string(index=False))
