"""Check the report's monitoring comparisons at matched simulated false-alarm rates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_chronological_replay import METHODS as REPORT_METHODS, monitor_paths
from analysis_open_air import FAMILY_ALPHA
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


SEED = 20261128
BASELINE = "prior_league"
EXTRA_DISPERSION = 1.5
SHARED_BLOCK_DAYS = 14
SHARED_GAMMA_FRACTION = .5
HOLDOUT_SEASONS = (2025, 2026)
POWER_SCENARIOS = ((2025, 1, 1.20), (2025, 13, 1.20), (2026, 1, 1.20), (2026, 13, 1.40))
METHODS = (*REPORT_METHODS, "season_end_scan")


def load_replay(source):
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    date_columns = ["opener", "series_complete", "latest_league_final"]
    audit = pd.read_csv(source / "forecast_audit.csv", parse_dates=date_columns)
    chosen = audit.season.isin(HOLDOUT_SEASONS) & (audit.usual_venue | audit.venue_id.eq(2529))
    holdout = audit.loc[chosen].sort_values(["series_complete", "opener", "series_id"])
    streams = {key: group for key, group in holdout.groupby(["home_team", "metric"], sort=True)}
    family_size = settings["family_streams_per_method_and_forecast"]
    horizon = settings["series_horizon_2025_2026"]
    dispersions = {metric: fits["replay_2025_2026"][BASELINE] for metric, fits in settings["dispersion"].items()}
    if len(streams) != family_size or any(len(series) > horizon for series in streams.values()):
        raise ValueError("Series streams do not match the family and horizon declared in the replay")
    if any(tuple(series.season.unique()) != HOLDOUT_SEASONS for series in streams.values()):
        raise ValueError("Each monitored stream needs both seasons in order")
    if not np.isfinite(holdout[BASELINE]).all() or holdout[BASELINE].le(0).any():
        raise ValueError("The calibration needs positive, finite series forecasts")
    return audit, streams, dispersions, family_size, horizon


def comparison_paths(counts, means, seasons, dispersion, family_size, horizon):
    paths, boundaries = monitor_paths(counts, means, seasons, dispersion, family_size, horizon)
    season_ends = np.r_[seasons[:-1] != seasons[1:], True]
    # Two planned looks are a subset of the every-series crossing event.
    return (*paths, np.where(season_ends, paths[2], -np.inf)), (*boundaries, boundaries[2])


def null_family_maxima(streams, dispersions, family_size, horizon, replicates, rng, scenario):
    """Use one set of counts per replicate for all four methods."""
    family_maxima = np.full((len(METHODS), replicates), -np.inf)
    shared = None
    if scenario == "shared_14_day_shocks" and max(dispersions.values()) > 0:
        first_date = min(series.series_complete.min() for series in streams.values())
        last_date = max(series.series_complete.max() for series in streams.values())
        blocks = (last_date - first_date).days // SHARED_BLOCK_DAYS + 1
        shared_shape = SHARED_GAMMA_FRACTION / max(dispersions.values())
        shared = rng.gamma(shared_shape, size=(replicates, blocks))
    for (_, metric), series in streams.items():
        means = series[BASELINE].to_numpy()
        dispersion = dispersions[metric]
        size = (replicates, len(means))
        if shared is not None and dispersion > 0:
            blocks = (series.series_complete - first_date).dt.days.to_numpy() // SHARED_BLOCK_DAYS
            individual = rng.gamma(1 / dispersion - shared_shape, size=size)
            # Common and individual Gamma shapes sum to 1/phi, preserving each marginal law.
            multipliers = dispersion * (shared[:, blocks] + individual)
        else:
            true_dispersion = dispersion * EXTRA_DISPERSION if scenario == "extra_dispersion" else dispersion
            multipliers = gamma_multiplier(rng, true_dispersion, size)
        counts = rng.poisson(means * multipliers)
        paths, boundaries = comparison_paths(counts, means, series.season.to_numpy(), dispersion, family_size, horizon)
        for i, path in enumerate(paths):
            np.maximum(family_maxima[i], path.max(axis=-1), out=family_maxima[i])
    return family_maxima, np.log(boundaries)


def matched_log_cutoffs(maxima):
    """Use the upper order statistic with an extra rank for the future replicate."""
    size = maxima.shape[1]
    rank = int(np.ceil((size + 1) * (1 - FAMILY_ALPHA)))
    if rank > size:
        raise ValueError("More calibration replicates are needed for the requested error rate")
    log_quantile = np.partition(maxima, rank - 1, axis=1)[:, rank - 1]
    # Aim for a strict crossing of the estimated quantile.
    return np.nextafter(log_quantile, np.inf)


def summarize_null(scenario, maxima, cutoffs):
    rows = []
    for cutoff_type, limits in cutoffs.items():
        for method, peak, limit in zip(METHODS, maxima, limits, strict=True):
            risk, low, high = summarize_binary(peak >= limit)
            rows.append({"scenario": scenario, "cutoff_type": cutoff_type, "method": method,
                         "family_alarm_rate": risk, "mc_ci_low": low, "mc_ci_high": high,
                         "replicates": len(peak)})
    return rows


def log_crossings(path, cutoff):
    """Find the first crossing, returning the actual path length if censored."""
    reached = path >= cutoff
    return np.where(reached.any(axis=-1), reached.argmax(axis=-1), path.shape[-1])


def compare_power(streams, dispersions, family_size, horizon, replicates, rng, cutoffs):
    rates, gaps = [], []
    for metric, dispersion in dispersions.items():
        series = streams["KCR", metric]
        means = series[BASELINE].to_numpy()
        seasons = series.season.to_numpy()
        for year, position, ratio in POWER_SCENARIOS:
            onset = np.flatnonzero(seasons == year)[position - 1]
            true_means = means.copy()
            true_means[onset:] *= ratio
            shocks = gamma_multiplier(rng, dispersion, (replicates, len(means)))
            counts = rng.poisson(true_means * shocks)
            paths, _ = comparison_paths(counts, means, seasons, dispersion, family_size, horizon)
            for cutoff_type, limits in cutoffs.items():
                case = {"metric": metric, "onset_season": year, "onset_home_series": position,
                        "true_rate_ratio": ratio, "cutoff_type": cutoff_type, "replicates": replicates}
                hit = {}
                for method, path, limit in zip(METHODS, paths, limits, strict=True):
                    first = log_crossings(path, limit)
                    hit[method] = (first >= onset) & (first < len(means))
                    power, low, high = summarize_binary(hit[method])
                    rates.append({**case, "method": method, "detection_rate": power, "mc_ci_low": low,
                                  "mc_ci_high": high, "pre_change_alarm_rate": np.mean(first < onset),
                                  "median_delay_series": np.median(first[hit[method]] - onset + 1)
                                  if hit[method].any() else np.nan})
                # The contrasts use the same simulated count paths, including their joint outcomes.
                for contender in METHODS[1:]:
                    difference = hit[contender].astype(float) - hit["pooled_start"]
                    estimate = difference.mean()
                    margin = 1.96 * difference.std(ddof=1) / np.sqrt(replicates)
                    gaps.append({**case, "method": contender, "compared_with": "pooled_start",
                                 "power_difference": estimate, "paired_mc_ci_low": estimate - margin,
                                 "paired_mc_ci_high": estimate + margin})
    return pd.DataFrame(rates), pd.DataFrame(gaps)


def replay_cutoffs(streams, dispersions, family_size, horizon, cutoffs):
    rows = []
    for (team, metric), series in streams.items():
        paths, _ = comparison_paths(series.observed.to_numpy(), series[BASELINE].to_numpy(),
                                    series.season.to_numpy(), dispersions[metric], family_size, horizon)
        for cutoff_type, limits in cutoffs.items():
            for method, path, limit in zip(METHODS, paths, limits, strict=True):
                crossing = log_crossings(path, limit).item()
                alarm = series.iloc[crossing] if crossing < len(series) else None
                rows.append({"team": team, "metric": metric, "method": method, "cutoff_type": cutoff_type,
                             "first_alarm_date": alarm.series_complete if alarm is not None else pd.NaT,
                             "home_series_at_alarm": crossing + 1 if alarm is not None else np.nan})
    return pd.DataFrame(rows)


def historical_and_timing_checks(audit, streams):
    history = audit.loc[audit.season.lt(min(HOLDOUT_SEASONS)) & audit.usual_venue].copy()
    history["relative_error"] = (history.observed - history[BASELINE]) / history[BASELINE]
    by_season = []
    for season, series in history.groupby("season"):
        keys = ["home_team", "series_id"]
        pairs = series.pivot(index=keys, columns="metric", values="relative_error").dropna()
        correlation = pairs["runs"].corr(pairs["home_runs"])
        for metric, subset in series.groupby("metric"):
            park_rates = subset.groupby("home_team").agg(observed=("observed", "sum"), forecast=(BASELINE, "sum"))
            ratios = park_rates.observed / park_rates.forecast
            by_season.append({"season": season, "metric": metric, "club_streams": len(park_rates),
                              "league_observed_over_forecast": subset.observed.sum() / subset[BASELINE].sum(),
                              "min_club_observed_over_forecast": ratios.min(),
                              "max_club_observed_over_forecast": ratios.max(),
                              "clubs_outside_0_9_to_1_1": ((ratios < .9) | (ratios > 1.1)).sum(),
                              "same_series_cross_metric_error_correlation": correlation,
                              "paired_series_for_correlation": len(pairs)})
    timing = []
    for (team, metric), series in streams.items():
        by_opener = series.sort_values(["opener", "series_id"])
        previous_last_final = by_opener.series_complete.cummax().shift()
        timing.append({"team": team, "metric": metric, "series": len(series),
                       "games": series.verified_games.sum(),
                       "missing_games": (series.scheduled_games - series.verified_games).sum(),
                       "opener_on_or_before_previous_final": by_opener.opener.le(previous_last_final).sum(),
                       "league_inputs_on_or_after_opener": series.latest_league_final.ge(series.opener).sum()})
    return pd.DataFrame(by_season), pd.DataFrame(timing)


def run_analysis(source, output, replicates):
    audit, streams, dispersions, family_size, horizon = load_replay(source)
    random_sources = [np.random.default_rng(seed) for seed in np.random.SeedSequence(SEED).spawn(5)]
    calibrated, nominal = null_family_maxima(streams, dispersions, family_size, horizon, replicates,
                                             random_sources[0], "working_null")
    cutoffs = {"report": nominal, "matched_simulated_size": matched_log_cutoffs(calibrated)}
    null_rows = []
    for scenario, rng in zip(("working_null", "extra_dispersion", "shared_14_day_shocks"), random_sources[1:4], strict=True):
        maxima, _ = null_family_maxima(streams, dispersions, family_size, horizon, replicates, rng, scenario)
        null_rows.extend(summarize_null(scenario, maxima, cutoffs))
    powers, differences = compare_power(streams, dispersions, family_size, horizon, replicates, random_sources[4], cutoffs)
    historical, timing = historical_and_timing_checks(audit, streams)
    limits = pd.DataFrame({"method": METHODS, **{key: np.exp(values) for key, values in cutoffs.items()}})
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "cutoffs": limits, "family_false_alarms": pd.DataFrame(null_rows), "matched_power": powers,
        "paired_power_differences": differences, "historical_forecast_check": historical, "chronology_check": timing,
        "replay_cutoff_sensitivity": replay_cutoffs(streams, dispersions, family_size, horizon, cutoffs),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    metadata = {
        "replicates_per_calibration_and_evaluation": replicates, "seed": SEED, "family_size": family_size,
        "horizon": horizon, "family_alpha": FAMILY_ALPHA, "forecast": BASELINE, "extra_dispersion_factor": EXTRA_DISPERSION,
        "shared_block_days": SHARED_BLOCK_DAYS, "shared_gamma_shape_fraction_of_smaller_shape": SHARED_GAMMA_FRACTION,
        "calibration": "Each method uses the simulated global-null maximum across all its eligible looks and streams. "
                       "Threshold fitting, null evaluations and paired power simulations use separate draws.",
        "season_end_scan": "Uses the full e-SR path at both season endpoints, with the same analytic cutoff "
                           "as the series scan because its permitted looks are a subset.",
        "scope": "Forecasts are fixed at their replay values. The working null and extra-dispersion scenario use "
                 "independent counts across streams, including the two outcomes for each series. The block scenario "
                 "introduces correlated rates while preserving each marginal count law. None of these joint designs "
                 "enforces home runs as a subset of runs or regenerates the pre-series league adjustment.",
    }
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return pd.DataFrame(null_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("output_chronological_park_replay"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_monitor_calibration"))
    parser.add_argument("--replicates", type=int, default=5_000)
    args = parser.parse_args()
    if args.replicates < 20:
        parser.error("--replicates must be at least 20")
    table = run_analysis(args.source_dir, args.output_dir, args.replicates)
    print(table[["scenario", "cutoff_type", "method", "family_alarm_rate"]].to_string(index=False))
