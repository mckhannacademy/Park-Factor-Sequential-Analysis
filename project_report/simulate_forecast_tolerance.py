"""Compare every-series detectors with and without a forecast tolerance band.

Run from the repository root:
    .venv/Scripts/python.exe -m project_report.simulate_forecast_tolerance
"""

import json
from pathlib import Path

import numpy as np

from analysis_monitor_calibration import load_replay, log_crossings, matched_log_cutoffs
from analysis_open_air import FAMILY_ALPHA
from analysis_stadium_changes import detector_paths
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


REPLAY = Path("output_chronological_park_replay")
OUTPUT = Path("project_report/forecast_tolerance_results.json")
SEED = 2026120207
REPLICATES = 5_000
TOLERANCE = .05
METHODS = {"exact_forecast": 0., "tolerance_band": TOLERANCE}
NULL_PROFILES = ("center", "lower_edge", "upper_edge", "gradual_drift")
POWER_SCENARIOS = (
    ("kauffman_runs_increase", "KCR", "runs", 1.20),
    ("kauffman_runs_decrease", "KCR", "runs", .80),
    ("camden_home_runs_increase", "BAL", "home_runs", 1.20),
)
ONSET_SERIES_2025 = 13
EARLY_DEADLINE = 20


def mean_multiplier(profile, length):
    if profile == "gradual_drift":
        return np.linspace(1 - TOLERANCE, 1 + TOLERANCE, length)
    return {"center": 1., "lower_edge": 1 - TOLERANCE, "upper_edge": 1 + TOLERANCE}[profile]


def log_paths(counts, means, dispersion):
    return {
        name: detector_paths(counts, means, dispersion, forecast_tolerance=tolerance)[0]
        for name, tolerance in METHODS.items()
    }


def simulate_counts(rng, means, dispersion):
    return rng.poisson(means * gamma_multiplier(rng, dispersion, (REPLICATES, len(means))))


def family_maxima(streams, dispersions, profile, rng):
    maxima = np.full((len(METHODS), REPLICATES), -np.inf)
    for (_, metric), series in streams.items():
        means = series["prior_league"].to_numpy()
        dispersion = dispersions[metric]
        counts = simulate_counts(rng, means * mean_multiplier(profile, len(means)), dispersion)
        for row, path in zip(maxima, log_paths(counts, means, dispersion).values(), strict=True):
            np.maximum(row, path.max(axis=-1), out=row)
    return maxima


def summarize(events):
    rate, low, high = summarize_binary(events)
    return {"rate": rate, "wilson_low": low, "wilson_high": high}


def summarize_paired(first, second):
    difference = second.astype(float) - first.astype(float)
    estimate = float(difference.mean())
    margin = 1.96 * float(difference.std(ddof=1)) / np.sqrt(len(difference))
    return {"band_minus_exact": estimate, "mc_low": estimate - margin, "mc_high": estimate + margin}


def evaluate_null(streams, dispersions, cutoffs, rng):
    results = {}
    for profile in NULL_PROFILES:
        maxima = family_maxima(streams, dispersions, profile, rng)
        results[profile] = {
            comparison: {
                method: summarize(events)
                for method, events in zip(METHODS, maxima >= limits[:, None], strict=True)
            }
            for comparison, limits in cutoffs.items()
        }
    return results


def evaluate_power(streams, dispersions, cutoffs, rng):
    results = {}
    for name, team, metric, ratio in POWER_SCENARIOS:
        series = streams[team, metric]
        means = series["prior_league"].to_numpy()
        onset = np.flatnonzero(series.season.eq(2025))[ONSET_SERIES_2025 - 1]
        shifted = means.copy()
        shifted[onset:] *= ratio
        counts = simulate_counts(rng, shifted, dispersions[metric])
        paths = log_paths(counts, means, dispersions[metric])
        results[name] = {"team": team, "outcome": metric, "post_change_ratio": ratio,
                         "last_deadline": len(means) - int(onset)}
        for comparison, limits in cutoffs.items():
            stops = {
                method: log_crossings(path, limit)
                for (method, path), limit in zip(paths.items(), limits, strict=True)
            }
            early = {name: (first >= onset) & (first < onset + EARLY_DEADLINE)
                     for name, first in stops.items()}
            final = {name: (first >= onset) & (first < len(means))
                     for name, first in stops.items()}
            results[name][comparison] = {
                "by_20": {method: summarize(events) for method, events in early.items()},
                "by_end": {method: summarize(events) for method, events in final.items()},
                "paired_difference_by_20": summarize_paired(*early.values()),
                "paired_difference_by_end": summarize_paired(*final.values()),
            }
    return results


def replay_cases(streams, dispersions, analytic_cutoff):
    cases = {}
    for team in ("BAL", "ATH"):
        series = streams[team, "home_runs"]
        paths = log_paths(series.observed, series.prior_league, dispersions["home_runs"])
        cases[team] = {}
        for method, path in paths.items():
            first = log_crossings(path, analytic_cutoff).item()
            cases[team][method] = {
                "first_alarm": series.series_complete.iloc[first].strftime("%Y-%m-%d")
                if first < len(series) else None,
                "series_at_alarm": first + 1 if first < len(series) else None,
                "peak_over_cutoff": float(np.exp(path.max() - analytic_cutoff)),
            }
    return cases


def main():
    _, streams, dispersions, family_size, horizon = load_replay(REPLAY)
    calibration_seed, evaluation_seed, power_seed = np.random.SeedSequence(SEED).spawn(3)
    calibration_rng = np.random.default_rng(calibration_seed)
    by_profile = {
        profile: matched_log_cutoffs(family_maxima(streams, dispersions, profile, calibration_rng))
        for profile in NULL_PROFILES
    }
    log_analytic = np.log(family_size * horizon / FAMILY_ALPHA)
    cutoffs = {
        "analytic": np.full(len(METHODS), log_analytic),
        "calibrated_profiles": np.max(list(by_profile.values()), axis=0),
    }
    null = evaluate_null(streams, dispersions, cutoffs, np.random.default_rng(evaluation_seed))
    power = evaluate_power(streams, dispersions, cutoffs, np.random.default_rng(power_seed))
    cases = replay_cases(streams, dispersions, log_analytic)
    results = {
        "seed": SEED, "replicates_per_profile_per_stage": REPLICATES,
        "tolerance": TOLERANCE, "family_size": family_size, "horizon": horizon,
        "onset_home_series_2025": ONSET_SERIES_2025, "early_deadline": EARLY_DEADLINE,
        "cutoffs": {name: dict(zip(METHODS, np.exp(limits).tolist(), strict=True))
                    for name, limits in cutoffs.items()},
        "calibration_cutoffs_by_profile": {
            name: dict(zip(METHODS, np.exp(limits).tolist(), strict=True))
            for name, limits in by_profile.items()
        },
        "null": null, "power": power, "case_replays": cases,
    }
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["cutoffs"], indent=2))
    for profile, options in null.items():
        print(profile, {name: [round(100 * row["rate"], 2) for row in methods.values()]
                        for name, methods in options.items()})
    for scenario in power:
        print(scenario, {name: {
            deadline: [round(100 * row["rate"], 2) for row in power[scenario][name][deadline].values()]
            for deadline in ("by_20", "by_end")} for name in cutoffs})
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()

