"""Extend the archived e-SR experiment on its fixed forecast schedules."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from analysis_monitor_calibration import load_replay, log_crossings, matched_log_cutoffs
from analysis_stadium_changes import RATE_RATIOS, detector_paths
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


OUT = Path(__file__).resolve().parent
SEED = 2026120601
REPLICATES = 5_000
POWER_REPLICATES = 10_000
DELTAS = np.array([0., .01, .025, .05, .075])
SHIFTS = (.70, .80, .90, 1.10, 1.20, 1.30)
SHARED = {"exact": (0., 0.), "minus_5": (-.05, -.05), "plus_5": (.05, .05),
          "drift_minus_5_to_plus_5": (-.05, .05)}
PROFILES = SHARED | {"minus_2p5": (-.025, -.025), "plus_2p5": (.025, .025),
                     "minus_1": (-.01, -.01), "plus_1": (.01, .01),
                     "minus_7p5": (-.075, -.075), "plus_7p5": (.075, .075)}


def probability(events):
    rate, low, high = summarize_binary(events)
    return {"rate": rate, "wilson_low": low, "wilson_high": high,
            "events": int(events.sum()), "trials": len(events)}


def paired_change(events, reference):
    difference = events.astype(float) - reference
    estimate = float(difference.mean())
    margin = norm.ppf(.975) * difference.std(ddof=1) / np.sqrt(len(difference))
    return {"difference_vs_delta_0": estimate, "paired_mc_low": estimate - margin,
            "paired_mc_high": estimate + margin}


def family_maxima(streams, dispersions, offsets, rng):
    maxima = np.full((len(DELTAS), REPLICATES), -np.inf)
    for (_, metric), series in streams.items():
        means = series.prior_league.to_numpy()
        phi = dispersions[metric]
        multiplier = 1 + np.linspace(*offsets, len(series))
        counts = rng.poisson(means * multiplier * gamma_multiplier(rng, phi, (REPLICATES, len(series))))
        for row, delta in zip(maxima, DELTAS, strict=True):
            path = detector_paths(counts, means, phi, forecast_tolerance=delta)[0]
            np.maximum(row, path.max(axis=-1), out=row)
    return maxima


def classify(offsets, delta):
    return "inside" if max(abs(x) for x in offsets) <= delta + 1e-12 else "outside"


def calibrate_and_validate(streams, dispersions, analytic, calibration_rng, evaluation_rng):
    profile_limits = {}
    for name, offsets in SHARED.items():
        profile_limits[name] = matched_log_cutoffs(family_maxima(streams, dispersions, offsets, calibration_rng))
        print(f"Calibrated {name}", flush=True)
    tuned = np.max(list(profile_limits.values()), axis=0)
    policies = {"analytic": np.full(len(DELTAS), analytic), "calibrated": tuned}
    validation = []
    for name, offsets in PROFILES.items():
        maxima = family_maxima(streams, dispersions, offsets, evaluation_rng)
        for policy, limits in policies.items():
            events = maxima >= limits[:, None]
            for i, delta in enumerate(DELTAS):
                validation.append({
                    "profile": name, "starting_deviation": offsets[0], "ending_deviation": offsets[1],
                    "delta": delta, "formal_null": classify(offsets, delta), "policy": policy,
                    "alarm_threshold": np.exp(limits[i]), **probability(events[i]),
                    **paired_change(events[i], events[0]),
                })
        print(f"Validated {name}", flush=True)
    validation = pd.DataFrame(validation)
    calibration = validation.loc[validation.policy.eq("calibrated") & validation.profile.isin(SHARED)].copy()
    calibration["profile_specific_cutoff"] = [
        np.exp(profile_limits[row.profile][np.flatnonzero(DELTAS == row.delta)[0]])
        for row in calibration.itertuples()
    ]
    calibration["determines_cutoff"] = calibration.profile_specific_cutoff.eq(calibration.alarm_threshold)
    calibration["max_held_out_family_alarm_rate"] = calibration.groupby("delta")["rate"].transform("max")
    validation.to_csv(OUT / "forecast_tolerance_sensitivity.csv", index=False)
    calibration.to_csv(OUT / "forecast_tolerance_calibration.csv", index=False)
    return policies


def compare_power(series, dispersion, policies, rng):
    means = series.prior_league.to_numpy()
    onset = np.flatnonzero(series.season.eq(2025))[12]
    final = len(means)
    affected = final - onset
    curves, summaries = [], []
    for ratio in SHIFTS:
        truth = means.copy()
        truth[onset:] *= ratio
        counts = rng.poisson(truth * gamma_multiplier(rng, dispersion, (POWER_REPLICATES, final)))
        paths = [detector_paths(counts, means, dispersion, forecast_tolerance=delta)[0] for delta in DELTAS]
        for policy, limits in policies.items():
            first = np.stack([log_crossings(path, limit) for path, limit in zip(paths, limits, strict=True)])
            successful = (first >= onset) & (first < final)
            for i, delta in enumerate(DELTAS):
                fields = {"scoring_multiplier": ratio, "delta": delta, "policy": policy,
                          "alarm_threshold": np.exp(limits[i]), "onset_date": series.series_complete.iloc[onset].date(),
                          "max_affected_series": affected}
                for deadline in range(1, affected + 1):
                    by_deadline = successful & (first < onset + deadline)
                    curves.append(fields | {"affected_series": deadline} |
                                  probability(by_deadline[i]) | paired_change(by_deadline[i], by_deadline[0]))
                delays = first[i, successful[i]] - onset + 1
                events = {"pre_change_alarm": first[i] < onset, "no_alarm_by_final": first[i] == final,
                          "no_post_change_detection": ~successful[i], "detected_by_final": successful[i]}
                events.update({f"detected_by_{d}": successful[i] & (first[i] < onset + d)
                               for d in (5, 10, 20)})
                for outcome, indicators in events.items():
                    delay = {}
                    if outcome == "detected_by_final" and len(delays):
                        delay = {"conditional_mean_delay": delays.mean(), "conditional_median_delay": np.median(delays)}
                    summaries.append(fields | {"outcome": outcome} | probability(indicators) | delay)
    pd.DataFrame(curves).to_csv(OUT / "forecast_tolerance_power_curves.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "forecast_tolerance_power.csv", index=False)


def replay_cases(streams, dispersions, policies):
    rows = []
    for club, venue in (("BAL", "Camden Yards"), ("ATH", "Sutter Health Park")):
        series = streams[club, "home_runs"]
        for i, delta in enumerate(DELTAS):
            path = detector_paths(series.observed.to_numpy(), series.prior_league.to_numpy(),
                                  dispersions["home_runs"], forecast_tolerance=delta)[0]
            for policy, limits in policies.items():
                first = int(log_crossings(path, limits[i]))
                crossed = first < len(series)
                rows.append({"team": club, "venue": venue, "delta": delta, "policy": policy,
                             "alarm_threshold": np.exp(limits[i]), "alarmed": crossed,
                             "first_alarm_date": series.series_complete.iloc[first].date() if crossed else None,
                             "completed_series_at_alarm": first + 1 if crossed else None,
                             "maximum_detector_statistic": np.exp(path.max()),
                             "maximum_over_threshold": np.exp(path.max() - limits[i])})
    pd.DataFrame(rows).to_csv(OUT / "forecast_tolerance_case_replays.csv", index=False)


def main():
    _, streams, dispersions, family, horizon = load_replay(Path("output_chronological_park_replay"))
    assert (family, horizon) == (44, 64)
    assert np.all(np.abs(RATE_RATIOS - 1) > DELTAS.max())
    calibration, validation, power = [np.random.default_rng(seed) for seed in np.random.SeedSequence(SEED).spawn(3)]
    policies = calibrate_and_validate(streams, dispersions, np.log(family * horizon / .05), calibration, validation)
    compare_power(streams["KCR", "runs"], dispersions["runs"], policies, power)
    replay_cases(streams, dispersions, policies)


if __name__ == "__main__":
    main()
