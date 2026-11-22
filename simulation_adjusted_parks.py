"""Check the adjusted intervals on simulated counts on the observed 2024 schedule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from adjusted_park_factors import (FAMILY_ALPHA, LOOK_DATES, LOOK_WEIGHTS, NEUTRAL_HIGH, NEUTRAL_LOW,
                                   build_design, critical_values, estimate, fit_mean, load_open_air_season)


SEED = 9032024
FACTORS = (95, 100, 105, 110, 120, 130)


def calibrate_variances(design, mean):
    """Estimate residual variances for mean-one Gamma multipliers at three levels."""
    residual = ((design.scores - mean) / mean).reshape(-1, 2)
    series_games = design.series_sum[:, ::2]
    n_games = np.asarray(series_games.sum(axis=1)).ravel()
    game_sums = residual.sum(axis=1)
    cross_games = np.sum((series_games @ game_sums)**2 - series_games @ (game_sums**2))
    series_var = max(0., cross_games / (4 * np.sum(n_games * (n_games - 1))))
    within_game = np.mean(residual[:, 0] * residual[:, 1])
    game_var = max(0., (within_game - series_var) / (1 + series_var))
    excess_score_var = np.mean(residual.ravel()**2 - 1 / mean)
    score_var = max(0., (1 + excess_score_var) / ((1 + series_var) * (1 + game_var)) - 1)
    return {"series": series_var, "game": game_var, "score": score_var}


def gamma_multiplier(rng, variance, size):
    if variance == 0:
        return np.ones(size)
    return rng.gamma(shape=1 / variance, scale=variance, size=size)


def summarize_binary(events):
    successes = int(events.sum())
    interval = binomtest(successes, len(events)).proportion_ci(method="wilson")
    return successes / len(events), interval.low, interval.high


def run_simulation(source, output, replicates, shared_shock_stress=False):
    rng = np.random.default_rng(SEED)
    dates = LOOK_DATES[2024]
    games = load_open_air_season(source, 2024)
    designs = [build_design(games.loc[games.date.le(cutoff)]) for cutoff in dates]
    full = designs[-1]
    beta, fitted, _ = fit_mean(full, full.scores)
    variances = calibrate_variances(full, fitted)
    factors = FACTORS
    if shared_shock_stress:
        # Allocate part of the marginal overdispersion to explicitly shared shocks.
        marginal_second_moment = np.prod([1 + variance for variance in variances.values()])
        series, game = .02, .04
        score = max(0., marginal_second_moment / ((1 + series) * (1 + game)) - 1)
        variances = {"series": series, "game": game, "score": score}
        factors = (100, 120)
    _, historical_se = estimate(full, full.scores, beta)
    focal = np.argsort(historical_se)[len(historical_se) // 2]
    venue = full.parks.iloc[focal]
    beta[full.venue_columns] = 0
    null_mean = np.exp(full.matrix @ beta)
    null_mean *= fitted.mean() / null_mean.mean()
    at_focal_venue = np.repeat(games.venue_id.eq(venue.venue_id).to_numpy(), 2)
    series_codes = np.repeat(pd.factorize(games.series_id, sort=True)[0], 2)
    monitor_cutoffs = [critical_values(design, FAMILY_ALPHA * weight)
                       for design, weight in zip(designs, LOOK_WEIGHTS, strict=True)]
    end_cutoffs = critical_values(full, FAMILY_ALPHA)
    neutral_low, neutral_high = np.log(np.array([NEUTRAL_LOW, NEUTRAL_HIGH]) / 100)
    results = []
    for true_factor in factors:
        # Centering over all parks attenuates a change in one park by (1 - 1 / number of parks).
        log_shift = np.log(true_factor / 100) / (1 - 1 / len(full.parks))
        means = null_mean * np.exp(log_shift * at_focal_venue)
        truth = np.full(len(full.parks), -log_shift / len(full.parks))
        truth[focal] += log_shift
        initials = [fit_mean(design, means[:design.matrix.shape[0]])[0] for design in designs]
        different = np.zeros((replicates, len(dates)), dtype=bool)
        outside = np.zeros_like(different)
        neutral = np.zeros_like(different)
        miss = np.zeros_like(different)
        end_different, end_outside, end_neutral, end_miss = np.zeros((4, replicates), dtype=bool)
        for draw in range(replicates):
            series = gamma_multiplier(rng, variances["series"], full.series_sum.shape[0])[series_codes]
            game = np.repeat(gamma_multiplier(rng, variances["game"], len(games)), 2)
            side = gamma_multiplier(rng, variances["score"], len(means))
            counts = rng.poisson(means * series * game * side)
            for look, (design, initial, critical) in enumerate(zip(designs, initials, monitor_cutoffs, strict=True)):
                log_pf, se = estimate(design, counts[:design.matrix.shape[0]], initial)
                lo, hi = log_pf - critical * se, log_pf + critical * se
                different[draw, look] = lo[focal] > 0 or hi[focal] < 0
                outside[draw, look] = lo[focal] > neutral_high or hi[focal] < neutral_low
                neutral[draw, look] = lo[focal] >= neutral_low and hi[focal] <= neutral_high
                miss[draw, look] = np.any((truth < lo) | (truth > hi))
            lo, hi = log_pf - end_cutoffs * se, log_pf + end_cutoffs * se
            end_different[draw] = lo[focal] > 0 or hi[focal] < 0
            end_outside[draw] = lo[focal] > neutral_high or hi[focal] < neutral_low
            end_neutral[draw] = lo[focal] >= neutral_low and hi[focal] <= neutral_high
            end_miss[draw] = np.any((truth < lo) | (truth > hi))

        comparisons = {
            "focal difference from 100": (different, end_different),
            "focal outside 97–103": (outside, end_outside),
            "focal practically neutral": (neutral, end_neutral),
            "any family interval misses the true factor": (miss, end_miss),
        }
        for metric, (monitor, endpoint) in comparisons.items():
            for method, cutoff, events in [("scheduled", day, monitor[:, :look + 1].any(axis=1))
                                           for look, day in enumerate(dates)] + [("season end only", dates[-1], endpoint)]:
                fraction, low, high = summarize_binary(events)
                results.append({"true_focal_factor": true_factor, "metric": metric, "method": method,
                                "through_date": cutoff, "events": int(events.sum()), "replicates": replicates,
                                "fraction": fraction, "mc_95_low": low, "mc_95_high": high})
        print(f"2024 schedule, true focal factor {true_factor}: completed {replicates:,} simulated seasons", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(results)
    results_file = "simulation_shared_shock_stress.csv" if shared_shock_stress else "simulation_operating_characteristics.csv"
    result.to_csv(output / results_file, index=False)
    settings = {"calendar": 2024, "games": len(games), "series": full.series_sum.shape[0], "seed": SEED,
                "replicates_per_scenario": replicates, "source": source.as_posix(), "simulated_park": venue.venue,
                "park_selection": "Median-ranked 2024 season-end series-clustered log standard error.",
                "generator": "2024 fitted Poisson means with park terms removed. Simulate Poisson scores with shared series and game Gamma multipliers and independent score Gamma multipliers. Refit the full mean model at every look.",
                "gamma_multiplier_variances": variances,
                "scope": "The global-null family noncoverage rate equals the rate of any false difference from 100. Monte Carlo intervals quantify sampling error under this fitted generator."}
    if shared_shock_stress:
        settings["shared_shock_stress"] = True
    settings_file = "simulation_shared_shock_settings.json" if shared_shock_stress else "simulation_settings.json"
    (output / settings_file).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_adjusted_open_air_2025"))
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--shared-shock-stress", action="store_true", help="Simulate positive game and series dependence at factors 100 and 120.")
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    run_simulation(args.source, args.output_dir, args.replicates, args.shared_shock_stress)
