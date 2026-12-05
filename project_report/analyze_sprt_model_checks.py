"""Run the observed split diagnostic, size-matched power, and player benchmark.

Run from the repository root:
    .venv/Scripts/python.exe -m project_report.analyze_sprt_model_checks
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, t

from analysis_fixed_park_targets import season_rate_model
from analysis_monitor_calibration import matched_log_cutoffs
from project_report.analyze_park_factor_sprt import (
    ALPHA, BETA, METHODS, POWER_REPLICATES, draw_counts, first_true, log_likelihood_ratios, rate,
)


REPORT = Path("project_report")
PAIRS = Path("output_2025_exploratory/pair_paths.csv")
PLAYER_ANALYSIS = Path("output_statcast_park_targets_2024_2026")
SEED = 2026120217
SPLIT_REPLICATES = 20_000
CALIBRATION_REPLICATES = 20_000


def check_observed_splits(pairs, rng):
    """Condition on pair totals and the club's aggregate home count."""
    rows = []
    clubs = pairs.team.nunique()
    for team, group in pairs.groupby("team", sort=True):
        totals = group.home_pair_runs + group.away_pair_runs
        nonempty = totals.gt(0)
        totals = totals[nonempty].to_numpy(dtype=np.int64)
        home = group.loc[nonempty, "home_pair_runs"].to_numpy(dtype=np.int64)
        share = home.sum() / totals.sum()
        expected = totals * share
        variance = expected * (1 - share)
        observed = np.sum((home - expected)**2 / variance)
        # Under independent binomial splits with a common q, conditional allocations
        # are multivariate hypergeometric and do not depend on q.
        sampled = rng.multivariate_hypergeometric(totals, int(home.sum()), size=SPLIT_REPLICATES)
        statistics = np.sum((sampled - expected)**2 / variance, axis=1)
        exceedances = int(np.count_nonzero(statistics >= observed - 1e-12))
        p_value = (1 + exceedances) / (1 + SPLIT_REPLICATES)
        rows.append({
            "team": team, "nonempty_pairs": len(home), "fitted_home_share": share,
            "pearson_dispersion": observed / (len(home) - 1),
            "conditional_p": p_value, "conditional_bonferroni_p": min(1., clubs * p_value),
        })
    return pd.DataFrame(rows)


def max_log_evidence(home, road):
    """Peak eligible evidence for each policy, in the order of METHODS."""
    path = log_likelihood_ratios(home, road)
    lower = first_true(path <= np.log(BETA), axis=-2)
    eligible = np.arange(path.shape[-2])[:, None] < lower[..., None, :]
    sprt = np.max(path, axis=(-2, -1), where=eligible, initial=-np.inf)
    upper_only = path.max(axis=(-2, -1))
    home_total, road_total = home.sum(axis=-1), road.sum(axis=-1)
    endpoint = -np.minimum(
        0., np.log(2) + binom.logcdf(np.minimum(home_total, road_total), home_total + road_total, .5)
    )
    return np.stack([sprt, upper_only, endpoint])


def family_evidence(lengths, rng):
    maxima = np.full((len(METHODS), CALIBRATION_REPLICATES), -np.inf)
    for length in lengths:
        scores = draw_counts(rng, (CALIBRATION_REPLICATES, length), 1., "Poisson")
        np.maximum(maxima, max_log_evidence(*scores), out=maxima)
    return maxima


def compare_matched_power(lengths, calibration_rng, validation_rng, power_rng):
    cutoffs = matched_log_cutoffs(family_evidence(lengths, calibration_rng))
    heldout_crossings = family_evidence(lengths, validation_rng) >= cutoffs[:, None]
    null_rates = {method: rate(events) for method, events in zip(METHODS, heldout_crossings, strict=True)}
    power = []
    for ratio in (1.10, 1.20, 1.30):
        counts = draw_counts(power_rng, (POWER_REPLICATES, 81), ratio, "Poisson")
        hits = max_log_evidence(*counts) >= cutoffs[:, None]
        difference = hits[2].astype(float) - hits[0].astype(float)
        margin = 1.96 * difference.std(ddof=1) / np.sqrt(POWER_REPLICATES)
        estimate = difference.mean()
        power.append({
            "rate_ratio": ratio,
            "power": {method: rate(events) for method, events in zip(METHODS, hits, strict=True)},
            "paired_end_only_minus_sprt": {"estimate": estimate, "low": estimate - margin,
                                           "high": estimate + margin},
        })
    return {
        "cutoffs": {"sprt_likelihood_ratio": np.exp(cutoffs[0]), "upper_only_likelihood_ratio": np.exp(cutoffs[1]),
                    "end_only_p": np.exp(-cutoffs[2])},
        "holdout_family_rates": null_rates,
        "power": power,
    }


def player_adjusted_benchmark():
    """Compare player-adjusted and raw opponent scoring on identical 2025 games."""
    games = pd.read_csv(PLAYER_ANALYSIS / "focal_game_expectations.csv")
    games = games.loc[games.season.eq(2025)]
    references = pd.read_csv(PLAYER_ANALYSIS / "historical_adjusted_references.csv").head(5)
    if set(games.team) != set(references.team):
        raise ValueError("Expected the five parks selected using their 2021--2023 player-adjusted factors")
    summary = []
    for reference in references.itertuples(index=False):
        club = games.loc[games.team.eq(reference.team)]
        home = club.home_away.eq("Home")
        if set(club.loc[home, "venue_id"]) != {reference.venue_id}:
            raise ValueError(f"Unexpected venue for the home games of {reference.team}")
        raw = club.groupby("home_away").runs_against.mean()
        beta, se, _, df = season_rate_model(club, club.expected_opponent_runs)
        half_width = t.isf(ALPHA / (2 * len(references)), df) * se
        summary.append({
            "team": reference.team, "venue": reference.venue,
            "raw_opponent_runs_factor": 100 * raw["Home"] / raw["Away"],
            "player_adjusted_factor": 100 * np.exp(beta),
            "adjusted_ci_low": 100 * np.exp(beta - half_width),
            "adjusted_ci_high": 100 * np.exp(beta + half_width),
            "home_games": int(home.sum()), "road_games": int((~home).sum()),
        })
    return pd.DataFrame(summary)


def main():
    pairs = pd.read_csv(PAIRS)
    split_seed, calibration_seed, validation_seed, power_seed = np.random.SeedSequence(SEED).spawn(4)
    diagnostic = check_observed_splits(pairs, np.random.default_rng(split_seed))
    player = player_adjusted_benchmark()
    matched = compare_matched_power(pairs.groupby("team").size(), np.random.default_rng(calibration_seed),
                                    np.random.default_rng(validation_seed), np.random.default_rng(power_seed))
    result = {
        "seed": SEED,
        "split_replicates_per_club": SPLIT_REPLICATES,
        "calibration_and_evaluation_families_each": CALIBRATION_REPLICATES,
        "power_replicates_per_ratio": POWER_REPLICATES,
        "observed_split_diagnostic": diagnostic.to_dict("records"),
        "matched_poisson_comparison": matched,
        "player_adjusted_benchmark": player.to_dict("records"),
    }
    (REPORT / "sprt_model_check_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(diagnostic.pearson_dispersion.describe().to_string())
    print("Adjusted split checks rejected:", int(diagnostic.conditional_bonferroni_p.le(ALPHA).sum()))
    print(player.to_string(index=False))
    print(json.dumps(matched, indent=2))


if __name__ == "__main__":
    main()

