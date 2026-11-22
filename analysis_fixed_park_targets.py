"""Test frozen historical park directions once on the full 2024–2026 holdout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binom, t

from adjusted_park_factors import load_open_air_season
from analysis_historical_park_targets import HOLDOUT_SEASONS, PARK_KEYS, REFERENCE_SEASONS
from analysis_open_air import FAMILY_ALPHA, ROOF_CLUBS


def season_rate_model(games, exposure=None, count_column="runs_against"):
    """Fit a common home multiplier with per-season baselines and series clustering."""
    home = games.home_away.eq("Home")
    exposure = np.ones(len(games)) if exposure is None else np.asarray(exposure, dtype=float)
    if not np.isfinite(exposure).all() or (exposure <= 0).any():
        raise ValueError("Expected positive, finite scoring exposures")
    totals_by_side = games.assign(home=home, exposure=exposure).groupby(["season", "home"])[["exposure", count_column]].sum().unstack("home")
    exposures, runs = totals_by_side["exposure"].reindex(columns=[False, True]), totals_by_side[count_column]
    if exposures.isna().any().any() or exposures.le(0).any().any():
        raise ValueError("Each season needs eligible home and road games")
    n_home, n_away = exposures[True], exposures[False]
    home_runs, away_runs = runs[True], runs[False]
    totals = runs.sum(axis=1)
    home_total, away_total = int(home_runs.sum()), int(away_runs.sum())
    if min(home_total, away_total) <= 0:
        raise ValueError("The common rate ratio requires positive counts on both sides")

    # Profile out a separate scoring baseline in each season.
    def fitted_home_share(beta):
        rate = n_home * math.exp(beta)
        return rate / (n_away + rate)

    log_ratio = brentq(lambda beta: float((totals * fitted_home_share(beta)).sum()) - home_total, -30, 30)
    ratio = math.exp(log_ratio)
    share = fitted_home_share(log_ratio)
    rate_away = totals / (n_away + n_home * ratio)
    fitted = exposure * games.season.map(rate_away).to_numpy() * np.where(home, ratio, 1.)
    centered_home = home.astype(float) - games.season.map(share)
    score = centered_home * (games[count_column] - fitted)
    by_series = score.groupby([games.season, games.series_id]).sum()
    information = float((totals * share * (1 - share)).sum())
    n, g = len(games), len(by_series)
    model_size = len(totals) + 1
    correction = g / (g - 1) * (n - 1) / (n - model_size)
    se = math.sqrt(correction * float(by_series.pow(2).sum())) / information
    series_counts = games.assign(home=home).groupby("home")[["season", "series_id"]].apply(lambda x: len(x.drop_duplicates()))
    df = int(series_counts.min() - 1)
    if not np.isfinite(se) or se <= 0 or df < 1:
        raise ValueError("Insufficient variation across game series for the fixed test")
    return log_ratio, se, series_counts, df


def fixed_test(games, direction, family_size):
    home = games.home_away.eq("Home")
    counts = games.assign(home=home).groupby(["season", "home"]).runs_against.agg(["size", "sum"]).unstack("home")
    exposures, runs = counts["size"], counts["sum"]
    if tuple(counts.index) != HOLDOUT_SEASONS:
        raise ValueError("Expected every holdout season")
    log_ratio, se, series_counts, df = season_rate_model(games)
    ratio = math.exp(log_ratio)
    n_home, n_away = exposures[True], exposures[False]
    home_total, away_total = int(runs[True].sum()), int(runs[False].sum())
    totals = runs.sum(axis=1)
    historical_sign = {"higher": 1, "lower": -1}[direction]
    robust_p = t.sf(historical_sign * log_ratio / se, df)
    half_width = t.isf(FAMILY_ALPHA / (2 * family_size), df) * se

    # Conditional Poisson sensitivity test. The null home share is exposure-weighted in each season.
    null_pmf = np.array([1.])
    for total, probability in zip(totals.astype(int), n_home / exposures.sum(axis=1), strict=True):
        null_pmf = np.convolve(null_pmf, binom.pmf(np.arange(total + 1), total, probability))
    tail = null_pmf[home_total:] if historical_sign > 0 else null_pmf[:home_total + 1]
    poisson_p = float(tail.sum())

    return {
        "home_games": int(n_home.sum()), "away_games": int(n_away.sum()),
        "home_opponent_runs": home_total, "away_opponent_runs": away_total,
        "pooled_opponent_park_factor": 100 * (home_total / n_home.sum()) / (away_total / n_away.sum()),
        "season_adjusted_opponent_park_factor": 100 * ratio,
        "season_adjusted_simultaneous_ci_low": 100 * math.exp(log_ratio - half_width),
        "season_adjusted_simultaneous_ci_high": 100 * math.exp(log_ratio + half_width),
        "home_series": int(series_counts[True]), "away_series": int(series_counts[False]),
        "series_clustered_log_se": se, "series_clustered_df": df,
        "series_clustered_p": robust_p, "series_clustered_bonferroni_p": min(1., family_size * robust_p),
        "series_clustered_reject": robust_p <= FAMILY_ALPHA / family_size,
        "conditional_poisson_p": poisson_p, "conditional_poisson_bonferroni_p": min(1., family_size * poisson_p),
        "conditional_poisson_reject": poisson_p <= FAMILY_ALPHA / family_size,
    }


def run_analysis(team_source, game_source, reference_dir, output):
    settings = json.loads((reference_dir / "test_settings.json").read_text(encoding="utf-8"))
    references = pd.read_csv(reference_dir / "historical_references.csv")
    if (settings.get("score_column") != "runs_against" or tuple(settings["reference_seasons"]) != REFERENCE_SEASONS
            or settings["bonferroni_family_size"] != len(references) or references.duplicated(PARK_KEYS).any()
            or not references.alternative_direction.isin(["higher", "lower"]).all()):
        raise ValueError("Expected frozen 2021–2023 opponent-run references")

    raw = pd.read_csv(team_source)
    holdout = raw.loc[raw.season.isin(HOLDOUT_SEASONS) & raw.team.isin(references.team)]
    if (not holdout.roof_type.eq("Open").all() or holdout.is_neutral_site.any()
            or holdout.duplicated(["team", "mlb_game_pk"]).any()):
        raise ValueError("Expected unique club records at eligible open-air games")
    game_clusters = pd.concat([load_open_air_season(game_source, season) for season in HOLDOUT_SEASONS], ignore_index=True)
    verified_scores = game_clusters[["mlb_game_pk", "series_id", "home_team", "away_team", "home_score", "away_score"]]
    holdout = holdout.merge(verified_scores, on="mlb_game_pk", how="left", validate="many_to_one")
    home = holdout.home_away.eq("Home")
    if (holdout.series_id.isna().any()
            or not np.array_equal(holdout.team, np.where(home, holdout.home_team, holdout.away_team))
            or not np.array_equal(holdout.runs_against, np.where(home, holdout.away_score, holdout.home_score))):
        raise ValueError("Opponent scores or game series did not match the game-level source")

    rows = []
    for r in references.itertuples(index=False):
        park = holdout.loc[holdout.team.eq(r.team) & (holdout.home_away.eq("Away") | holdout.venue_id.eq(r.venue_id))]
        results = fixed_test(park, r.alternative_direction, len(references))
        rows.append({"team": r.team, "venue_id": r.venue_id, "venue": r.venue,
                     "reference_home_road_factor": r.reference_home_road_factor,
                     "alternative_direction": r.alternative_direction, **results})
    result = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "fixed_holdout_results.csv", index=False)
    metadata = {
        "reference_seasons": REFERENCE_SEASONS, "holdout_seasons": HOLDOUT_SEASONS,
        "holdout_last_game_date": holdout.date.max(), "frozen_reference_dir": reference_dir.as_posix(),
        "team_game_source": team_source.as_posix(), "game_source": game_source.as_posix(),
        "score_column": "runs_against", "excluded_regularly_roofed_clubs": sorted(ROOF_CLUBS),
        "family_alpha": FAMILY_ALPHA, "family_size": len(references),
        "test": "Test once after the holdout. One-sided direction fixed by the historical factor. Null park factor 100.",
        "primary": "Poisson log-mean with a common home effect and separate season intercepts. Series-clustered sandwich standard errors with CR1 correction and t degrees of freedom of min(home series, road series) minus one. Bonferroni across the selected parks.",
        "sensitivity": "Exact tail of summed season-specific binomials under independent Poisson scores. Condition on each season's combined runs, with null home share equal to the home fraction of games.",
    }
    (output / "test_settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-source", type=Path, default=Path("data_2021_present/open_air_team_games.csv"))
    parser.add_argument("--game-source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--reference-dir", type=Path, default=Path("output_historical_park_targets_2024_2026_top_5_opponent_runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_fixed_park_targets_2024_2026_top_5_opponent_runs"))
    args = parser.parse_args()
    results = run_analysis(args.team_source, args.game_source, args.reference_dir, args.output_dir)
    columns = ["venue", "season_adjusted_opponent_park_factor", "series_clustered_bonferroni_p", "conditional_poisson_bonferroni_p"]
    print(results[columns].to_string(index=False))
