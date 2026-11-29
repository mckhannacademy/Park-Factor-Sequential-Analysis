"""Compare park scoring monitors using forecasts frozen before each series."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import xlogy

from adjusted_park_factors import TEST_CLUBS, fit_poisson_mean, load_open_air_season
from analysis_open_air import FAMILY_ALPHA
from analysis_park_case_studies import athletics_home_road, athletics_rates, camden_handedness, plot_case_studies
from analysis_stadium_changes import HORIZON, METRICS, RATE_RATIOS, detector_paths, first_alarm
from analysis_statcast_park_targets import load_turns
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


YEARS = tuple(range(2022, 2027))
FORECASTS = ("frozen", "prior_league")
CASE_TEAMS = ("BAL", "KCR", "ATH")
METHODS = ("pooled_start", "season_restart", "series_restart", "final_only")
FEATURES = ["batter_team", "pitcher_team", "venue_id", "month", "season"]
WINDOW_DAYS = 28
ANCHOR_GAMES = 20
SEED = 20261125


def load_games(source, cache):
    schedules = {year: load_open_air_season(source, year) for year in YEARS}
    turns = pd.concat([load_turns(cache, games, year) for year, games in schedules.items()], ignore_index=True)
    schedule = pd.concat(schedules.values(), ignore_index=True)
    keys = ["season", "series_id", "home_team", "away_team", "venue_id"]
    schedule["opener"] = schedule.groupby(keys).original_game_date.transform("min")
    schedule["series_complete"] = schedule.groupby(keys).date.transform("max")
    sides = pd.concat([
        schedule.assign(is_home_batter=True, batter_team=schedule.home_team,
                        pitcher_team=schedule.away_team, runs=schedule.home_score),
        schedule.assign(is_home_batter=False, batter_team=schedule.away_team,
                        pitcher_team=schedule.home_team, runs=schedule.away_score),
    ], ignore_index=True)
    turn_keys = ["mlb_game_pk", "is_home_batter"]
    turns["home_run"] = turns.events.eq("home_run").fillna(False)
    verified = turns.groupby(turn_keys).agg(home_runs=("home_run", "sum"), statcast_runs=("runs", "sum"))
    sides = sides.join(verified, on=turn_keys, validate="one_to_one")
    filled = sides.statcast_runs.notna()
    if not sides.loc[filled, "runs"].eq(sides.loc[filled, "statcast_runs"]).all():
        raise ValueError("Statcast game scores disagree with the schedule")
    if not sides.groupby("mlb_game_pk").home_runs.count().isin([0, 2]).all():
        raise ValueError("Expected both batting sides in every verified game")
    sides["month"] = sides.opener.dt.month
    return sides, turns


def design(sides, levels):
    categories = {name: pd.Categorical(sides[name], categories=levels[name]) for name in FEATURES}
    indicators = pd.get_dummies(pd.DataFrame(categories), drop_first=True, dtype=float)
    return csr_matrix(np.column_stack([np.ones(len(sides)), sides.is_home_batter, indicators]))


def prior_league_adjustment(games, metric):
    """Use other venues' scores final before the calendar day of the opener."""
    n = len(games)
    ratios = np.ones(n)
    latest = np.full(n, np.datetime64("NaT", "ns"))
    counts = np.zeros(n, dtype=int)
    anchor = ANCHOR_GAMES * games.historical_count_per_game.iloc[0]
    dates = games.opener.to_numpy()
    for venue_id, indices in games.groupby("venue_id").indices.items():
        prior = games.loc[games.venue_id.ne(venue_id) & games.usual_venue & games[metric].notna()].sort_values("date")
        if prior.empty:
            continue
        prior_dates = prior.date.to_numpy()
        start = np.searchsorted(prior_dates, dates[indices] - np.timedelta64(WINDOW_DAYS, "D"))
        stop = np.searchsorted(prior_dates, dates[indices])
        cumulative_observed = np.r_[0., prior[metric].cumsum()]
        cumulative_expected = np.r_[0., prior.frozen.cumsum()]
        ratios[indices] = ((anchor + cumulative_observed[stop] - cumulative_observed[start])
                           / (anchor + cumulative_expected[stop] - cumulative_expected[start]))
        counts[indices] = stop - start
        used = stop > start
        latest[indices[used]] = prior_dates[stop[used] - 1]
    return ratios, latest, counts


def forecast_year(sides, metric, year, last_train_year):
    past = sides.loc[sides.season.le(last_train_year) & sides[metric].notna()]
    levels = {name: sorted(past[name].unique()) for name in FEATURES}
    beta, _, _ = fit_poisson_mean(design(past, levels), past[metric].to_numpy())
    games = sides.loc[sides.season.eq(year)].copy()
    usual = past.loc[past.season.eq(last_train_year) & past.home_team.isin(TEST_CLUBS)]
    usual = usual.groupby(["home_team", "venue_id"]).mlb_game_pk.nunique().groupby(level=0).idxmax()
    home_venues = {team: pair[1] for team, pair in usual.items()}
    games["usual_venue"] = games.venue_id.eq(games.home_team.map(home_venues))
    # Specifically compare Sacramento to the old Oakland scoring environment.
    sutter = games.home_team.eq("ATH") & games.venue_id.eq(2529)
    games["reference_venue_id"] = games.venue_id.mask(sutter, 10)
    predictors = games.assign(season=last_train_year, venue_id=games.reference_venue_id)
    games["frozen"] = np.exp(design(predictors, levels) @ beta)
    games.loc[~games.reference_venue_id.isin(levels["venue_id"]), "frozen"] = np.nan
    keys = ["season", "series_id", "opener", "series_complete", "date", "venue_id",
            "venue", "home_team", "away_team", "usual_venue", "reference_venue_id"]
    combined = games.groupby(["mlb_game_pk", *keys], as_index=False).agg(
        observed=(metric, lambda count: count.sum(min_count=2)),
        frozen=("frozen", lambda mean: mean.sum(min_count=2)),
    )
    combined["historical_count_per_game"] = 2 * past[metric].mean()
    adjustment, latest, prior_games = prior_league_adjustment(combined, "observed")
    combined["prior_league"] = combined.frozen * adjustment
    combined["league_multiplier"] = adjustment
    combined["latest_league_final"] = latest
    combined["prior_league_games"] = prior_games
    combined["train_through_year"] = last_train_year
    combined["included"] = combined.observed.notna() & combined.frozen.notna()
    return combined


def completed_series(games):
    group_keys = ["season", "series_id", "opener", "series_complete", "venue_id", "venue", "home_team",
                  "away_team", "usual_venue", "reference_venue_id", "train_through_year"]
    all_series = games.groupby(group_keys).mlb_game_pk.size().rename("scheduled_games")
    series = games.loc[games.included].groupby(group_keys).agg(
        verified_games=("mlb_game_pk", "size"), observed=("observed", "sum"),
        frozen=("frozen", "sum"), prior_league=("prior_league", "sum"),
        league_multiplier=("league_multiplier", "first"), latest_league_final=("latest_league_final", "max"),
        prior_league_games=("prior_league_games", "first"),
    ).join(all_series).reset_index()
    return series.sort_values(["series_complete", "opener", "series_id"])


def estimate_dispersion(series, baseline):
    means = series[baseline]
    return max(0., float(np.sum((series.observed - means)**2 - means) / np.sum(means**2)))


def monitor_paths(counts, means, seasons, dispersion, family_size, horizon=HORIZON):
    sr, pooled = detector_paths(counts, means, dispersion)
    season_paths = []
    for year in np.unique(seasons):
        mask = seasons == year
        _, one_season = detector_paths(counts[..., mask], means[mask], dispersion)
        season_paths.append(one_season)
    restart = np.concatenate(season_paths, axis=-1)
    final = np.full_like(sr, -np.inf)
    final[..., -1] = sr[..., -1]
    threshold = family_size / FAMILY_ALPHA
    paths = (pooled, restart, sr, final)
    boundaries = (threshold, threshold * len(season_paths), threshold * horizon, threshold * horizon)
    return paths, boundaries


def summarize_replay(series, dispersions, family_size, horizon):
    summaries, paths = [], []
    for team, group in series.groupby("home_team"):
        if len(group) > horizon:
            raise ValueError("Replay has more completed series than the declared horizon")
        years = group.season.to_numpy()
        for baseline, dispersion in dispersions.items():
            scores, boundaries = monitor_paths(group.observed.to_numpy(), group[baseline].to_numpy(),
                                               years, dispersion, family_size, horizon)
            for method, score, boundary in zip(METHODS, scores, boundaries, strict=True):
                crossing = first_alarm(score, boundary).item()
                alarm = group.iloc[crossing] if crossing < len(group) else None
                summaries.append({
                    "team": team, "venue": group.venue.iloc[-1], "baseline": baseline, "method": method,
                    "threshold": boundary, "peak_statistic": np.exp(score.max()),
                    "first_alarm_date": alarm.series_complete if alarm is not None else pd.NaT,
                    "series_at_alarm": crossing + 1 if alarm is not None else None,
                    "verified_games_at_alarm": group.verified_games.iloc[:crossing + 1].sum() if alarm is not None else None,
                    "monitored_series": len(group),
                })
                if team in CASE_TEAMS:
                    paths.append(group.assign(baseline=baseline, method=method, boundary=boundary,
                                              log_statistic=np.where(np.isfinite(score), score, np.nan),
                                              series_number=np.arange(1, len(group) + 1)))
    return pd.DataFrame(summaries), pd.concat(paths)


def simulate_comparisons(series, dispersion, family_size, replicates, rng):
    results = []
    for team, group in series.loc[series.home_team.isin(CASE_TEAMS)].groupby("home_team"):
        means = group.prior_league.to_numpy()
        seasons = group.season.to_numpy()
        for year, within_season in ((2025, 1), (2025, 13), (2026, 1), (2026, 13)):
            onset = np.flatnonzero(seasons == year)[within_season - 1]
            for ratio in (.8, 1., 1.2, 1.4):
                true_means = means.copy()
                true_means[onset:] *= ratio
                shocks = gamma_multiplier(rng, dispersion, (replicates, len(means)))
                counts = rng.poisson(true_means * shocks)
                scores, limits = monitor_paths(counts, means, seasons, dispersion, family_size)
                for method, score, limit in zip(METHODS, scores, limits, strict=True):
                    first = first_alarm(score, limit)
                    detected = (first >= onset) & (first < len(means))
                    rate, low, high = summarize_binary(detected)
                    results.append({
                        "team": team, "onset_season": year, "onset_home_series": within_season,
                        "true_rate_ratio": ratio, "method": method,
                        "replicates": replicates, "detection_rate": rate, "mc_ci_low": low, "mc_ci_high": high,
                        "early_alarm_rate": np.mean(first < onset),
                        "median_delay_series": np.median(first[detected] - onset + 1) if detected.any() else np.nan,
                    })
    return pd.DataFrame(results)


def validation_summary(series, alarms, dispersions):
    rows = []
    for baseline, dispersion in dispersions.items():
        mean = series[baseline]
        ratio = series.groupby("home_team")["observed"].sum() / series.groupby("home_team")[baseline].sum()
        rows.append({"baseline": baseline, "series": len(series), "games": series.verified_games.sum(),
                     "observed_over_expected": series.observed.sum() / mean.sum(),
                     "poisson_deviance_per_series": (2 * (xlogy(series.observed, series.observed / mean)
                                                         - series.observed + mean)).mean(),
                     "standardized_squared_error": (((series.observed - mean)**2) / (mean + dispersion * mean**2)).mean(),
                     "observed_park_ratio_min": ratio.min(), "observed_park_ratio_max": ratio.max(),
                     **alarms.loc[alarms.baseline.eq(baseline)].groupby("method").first_alarm_date.count().to_dict()})
    return pd.DataFrame(rows)


def run_replay(source, cache, output, replicates):
    sides, turns = load_games(source, cache)
    rng = np.random.default_rng(SEED)
    tables = {name: [] for name in ("forecast_audit", "validation_2024", "alarms_2024", "alarms_2025_2026",
                                   "case_paths", "case_season_forecasts", "matched_simulations")}
    settings = {"seed": SEED, "rate_ratios": RATE_RATIOS.tolist(), "replicates": replicates,
                "league_window_days": WINDOW_DAYS, "league_prior_games": ANCHOR_GAMES,
                "family_alpha": FAMILY_ALPHA, "series_horizon_2024": 32, "series_horizon_2025_2026": HORIZON,
                "reference_years_2025_2026": [2022, 2023, 2024], "heldout_forecast_check": 2024,
                "forecast_features": FEATURES + ["is_home_batter"],
                "forecast_unit": "Both clubs' expected scores per scheduled game frozen at the series opener.",
                "league_adjustment": "Score-to-forecast ratio from earlier finalized games at other historical home venues in the same season.",
                "reference_venue_for_sutter": 10, "las_vegas_venue_id": 5355,
                "simulations": "Common simulated scores across methods with forecasts and Gamma-Poisson dispersion held fixed.",
                "dispersion": {}}
    family_size = len(TEST_CLUBS) * len(METRICS)
    settings["family_streams_per_method_and_forecast"] = family_size
    for metric in METRICS:
        games = pd.concat([forecast_year(sides, metric, year, min(year - 1, 2024)) for year in range(2023, 2027)],
                          ignore_index=True)
        if not games.latest_league_final.dropna().lt(games.loc[games.latest_league_final.notna(), "opener"]).all():
            raise ValueError("A league adjustment used scores unavailable at the opener")
        series = completed_series(games)
        continuing = series.loc[series.usual_venue]
        calibration = continuing.loc[continuing.season.eq(2023)]
        validation = continuing.loc[continuing.season.eq(2024)]
        replay = series.loc[series.season.ge(2025) & (series.usual_venue | series.venue_id.eq(2529))]
        early_disp = {base: estimate_dispersion(calibration, base) for base in FORECASTS}
        replay_disp = {base: estimate_dispersion(pd.concat([calibration, validation]), base) for base in FORECASTS}
        settings["dispersion"][metric] = {"validation_2024": early_disp, "replay_2025_2026": replay_disp}
        validation_alarms, _ = summarize_replay(validation, early_disp, family_size, 32)
        alarms, paths = summarize_replay(replay, replay_disp, family_size, HORIZON)
        season_forecasts = replay.loc[replay.home_team.isin(CASE_TEAMS)].groupby(
            ["home_team", "venue", "reference_venue_id", "season"], as_index=False,
        ).agg(series=("series_id", "size"), games=("verified_games", "sum"),
              observed=("observed", "sum"), frozen=("frozen", "sum"), prior_league=("prior_league", "sum"))
        season_forecasts["pct_of_prior_league_forecast"] = 100 * season_forecasts.observed / season_forecasts.prior_league
        for name, frame in (
            ("forecast_audit", series), ("validation_2024", validation_summary(validation, validation_alarms, early_disp)),
            ("alarms_2024", validation_alarms), ("alarms_2025_2026", alarms), ("case_paths", paths),
            ("case_season_forecasts", season_forecasts),
            ("matched_simulations", simulate_comparisons(replay, replay_disp["prior_league"], family_size, replicates, rng)),
        ):
            tables[name].append(frame.assign(metric=metric))
    output.mkdir(parents=True, exist_ok=True)
    for name, pieces in tables.items():
        pd.concat(pieces, ignore_index=True).to_csv(output / f"{name}.csv", index=False)
    camden = camden_handedness(sides, turns, replicates, rng)
    athletics = athletics_rates(sides)
    camden.to_csv(output / "camden_handedness.csv", index=False)
    athletics.to_csv(output / "athletics_location_rates.csv", index=False)
    athletics_home_road(sides, replicates, rng).to_csv(output / "athletics_home_road_contrasts.csv", index=False)
    plot_case_studies(pd.concat(tables["case_paths"]), output / "chronological_cases.png")
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return pd.concat(tables["alarms_2025_2026"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".venv/statcast_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_chronological_park_replay"))
    parser.add_argument("--replicates", type=int, default=2_000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    results = run_replay(args.source, args.cache, args.output_dir, args.replicates)
    print(results.loc[results.baseline.eq("prior_league") & results.team.isin(CASE_TEAMS)].to_string(index=False))
