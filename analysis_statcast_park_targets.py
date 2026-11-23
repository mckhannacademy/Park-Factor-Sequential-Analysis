"""Replay player-adjusted opponent park factors using public Statcast batting turns."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.stats import false_discovery_control, t

from adjusted_park_factors import load_open_air_season
from analysis_fixed_park_targets import season_rate_model
from analysis_historical_park_targets import HOLDOUT_SEASONS, PARK_KEYS, REFERENCE_SEASONS
from analysis_open_air import FAMILY_ALPHA, ROOF_CLUBS


PARK_COUNT = 5
LOOK_DATES = {
    2024: ("2024-06-30", "2024-08-31", "2024-09-30"),
    2025: ("2025-06-30", "2025-08-31", "2025-09-28"),
    2026: ("2026-06-30", "2026-08-31", "2026-09-27"),
}
RIDGE = {"batter": 25., "pitcher": 25., "hand_matchup": 1., "venue_id": 1., "season": 1.}
NEUTRAL_FEATURES = ("batter", "pitcher", "hand_matchup")


@dataclass
class PlayerModel:
    levels: dict
    coefficients: np.ndarray | None = None

    def design(self, turns, active_features):
        n = len(turns)
        rows = np.arange(n)
        home = np.flatnonzero(turns.is_home_batter.to_numpy())
        row_arrays, column_arrays = [rows, home], [np.zeros(n, dtype=int), np.ones(len(home), dtype=int)]
        offset = 2
        for name, levels in self.levels.items():
            if name in active_features:
                code = levels.get_indexer(turns[name])
                present = code >= 0
                row_arrays.append(rows[present])
                column_arrays.append(offset + code[present])
            offset += len(levels)
        row_index, column_index = np.concatenate(row_arrays), np.concatenate(column_arrays)
        return csr_matrix((np.ones(len(row_index)), (row_index, column_index)), shape=(n, offset))


def turn_outcomes(turns, metric):
    if metric == "runs":
        return turns.runs
    if metric == "home_runs":
        return turns.events.eq("home_run").fillna(False)
    raise ValueError(f"Unknown scoring metric: {metric}")


def fit_players(turns, metric="runs"):
    model = PlayerModel({name: pd.Index(turns[name].unique()).sort_values() for name in RIDGE})
    design = model.design(turns, RIDGE)
    response = turn_outcomes(turns, metric).to_numpy(dtype=float)
    penalties = np.concatenate(([0., 1.], *[np.full(len(levels), RIDGE[name]) for name, levels in model.levels.items()]))
    scale = 1 / np.sqrt(np.asarray(design.sum(axis=0)).ravel() * response.mean() + penalties)

    def objective(transformed):
        beta = transformed * scale
        linear = design @ beta
        mean = np.exp(linear)
        loss = mean.sum() - response @ linear + .5 * np.dot(penalties * beta, beta)
        gradient = (design.T @ (mean - response) + penalties * beta) * scale
        return loss, gradient

    initial = np.zeros(design.shape[1])
    initial[0] = math.log(response.mean()) / scale[0]
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-6})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError(f"Historical player model failed to converge: {fitted.message}")
    model.coefficients = fitted.x * scale
    return model, {"turns": len(turns), metric: int(response.sum()), "iterations": int(fitted.nit),
                   "max_scaled_gradient": float(np.max(np.abs(fitted.jac))),
                   "player_counts": {name: len(model.levels[name]) for name in ("batter", "pitcher")}}


def load_turns(cache, games, year):
    turns = pd.read_parquet(cache / "prepared" / f"turns_{year}.parquet")
    turns = turns.merge(games[["mlb_game_pk", "venue_id", "season"]], left_on="game_pk", right_on="mlb_game_pk",
                        how="inner", validate="many_to_one")
    turns["hand_matchup"] = turns.stand.fillna("U") + "/" + turns.p_throws.fillna("U")
    return turns


def game_expectations(turns, model, metric="runs"):
    expectation = np.exp(model.design(turns, NEUTRAL_FEATURES) @ model.coefficients)
    turns = turns.assign(expected=expectation, outcome=turn_outcomes(turns, metric),
                         unseen_batter=~turns.batter.isin(model.levels["batter"]),
                         unseen_pitcher=~turns.pitcher.isin(model.levels["pitcher"]))
    totals = turns.groupby(["mlb_game_pk", "is_home_batter"]).agg(
        expected_opponent_count=("expected", "sum"), statcast_runs=("runs", "sum"), observed_count=("outcome", "sum"),
        opponent_turns=("runs", "size"), unseen_batter_turns=("unseen_batter", "sum"), unseen_pitcher_turns=("unseen_pitcher", "sum"),
    )
    totals = totals.rename(columns={"expected_opponent_count": f"expected_opponent_{metric}"})
    if metric == "home_runs":
        totals = totals.rename(columns={"observed_count": "home_runs_against"})
    else:
        totals = totals.drop(columns="observed_count")
    return totals.reset_index()


def club_games(team_source, schedules, expectations):
    raw = pd.read_csv(team_source, parse_dates=["date"])
    raw = raw.loc[~raw.team.isin(ROOF_CLUBS)].copy()
    raw["is_home_batter"] = raw.home_away.eq("Away")
    raw = raw.merge(schedules[["mlb_game_pk", "series_id"]], on="mlb_game_pk", how="left", validate="many_to_one")
    keys = ["mlb_game_pk", "is_home_batter"]
    games = raw.merge(expectations, on=keys, how="inner", validate="one_to_one")
    if games.series_id.isna().any() or not games.runs_against.eq(games.statcast_runs).all():
        raise ValueError("Opponent scoring or series did not match the team-game source")
    coverage = raw.groupby(["season", "team", "home_away"]).size().rename("scheduled_games").to_frame()
    coverage["verified_games"] = games.groupby(["season", "team", "home_away"]).size()
    coverage["verified_games"] = coverage.verified_games.fillna(0).astype(int)
    return games, coverage.reset_index()


def select_references(historical, metric="runs"):
    selected = []
    for team, club in historical.groupby("team"):
        road = club.loc[club.home_away.eq("Away")]
        for venue_id, home in club.loc[club.home_away.eq("Home")].groupby("venue_id"):
            if set(home.season) != set(REFERENCE_SEASONS) or set(road.season) != set(REFERENCE_SEASONS):
                continue
            pool = pd.concat([home, road])
            beta, _, _, _ = season_rate_model(pool, pool[f"expected_opponent_{metric}"], f"{metric}_against")
            factor = 100 * math.exp(beta)
            selected.append({"team": team, "venue_id": venue_id, "venue": home.iloc[-1].venue,
                             "reference_adjusted_factor": factor, "reference_distance_from_100": abs(factor - 100),
                             "reference_home_games": len(home), "reference_road_games": len(road),
                             "alternative_direction": "higher" if factor > 100 else "lower"})
    return pd.DataFrame(selected).sort_values(["reference_distance_from_100", *PARK_KEYS], ascending=[False, True, True])


def bh_monitoring_p_values(p_values):
    """Adjust repeated looks within each park, then apply BH across parks."""
    within_park = np.minimum(1., p_values.shape[1] * np.minimum.accumulate(p_values, axis=1))
    return within_park, false_discovery_control(within_park, axis=0, method="bh")


def monitor(holdout, references, metric="runs", multiplicity="bonferroni"):
    dates = [date for year in HOLDOUT_SEASONS for date in LOOK_DATES[year]]
    tests = len(references) * len(dates)
    count_column, expected_column = f"{metric}_against", f"expected_opponent_{metric}"
    rows = []
    for ref in references.itertuples(index=False):
        club = holdout.loc[holdout.team.eq(ref.team) & (holdout.home_away.eq("Away") | holdout.venue_id.eq(ref.venue_id))]
        active_years = set(club.loc[club.home_away.eq("Home"), "season"])
        club = club.loc[club.season.isin(active_years)]
        sign = 1 if ref.alternative_direction == "higher" else -1
        for cutoff in dates:
            if int(cutoff[:4]) not in active_years:
                continue
            through = club.loc[club.date.le(cutoff)]
            beta, se, groups, df = season_rate_model(through, through[expected_column], count_column)
            home = through.home_away.eq("Home")
            p = t.sf(sign * beta / se, df)
            row = {"team": ref.team, "venue_id": ref.venue_id, "venue": ref.venue, "look_date": cutoff,
                         "reference_adjusted_factor": ref.reference_adjusted_factor, "alternative_direction": ref.alternative_direction,
                         "adjusted_park_factor": 100 * math.exp(beta), "verified_home_games": int(home.sum()),
                         "verified_road_games": int((~home).sum()), f"home_opponent_{metric}": int(through.loc[home, count_column].sum()),
                         f"road_opponent_{metric}": int(through.loc[~home, count_column].sum()),
                         f"home_expected_opponent_{metric}": float(through.loc[home, expected_column].sum()),
                         f"road_expected_opponent_{metric}": float(through.loc[~home, expected_column].sum()),
                   "home_series": int(groups[True]), "road_series": int(groups[False]), "clustered_log_se": se,
                   "one_sided_p": p}
            if multiplicity == "bonferroni":
                bound = 100 * math.exp(beta - sign * t.isf(FAMILY_ALPHA / tests, df) * se)
                row.update(monitoring_bonferroni_p=min(1., tests * p), monitoring_directional_bound=bound,
                           detectable_at_look=p <= FAMILY_ALPHA / tests)
            rows.append(row)
    looks = pd.DataFrame(rows)
    if multiplicity == "bh":
        index = pd.MultiIndex.from_tuples([(*key, day) for key in references[PARK_KEYS].itertuples(index=False, name=None)
                                            for day in dates], names=[*PARK_KEYS, "look_date"])
        grid = looks.assign(last_fit_date=looks.look_date).set_index([*PARK_KEYS, "look_date"]).reindex(index)
        p_values = grid.one_sided_p.fillna(1.).to_numpy().reshape(len(references), len(dates))
        within_park, adjusted = bh_monitoring_p_values(p_values)
        looks = grid.groupby(level=PARK_KEYS, sort=False).ffill().reset_index()
        looks["within_park_look_adjusted_p"] = within_park.ravel()
        looks["monitoring_bh_p"] = adjusted.ravel()
        looks["detectable_at_look"] = looks.monitoring_bh_p.le(FAMILY_ALPHA)
    first = looks.loc[looks.detectable_at_look].drop_duplicates(PARK_KEYS).set_index(PARK_KEYS)
    first = first[["look_date", "adjusted_park_factor", "verified_home_games", "verified_road_games", f"monitoring_{multiplicity}_p"]]
    final = looks.drop_duplicates(PARK_KEYS, keep="last").copy()
    if multiplicity == "bh":
        final["fixed_endpoint_bh_p"] = false_discovery_control(final.one_sided_p.fillna(1.).to_numpy(), method="bh")
    else:
        final["fixed_endpoint_bonferroni_p"] = (len(references) * final.one_sided_p).clip(upper=1)
    final = final.join(first.add_prefix("first_detected_"), on=PARK_KEYS)
    return looks, final


def run_analysis(team_source, game_source, cache, output, metric="runs", multiplicity="bonferroni"):
    years = REFERENCE_SEASONS + HOLDOUT_SEASONS
    schedules = {year: load_open_air_season(game_source, year) for year in years}
    turns = {year: load_turns(cache, schedules[year], year) for year in years}
    model, fit = fit_players(pd.concat([turns[year] for year in REFERENCE_SEASONS], ignore_index=True), metric)
    print(f"Fitted historical player baseline on {fit['turns']:,} batting turns", flush=True)
    expected = pd.concat([game_expectations(turns[year], model, metric) for year in years], ignore_index=True)
    games, coverage = club_games(team_source, pd.concat(schedules.values(), ignore_index=True), expected)
    historical = games.loc[games.season.isin(REFERENCE_SEASONS)]
    holdout = games.loc[games.season.isin(HOLDOUT_SEASONS)]
    if historical.date.max() >= holdout.date.min():
        raise ValueError("Reference scores must precede the holdout")
    references = select_references(historical, metric)
    if len(references) < PARK_COUNT:
        raise ValueError("Insufficient verified historical parks to select five references")
    selected = references.head(PARK_COUNT)
    looks, final = monitor(holdout, selected, metric, multiplicity)
    audits = pd.concat([pd.read_csv(cache / "prepared" / f"game_audit_{year}.csv") for year in years], ignore_index=True)
    excluded = audits.loc[audits.status.ne("verified")]

    output.mkdir(parents=True, exist_ok=True)
    references.to_csv(output / "historical_adjusted_references.csv", index=False)
    looks.to_csv(output / "scheduled_looks.csv", index=False)
    final.to_csv(output / "holdout_park_results.csv", index=False)
    coverage.to_csv(output / "game_coverage.csv", index=False)
    excluded.to_csv(output / "unreconciled_statcast_games.csv", index=False)
    focal_games = games.loc[games.team.isin(selected.team)]
    selected_home = focal_games.loc[focal_games.home_away.eq("Home")].merge(selected[PARK_KEYS], on=PARK_KEYS, validate="many_to_one")
    selected_games = pd.concat([selected_home, focal_games.loc[focal_games.home_away.eq("Away")]], ignore_index=True)
    game_columns = ["season", "team", "mlb_game_pk", "date", "venue_id", "home_away", "opponent", "series_id", f"{metric}_against",
                    "opponent_turns", f"expected_opponent_{metric}", "unseen_batter_turns", "unseen_pitcher_turns"]
    selected_games[game_columns].sort_values(["season", "team", "date", "mlb_game_pk"]).to_csv(output / "focal_game_expectations.csv", index=False)
    yearly = expected.merge(pd.concat(schedules.values())[["mlb_game_pk", "season"]], on="mlb_game_pk", validate="many_to_one")
    yearly = yearly.groupby("season")[["opponent_turns", "unseen_batter_turns", "unseen_pitcher_turns"]].sum()
    label = metric.replace("_", " ")
    settings = {"reference_seasons": REFERENCE_SEASONS, "holdout_seasons": HOLDOUT_SEASONS, "fit": fit, "metric": metric,
                "multiplicity": multiplicity,
                "data_source": "Baseball Savant Statcast Search CSV joined to the verified MLB schedule by game_pk.",
                "ridge_penalties": RIDGE, "holdout_look_dates": LOOK_DATES, "family_alpha": FAMILY_ALPHA,
                "selected_parks": selected.venue.tolist(),
                "scoring_response": f"Only {label} by opponents of each focal club enter its park comparison.",
                "expectation": f"Training model includes batter, pitcher, handedness matchup, home batting, venue and season. Freeze the training fit. Sum neutral-venue expected {label} over the observed opponent batting turns in each game. Unseen players receive the population baseline for their role.",
                "park_factor": "100 times the fitted common home-game multiplier for observed opponent scoring relative to the road-game rate, after offsetting the matchup expectations and allowing a season-specific baseline.",
                "monitoring": "One-sided series-clustered t tests in the historical direction, with Bonferroni adjustment across five parks and nine scheduled dates. The separately reported fixed endpoint adjusts across five parks.",
                "inference_scope": "Model-based, approximate inference conditional on the observed batting opportunities and the frozen player model. The scoring exposure uses realized matchups and game lengths.",
                "statcast_excluded_games": len(excluded), "turns_by_season": yearly.reset_index().to_dict(orient="records")}
    if multiplicity == "bh":
        settings["monitoring"] = "One-sided series-clustered t tests in the historical direction. At each scheduled look, multiply each park's smallest p-value so far by all nine planned looks, capped at one. Apply Benjamini–Hochberg across the five park-level p-values. The fixed endpoint applies it directly to five endpoint p-values."
        settings["bh_assumption"] = "Nominal FDR control requires valid marginal p-values and independence or suitable positive dependence of the park tests. The series-shock simulation checks a specified dependence scenario."
    (output / "analysis_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-source", type=Path, default=Path("data_2021_present/open_air_team_games.csv"))
    parser.add_argument("--game-source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".venv/statcast_cache"))
    parser.add_argument("--metric", choices=["runs", "home_runs"], default="runs")
    parser.add_argument("--multiplicity", choices=["bonferroni", "bh"], default="bonferroni")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default_output = "output_statcast_park_targets_2024_2026" if args.metric == "runs" else "output_statcast_home_run_targets_2024_2026"
    if args.multiplicity == "bh":
        default_output += "_bh"
    output = args.output_dir or Path(default_output)
    final = run_analysis(args.team_source, args.game_source, args.cache, output, args.metric, args.multiplicity)
    columns = ["venue", "reference_adjusted_factor", "adjusted_park_factor", f"fixed_endpoint_{args.multiplicity}_p", "first_detected_look_date"]
    print(final[columns].to_string(index=False))
