"""Freeze historical park factors and test them on later open-air scores."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_open_air import FAMILY_ALPHA, ROOF_CLUBS
from data_2025_exploratory import MLB_CODES
from sequential_run_pf import add_pair_game_numbers, paired_poisson_eprocess


REFERENCE_SEASONS = (2021, 2022, 2023)
HOLDOUT_SEASONS = (2024, 2025, 2026)
PARK_KEYS = ["team", "venue_id"]


def scoring_summary(home, road, score_column):
    home_runs, road_runs = int(home[score_column].sum()), int(road[score_column].sum())
    factor = 100 * (home_runs / len(home)) / (road_runs / len(road)) if len(home) and road_runs else np.nan
    return {"home_games": len(home), "away_games": len(road), "home_runs": home_runs,
            "away_runs": road_runs, "home_road_factor": factor}


def historical_references(games, score_column="total_runs", reference_seasons=REFERENCE_SEASONS):
    records = []
    for team, club in games.groupby("team"):
        road = club.loc[club.home_away.eq("Away")]
        for venue_id, home in club.loc[club.home_away.eq("Home")].groupby("venue_id"):
            if set(home.season) != set(reference_seasons) or set(road.season) != set(reference_seasons):
                continue
            summary = scoring_summary(home, road, score_column)
            factor = summary["home_road_factor"]
            if not np.isfinite(factor) or factor <= 0:
                continue
            records.append({"team": team, "venue_id": venue_id, "venue": home.iloc[-1].venue,
                            **{f"reference_{name}": value for name, value in summary.items()},
                            "q_alternative": factor / (100 + factor),
                            "alternative_direction": "higher" if factor > 100 else "lower" if factor < 100 else "equal"})
    if not records:
        raise ValueError("No venues have usable games in every reference season")
    return pd.DataFrame(records)


def replay_holdout(games, references, opponent_runs_only=False, reference_seasons=REFERENCE_SEASONS, adjustment="bonferroni"):
    alpha = FAMILY_ALPHA / len(references) if adjustment == "bonferroni" else FAMILY_ALPHA
    target = references.set_index(PARK_KEYS).q_alternative
    score_column = "runs_against" if opponent_runs_only else "total_runs"
    path_tables, season_records = [], []
    prior_games = dict.fromkeys(target.index, 0)
    for (season, team), club in games.groupby(["season", "team"], sort=True):
        road = club.loc[club.home_away.eq("Away")]
        for venue_id, home in club.loc[club.home_away.eq("Home")].groupby("venue_id"):
            key = (team, venue_id)
            season_record = {"season": season, "team": team, "venue_id": venue_id, "venue": home.iloc[-1].venue,
                             **scoring_summary(home, road, score_column),
                             "test_status": f"no {reference_seasons[0]}–{reference_seasons[-1]} reference at this venue"}
            if key in target.index:
                eligible = pd.concat([home, road]).sort_values(["date", "source_game_order"])
                pairs = paired_poisson_eprocess(eligible, alpha=alpha, q_alternative=target.at[key],
                                                opponent_runs_only=opponent_runs_only)
                if pairs.empty:
                    raise ValueError(f"No completed pairs for {team} at venue {venue_id} in {season}")
                numbered_games = eligible.assign(game_number=np.arange(1, len(eligible) + 1))
                pairs = add_pair_game_numbers(numbered_games, pairs)
                pairs = pairs.drop(columns=["e_value", "anytime_p_value", "ever_rejected", "first_rejection_pair", "alpha"])
                pairs = pairs.rename(columns={"pair_number": "season_pair", "log_e_value": "season_log_e_value",
                                              "completion_game_number": "season_eligible_game"})
                pairs = pairs.assign(season=season, venue_id=venue_id,
                                     holdout_eligible_game=prior_games[key] + pairs.season_eligible_game)
                prior_games[key] += len(eligible)
                path_tables.append(pairs)
                season_record["test_status"] = "tested"
            season_records.append(season_record)
    if not path_tables:
        raise ValueError("No holdout games match the reference venues")

    paths = pd.concat(path_tables, ignore_index=True)
    grouped = paths.groupby(PARK_KEYS, sort=False)
    paths["holdout_pair"] = grouped.cumcount() + 1
    paths["holdout_home_runs_in_pairs"] = grouped.home_pair_runs.cumsum()
    paths["holdout_away_runs_in_pairs"] = grouped.away_pair_runs.cumsum()
    q = paths.q_alternative
    paths["holdout_log_e_value"] = (paths.holdout_home_runs_in_pairs * np.log(2*q)
                                    + paths.holdout_away_runs_in_pairs * np.log(2*(1-q)))
    paths["holdout_e_value"] = np.exp(paths.holdout_log_e_value.clip(upper=math.log(np.finfo(float).max)))
    max_log_e = paths.groupby(PARK_KEYS).holdout_log_e_value.cummax().clip(lower=0)
    paths["holdout_anytime_p_value"] = np.exp(-max_log_e)
    if adjustment == "bonferroni":
        paths["bonferroni_anytime_p_value"] = np.exp(-(max_log_e - math.log(len(references))).clip(lower=0))
    paths[f"{adjustment}_ever_rejected"] = max_log_e.ge(math.log(1 / alpha))
    return paths, pd.DataFrame(season_records)


def result_tables(references, seasons, paths, adjustment="bonferroni"):
    p_column = "bonferroni_anytime_p_value" if adjustment == "bonferroni" else "holdout_anytime_p_value"
    crossing_column = f"{adjustment}_ever_rejected"
    first_columns = ["date", "season", "season_pair", "season_eligible_game", "holdout_pair",
                     "holdout_eligible_game", "holdout_e_value"]
    first = (paths.loc[paths[crossing_column]].drop_duplicates(PARK_KEYS)
             .set_index(PARK_KEYS)[first_columns].add_prefix("first_crossing_"))
    park_stats = paths.groupby(PARK_KEYS).agg(
        holdout_seasons=('season', 'nunique'), last_update=("date", "last"), paired_games_per_side=("holdout_pair", "last"),
        max_holdout_e_value=("holdout_e_value", "max"), final_holdout_e_value=("holdout_e_value", "last"),
        **{f"{adjustment}_anytime_p_value": (p_column, "last"), f"{adjustment}_reject": (crossing_column, "last")},
    )
    park_stats["max_holdout_e_value"] = park_stats.max_holdout_e_value.clip(lower=1)
    result = references.join(park_stats, on=PARK_KEYS).join(first, on=PARK_KEYS)
    result = result.sort_values("max_holdout_e_value", ascending=False)
    for column in first_columns[1:-1]:
        field = f"first_crossing_{column}"
        result[field] = result[field].astype("Int64")
    year_stats = paths.groupby(["season", *PARK_KEYS]).agg(
        pairs_in_season=("season_pair", "size"), last_paired_update=("date", "last"),
        peak_cumulative_e_value_this_season=("holdout_e_value", "max"),
        cumulative_e_value_at_season_end=("holdout_e_value", "last"),
        **{f"cumulative_{adjustment}_anytime_p_at_season_end": (p_column, "last"),
           f"cumulative_{adjustment}_reject_at_season_end": (crossing_column, "last")},
    )
    season_results = seasons.join(references.set_index(PARK_KEYS).reference_home_road_factor, on=PARK_KEYS)
    first_by_year = first.reset_index().rename(columns={"first_crossing_season": "season"})
    year_keys = ["season", *PARK_KEYS]
    season_results = season_results.join(year_stats, on=year_keys).join(first_by_year.set_index(year_keys), on=year_keys)
    return result, season_results


def run_analysis(source, output, top_parks=None, opponent_runs_only=False, reference_years=len(REFERENCE_SEASONS),
                 rank_by="extreme", adjustment="bonferroni"):
    raw = pd.read_csv(source, parse_dates=["date"])
    known_clubs = set(MLB_CODES.values())
    if (not raw.roof_type.eq("Open").all() or raw.is_neutral_site.any() or raw.date.isna().any()
            or not set(raw.team).issubset(known_clubs) or raw.duplicated(["team", "mlb_game_pk"]).any()):
        raise ValueError("Expected unique club records for eligible open-air games")
    games = raw.loc[raw.team.isin(known_clubs - ROOF_CLUBS)].sort_values(["season", "date", "source_game_order"])
    seasons = tuple(sorted(games.season.unique().tolist()))
    if not seasons or seasons != tuple(range(seasons[0], seasons[-1] + 1)) or not 1 <= reference_years < len(seasons):
        raise ValueError("Expected consecutive seasons with at least one reference and one holdout season")
    reference_seasons, holdout_seasons = seasons[:reference_years], seasons[reference_years:]
    reference_games = games.loc[games.season.isin(reference_seasons)]
    holdout = games.loc[games.season.isin(holdout_seasons)]
    if reference_games.date.max() >= holdout.date.min():
        raise ValueError("Reference scores must all be available before the holdout begins")
    score_column = "runs_against" if opponent_runs_only else "total_runs"
    references = historical_references(reference_games, score_column, reference_seasons)
    rank_column = "reference_home_road_factor" if rank_by == "highest" else "reference_distance_from_100"
    if top_parks is not None:
        if not 1 <= top_parks <= len(references):
            raise ValueError(f"Choose between 1 and {len(references)} parks")
        references = references.assign(reference_distance_from_100=(references.reference_home_road_factor - 100).abs())
        references = references.sort_values([rank_column, *PARK_KEYS], ascending=[False, True, True]).head(top_parks)
        home = holdout.loc[holdout.home_away.eq("Home")].merge(references[PARK_KEYS], on=PARK_KEYS, validate="many_to_one")
        road = holdout.loc[holdout.home_away.eq("Away") & holdout.team.isin(references.team)]
        holdout = pd.concat([home, road], ignore_index=True)
    paths, season_records = replay_holdout(holdout, references, opponent_runs_only, reference_seasons, adjustment)
    parks, season_results = result_tables(references, season_records, paths, adjustment)
    score_description = "only runs scored by the focal club's opponent" if opponent_runs_only else "runs scored by both teams"
    settings = {
        "source": source.as_posix(), "reference_seasons": reference_seasons, "holdout_seasons": holdout_seasons,
        "holdout_last_game_date": holdout.date.max().date().isoformat(),
        "score_column": score_column,
        "scoring_response": score_description,
        "historical_factor": f"100 times pooled home-game runs per game divided by pooled road-game runs per game, using {score_description} at eligible open-air games.",
        "historical_alternative": "Single fixed alternative in the historical direction. For reference factor F, use q = F/(100+F).",
        "conditional_null": "The home-game count given the sum of both game counts and previous completed pairs follows Binomial(total, 0.5).",
        "pairing": "Pair games within each club, venue and season. Carry cumulative evidence across holdout seasons for the same club and venue.",
        "relocations": f"A venue without all {reference_years} training seasons for the same club has no test. Its scores can still enter other eligible clubs' road records.",
        "excluded_regularly_roofed_clubs": sorted(ROOF_CLUBS), "adjustment": adjustment,
        "eligible_game_counts": "Count qualifying club games in active seasons, including games awaiting a match at the crossing date.",
    }
    if adjustment == "bonferroni":
        settings.update(bonferroni_family_size=len(references), family_alpha=FAMILY_ALPHA,
                        bonferroni_e_boundary=len(references) / FAMILY_ALPHA)
    else:
        settings.update(parks_tested=len(references), per_park_alpha=FAMILY_ALPHA, e_boundary=1 / FAMILY_ALPHA)
    if top_parks is not None:
        criterion = "highest factors" if rank_by == "highest" else "largest absolute deviations from 100"
        settings["park_selection"] = f"Selected the {top_parks} {criterion} using {reference_seasons[0]}–{reference_seasons[-1]} reference factors. Ties break by club code and venue ID."
    if output is None:
        suffix = f"_top_{top_parks}" if top_parks is not None else ""
        if top_parks is not None and rank_by == "highest":
            suffix += "_highest"
        if opponent_runs_only:
            suffix += "_opponent_runs"
        if adjustment == "unadjusted":
            suffix += "_uncorrected"
        output = Path(f"output_historical_park_targets_{holdout_seasons[0]}_{holdout_seasons[-1]}{suffix}")
    output.mkdir(parents=True, exist_ok=True)
    references.to_csv(output / "historical_references.csv", index=False)
    parks.to_csv(output / "holdout_park_results.csv", index=False)
    season_results.to_csv(output / "holdout_park_seasons.csv", index=False)
    paths.to_csv(output / "pair_paths.csv", index=False)
    (output / "test_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return parks, season_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_team_games.csv"))
    parser.add_argument("--top-parks", type=int, help="Test only this many parks based on the training years.")
    parser.add_argument("--reference-years", type=int, default=len(REFERENCE_SEASONS), help="Number of initial seasons used for the reference.")
    parser.add_argument("--rank-by", choices=["extreme", "highest"], default="extreme", help="Use distance from 100 or largest factor.")
    parser.add_argument("--opponent-runs-only", action="store_true", help="Use opponent runs for the reference factors and replay.")
    parser.add_argument("--no-correction", action="store_true", help="Use the 5% single-park threshold without an across-park correction.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    adjustment = "unadjusted" if args.no_correction else "bonferroni"
    parks, seasons = run_analysis(args.source, args.output_dir, args.top_parks, args.opponent_runs_only,
                                  args.reference_years, args.rank_by, adjustment)
    print(seasons.groupby(["season", "test_status"]).size().unstack(fill_value=0).to_string())
    print(parks.loc[parks[f"{adjustment}_reject"].eq(True), ["venue", "reference_home_road_factor", "first_crossing_date",
                                                     "first_crossing_holdout_eligible_game"]].to_string(index=False))
