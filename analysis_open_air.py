"""Replay the paired Poisson test for regularly open-air MLB clubs by season."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from data_2025_exploratory import MLB_CODES
from sequential_run_pf import DEFAULT_Q_HIGH, add_pair_game_numbers, paired_poisson_eprocess, sequential_run_park_factors


ROOF_CLUBS = {"ARI", "HOU", "MIA", "MIL", "SEA", "TBR", "TEX", "TOR"}
FAMILY_ALPHA = .05
SUPPORTED_SEASONS = tuple(range(2021, 2027))


def summarize_crossings(summary, pairs, scope, family_size):
    p_column = f"{scope}_bonferroni_anytime_p_value"
    reject_column = f"{scope}_bonferroni_reject"
    pairs[p_column] = (family_size * pairs.anytime_p_value).clip(upper=1)
    summary[p_column] = (family_size * summary.anytime_p_value).clip(upper=1)
    crossed = pairs.groupby("team").log_e_value.cummax().ge(math.log(family_size / FAMILY_ALPHA))
    first_columns = {
        "date": "date", "pair_number": "pair", "completion_game_number": "eligible_game",
        "paired_run_park_factor": "paired_factor",
    }
    first = pairs.loc[crossed, ["team", *first_columns]].drop_duplicates("team").set_index("team")
    first = first.rename(columns={column: f"{scope}_first_crossing_{label}" for column, label in first_columns.items()})
    first[f"{scope}_first_crossing_paired_direction"] = np.where(
        first[f"{scope}_first_crossing_paired_factor"].gt(100), "higher", "lower",
    )
    if scope == "six_season":
        pairs["ever_rejected_six_season_family"] = crossed
    summary[reject_column] = summary.index.isin(first.index)
    return summary.join(first)


def run_analysis(source, output, season_filter=None):
    raw = pd.read_csv(source, parse_dates=["date"])
    if season_filter is not None:
        raw = raw.loc[raw.season.eq(season_filter)]
    seasons = tuple(sorted(raw.season.unique().tolist()))
    expected_seasons = SUPPORTED_SEASONS if season_filter is None else (season_filter,)
    known_clubs = set(MLB_CODES.values())
    clubs = known_clubs - ROOF_CLUBS
    if not raw.roof_type.eq("Open").all() or raw.is_neutral_site.any():
        raise ValueError("The source must contain only eligible open-air games")
    if not set(raw.team).issubset(known_clubs) or seasons != expected_seasons:
        raise ValueError(f"Expected recognized MLB clubs and these regular seasons: {expected_seasons}")

    family_size = len(clubs)
    joint_size = family_size * len(seasons)
    alpha_club = FAMILY_ALPHA / family_size
    summaries, pair_paths = [], []
    for season, games in raw[raw.team.isin(clubs)].groupby("season"):
        if set(games.team) != clubs or not games.groupby("team").home_away.nunique().eq(2).all():
            raise ValueError(f"The open-air test family is incomplete in {season}")
        game_path = sequential_run_park_factors(games)
        pair_path = add_pair_game_numbers(game_path, paired_poisson_eprocess(games, alpha=alpha_club))
        summary = game_path.drop_duplicates("team", keep="last").set_index("team")
        summary = summary[["home_games", "away_games", "run_park_factor"]].rename(columns={"run_park_factor": "home_road_factor"})
        home_venues = games.loc[games.home_away.eq("Home")].groupby("team").venue
        summary["home_venues"] = home_venues.agg(lambda names: " / ".join(sorted(names.unique())))
        evidence = pair_path.groupby("team").agg(
            pairs=("pair_number", "size"), max_e_value=("e_value", "max"), final_e_value=("e_value", "last"),
            anytime_p_value=("anytime_p_value", "last"),
        )
        evidence["max_e_value"] = evidence.max_e_value.clip(lower=1)
        summary = summary.join(evidence)
        summary = summarize_crossings(summary, pair_path, "season", family_size)
        if len(seasons) > 1:
            summary = summarize_crossings(summary, pair_path, "six_season", joint_size)
        summaries.append(summary.reset_index().assign(season=season))
        pair_paths.append(pair_path.assign(season=season))

    combined = pd.concat(summaries, ignore_index=True)
    combined = combined[["season", "team", *combined.columns.drop(["season", "team"])]]
    for column in combined.columns:
        if column.endswith(("_pair", "_eligible_game")):
            combined[column] = combined[column].astype("Int64")
    paths = pd.concat(pair_paths, ignore_index=True)
    q = DEFAULT_Q_HIGH
    metadata = {
        "source": source.as_posix(),
        "test": "Equal mixture of two fixed paired Poisson likelihood ratios. Update when each pair completes and reset every club-season.",
        "conditional_null": "Home runs given the combined total and earlier pairs follow Binomial(total, 0.5).",
        "q_alternatives": [q, 1-q],
        "reference_park_factors": [100*q/(1-q), 100*(1-q)/q],
        "family_alpha": FAMILY_ALPHA,
        "seasons": seasons,
        "tested_clubs": sorted(clubs),
        "excluded_regularly_roofed_clubs": sorted(ROOF_CLUBS),
        "eligibility": "Open-air games only. A regularly roofed club may visit an eligible club without joining the test family.",
        "per_season_hypotheses": family_size,
        "per_season_club_alpha": alpha_club,
        "per_season_e_boundary": family_size / FAMILY_ALPHA,
        "direction": "Paired home/road direction at each crossing is descriptive.",
        "completion_game_number": "Number of eligible club games observed when the pair became complete.",
    }
    if len(seasons) > 1:
        metadata.update(six_season_hypotheses=joint_size, six_season_e_boundary=joint_size / FAMILY_ALPHA)
    output.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output / "club_season_results.csv", index=False)
    paths.to_csv(output / "pair_paths.csv", index=False)
    (output / "test_settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_team_games.csv"))
    parser.add_argument("--season", type=int, choices=SUPPORTED_SEASONS, help="Analyze only this season.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_suffix = args.season if args.season is not None else "2021_2026"
    output = args.output_dir or Path(f"output_open_air_{output_suffix}")
    results = run_analysis(args.source, output, args.season)
    rejection_columns = [column for column in results if column.endswith("_bonferroni_reject")]
    print(results.groupby("season")[rejection_columns].sum().to_string())
