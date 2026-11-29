"""Compare Camden home-run changes across adjacent seasons and hitter samples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_chronological_replay import load_games
from analysis_park_case_studies import camden_batting_turns, rate_contrasts


SEED = 20261128
MINIMUM_TURNS = (0, 5, 10)


def compare_seasons(sides, turns, replicates):
    batters = camden_batting_turns(sides, turns)
    batters = batters.loc[batters.batting_side.eq("Opponents")]
    rng = np.random.default_rng(SEED)
    rows = []
    for pre, post in zip(range(2022, 2026), range(2023, 2027), strict=True):
        adjacent = batters.loc[batters.season.isin([pre, post])].copy()
        adjacent["period"] = np.where(adjacent.season.eq(post), "post", "pre")
        for hand, block in adjacent.groupby("stand"):
            exposures = block.groupby(["batter", "period", "location"]).size().unstack(
                ["period", "location"], fill_value=0,
            )
            for minimum in MINIMUM_TURNS:
                cohort = block
                if minimum:
                    returning = exposures.index[exposures.min(axis=1).ge(minimum)]
                    cohort = block.loc[block.batter.isin(returning)]
                cells = cohort.groupby(["period", "location", "season", "series_id"], as_index=False).agg(
                    count=("home_run", "sum"), exposure=("home_run", "size"),
                )
                if cells.empty:
                    continue
                result = rate_contrasts(cells, 1000, replicates, rng, report_bootstrap_coverage=True)
                rows.append({"pre_season": pre, "post_season": post, "batter_stand": hand,
                             "minimum_each_cell": minimum, "distinct_batters": cohort.batter.nunique(),
                             "bootstrap_replicates": replicates, **result})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".venv/statcast_cache"))
    parser.add_argument("--output", type=Path, default=Path("output_monitor_calibration/camden_placebos.csv"))
    parser.add_argument("--replicates", type=int, default=5_000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    data, batting_turns = load_games(args.source, args.cache)
    table = compare_seasons(data, batting_turns, args.replicates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    columns = ["pre_season", "post_season", "batter_stand", "minimum_each_cell", "distinct_batters",
               "home_relative_to_road_rate_ratio", "bootstrap_low", "bootstrap_high"]
    print(table[columns].to_string(index=False))
