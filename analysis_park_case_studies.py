"""Descriptive Camden Yards and Athletics comparisons on verified games."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ATHLETICS_HOME = {10: "Oakland Coliseum", 2529: "Sutter Health Park", 5355: "Las Vegas Ballpark"}
METRIC_LABELS = {"runs": "Runs", "home_runs": "Home runs"}


def athletics_rates(sides):
    games = sides.loc[sides.home_team.eq("ATH") | sides.away_team.eq("ATH")].copy()
    games["location"] = np.where(games.home_team.eq("ATH"), games.venue_id.map(ATHLETICS_HOME), "Open-air road")
    if games.location.isna().any():
        raise ValueError("Unclassified Athletics home venue")
    games["batting_side"] = np.where(games.batter_team.eq("ATH"), "Athletics", "Opponents")
    split = pd.concat([games, games.assign(batting_side="Both")])
    rows = []
    for metric in METRIC_LABELS:
        valid = split.dropna(subset=[metric])
        rates = valid.groupby(["season", "location", "batting_side"], as_index=False).agg(
            games=("mlb_game_pk", "nunique"), series=("series_id", "nunique"), observed=(metric, "sum"),
        )
        rates["per_game"] = rates.observed / rates.games
        rows.append(rates.assign(metric=metric))
    return pd.concat(rows, ignore_index=True)


def rate_contrasts(series, scale, replicates, rng, *, report_bootstrap_coverage=False):
    """Compare the proportional home change with the road change, resampling series."""
    cells = {}
    for key, cell in series.groupby(["period", "location"], sort=False):
        values = cell[["count", "exposure"]].to_numpy()
        sampled = values[rng.integers(0, len(values), (replicates, len(values)))].sum(axis=1)
        count, exposure = values.sum(axis=0)
        cells[key] = count, exposure, len(values), sampled[:, 0] / sampled[:, 1]
    order = [("pre", "home"), ("post", "home"), ("pre", "road"), ("post", "road")]
    if any(key not in cells for key in order):
        raise ValueError("Rate contrast needs both periods at home and on the road")
    rates = [cells[key][0] / cells[key][1] for key in order]
    hb, ha, rb, ra = [cells[key][3] for key in order]
    positive = (hb * ra) > 0
    boot = (ha * rb)[positive] / (hb * ra)[positive]
    result = {"home_relative_to_road_rate_ratio": rates[1] * rates[2] / (rates[0] * rates[3])
              if rates[0] * rates[3] else np.nan,
              "bootstrap_low": np.quantile(boot, .025) if len(boot) else np.nan,
              "bootstrap_high": np.quantile(boot, .975) if len(boot) else np.nan}
    for (period, location), rate in zip(order, rates, strict=True):
        count, exposure, series, _ = cells[period, location]
        result.update({f"{location}_{period}_count": count, f"{location}_{period}_exposure": exposure,
                       f"{location}_{period}_rate": scale * rate,
                       f"{location}_{period}_series": series})
    if report_bootstrap_coverage:
        result["defined_bootstrap_fraction"] = positive.mean()
    return result


def athletics_home_road(sides, replicates, rng):
    mask = sides.away_team.eq("ATH") | (sides.home_team.eq("ATH") & sides.venue_id.isin([10, 2529]))
    games = sides.loc[mask].copy()
    games["location"] = np.where(games.home_team.eq("ATH"), "home", "road")
    games["batting_side"] = np.where(games.batter_team.eq("ATH"), "Athletics", "Opponents")
    split = pd.concat([games, games.assign(batting_side="Both")])
    rows = []
    for metric in METRIC_LABELS:
        keys = ["season", "series_id", "location", "batting_side"]
        series = split.dropna(subset=[metric]).groupby(keys, as_index=False).agg(
            count=(metric, "sum"), exposure=("mlb_game_pk", "nunique"),
        )
        for pre_years, post_year in [((2022, 2023, 2024), 2025), ((2022, 2023, 2024), 2026), ((2025,), 2026)]:
            window = series.loc[series.season.isin((*pre_years, post_year))].copy()
            window["period"] = np.where(window.season.eq(post_year), "post", "pre")
            for side, block in window.groupby("batting_side"):
                result = rate_contrasts(block, 1, replicates, rng)
                rows.append({"pre_years": "-".join(map(str, pre_years)), "post_year": post_year,
                             "batting_side": side, "metric": metric, **result})
    return pd.DataFrame(rows)


def camden_batting_turns(sides, turns):
    games = sides.loc[(sides.home_team.eq("BAL") & sides.venue_id.eq(2)) | sides.away_team.eq("BAL"),
                      ["mlb_game_pk", "series_id", "home_team", "is_home_batter", "batter_team"]]
    batters = turns.loc[turns.stand.isin(["L", "R"])].merge(
        games, on=["mlb_game_pk", "is_home_batter"], validate="many_to_one",
    )
    batters["location"] = np.where(batters.home_team.eq("BAL"), "home", "road")
    batters["batting_side"] = np.where(batters.batter_team.eq("BAL"), "Orioles", "Opponents")
    return batters


def camden_handedness(sides, turns, replicates, rng):
    batters = camden_batting_turns(sides, turns)
    windows = [((2022, 2023, 2024), 2025, "all"), ((2024,), 2025, "all"),
               ((2024,), 2025, "common Orioles"), ((2022, 2023, 2024), 2026, "all")]
    rows = []
    for pre_years, post_year, cohort in windows:
        window = batters.loc[batters.season.isin((*pre_years, post_year))].copy()
        window["period"] = np.where(window.season.eq(post_year), "post", "pre")
        if cohort == "common Orioles":
            window = window.loc[window.batting_side.eq("Orioles")]
            coverage = window.groupby(["batter", "period", "location"]).size().unstack(["period", "location"], fill_value=0)
            common = coverage.index[coverage.min(axis=1).ge(20)]
            window = window.loc[window.batter.isin(common)]
        for (side, hand), block in window.groupby(["batting_side", "stand"]):
            cells = block.groupby(["period", "location", "season", "series_id"], as_index=False).agg(
                count=("home_run", "sum"), exposure=("home_run", "size"),
            )
            result = rate_contrasts(cells, 1000, replicates, rng)
            rows.append({"pre_years": "-".join(map(str, pre_years)), "post_year": post_year,
                         "cohort": cohort, "batting_side": side, "batter_stand": hand,
                         "distinct_batters": block.batter.nunique(), **result})
    return pd.DataFrame(rows)


def plot_case_studies(paths, output):
    styles = {"pooled_start": ("#4465a4", "Pooled start"), "season_restart": ("#259074", "Season restart"),
              "series_restart": ("#c56c31", "Series restart"), "final_only": ("#423f4b", "End-only scan")}
    cases = [("BAL", "Camden Yards, 2025 wall change", 2025), ("KCR", "Kauffman Stadium, 2026 wall change", 2026),
             ("ATH", "Sutter Health Park vs. Oakland reference", 2025)]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.7), sharex=True, layout="constrained")
    data = paths.loc[paths.baseline.eq("prior_league")]
    ticks = [pd.Timestamp(year, month, 1) for year in (2025, 2026) for month in (4, 6, 8, 10)]
    for row, (team, title, change_year) in enumerate(cases):
        for col, (metric, ylabel) in enumerate(METRIC_LABELS.items()):
            axis = axes[row, col]
            case = data.loc[data.home_team.eq(team) & data.metric.eq(metric)]
            axis.axhline(0, color="0.35", linestyle=":", linewidth=1)
            change = case.loc[case.season.eq(change_year), "opener"].min()
            axis.axvline(change, color="0.45", linestyle="--", linewidth=1)
            for method, group in case.groupby("method", sort=False):
                color, label = styles[method]
                for index, (_, season) in enumerate(group.groupby("season")):
                    height = (season.log_statistic - np.log(season.boundary)) / np.log(10)
                    axis.plot(season.series_complete, height, color=color, linewidth=1.6,
                              marker="D" if method == "final_only" else None, markersize=4,
                              label=label if index == 0 else None)
            axis.set_title(f"{title} · {ylabel}", fontsize=10)
            axis.set_ylabel("log₁₀(statistic / cutoff)")
            axis.set_xticks(ticks, [tick.strftime("%b %y") for tick in ticks])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Stadium changes using scoring forecasts frozen before each series\n"
                 "Values at or above zero cross the method’s cutoff. Dashed lines mark the documented changes.")
    fig.savefig(output, dpi=150)
    plt.close(fig)
