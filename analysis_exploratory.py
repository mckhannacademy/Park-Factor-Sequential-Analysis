"""Exploratory reference: verified 2025 MLB game totals and sequential diagnostics."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from collect_2025_games import REGULAR_END, REGULAR_START, validate_cross_team_consistency
from data_2025_exploratory import reconcile_season, team_game_view
from sequential_run_pf import paired_poisson_eprocess, sequential_run_park_factors
from simulation_exploratory import ALPHA, CLIP, LAMBDAS, Q_HIGH, bounded_log_e, poisson_log_e


START = pd.Timestamp(REGULAR_START)
END = pd.Timestamp(REGULAR_END)
SOURCE_DIR = Path("data_2025_exploratory")
FAMILY_BOUNDARY = 30 / ALPHA
COLORS = {"COL": "#66479a", "CIN": "#b4484a", "SEA": "#007c77"}


def fixed_p_value(home_runs, away_runs, home_games, away_games):
    total = int(home_runs + away_runs)
    return binomtest(int(home_runs), total, home_games / (home_games + away_games)).pvalue if total else 1.


def statcast_benchmark(path, home_venues, summary):
    html = path.read_text(encoding="utf-8")
    payload = re.search(r"^\s*var data = (\[.*\]);\s*$", html, re.MULTILINE)
    if payload is None:
        raise ValueError("Statcast leaderboard data not found in HTML")
    records = pd.DataFrame(json.loads(payload[1]))
    if not (records.key_year.eq("2025") & records.key_num_years_rolling.eq("1") &
            records.grouping_venue_conditions.eq("All") & records.key_bat_side.eq("All") &
            records.year_range.eq("2025") & records.is_sport_mlb.eq(1)).all():
        raise ValueError("Unexpected Statcast season, rolling window, level, or filters")
    table = records[["venue_id", "venue_name", "index_runs"]].copy()
    table = table.rename(columns={"venue_name": "statcast_venue", "index_runs": "statcast_R"})
    table[["venue_id", "statcast_R"]] = table[["venue_id", "statcast_R"]].astype(int)
    table = home_venues.merge(table, on="venue_id", how="left", validate="one_to_one")
    table = summary[["team", "home_road_factor"]].merge(table, on="team", validate="one_to_one")
    if len(table) != 30 or table.statcast_R.isna().any():
        raise ValueError("Statcast benchmark is missing a 2025 regular home venue")
    table["home_road_rank"] = table.home_road_factor.rank(ascending=False, method="average")
    table["statcast_R_rank_ties_averaged"] = table.statcast_R.rank(ascending=False, method="average")
    table["sign_agrees"] = np.sign(table.home_road_factor - 100).eq(np.sign(table.statcast_R - 100))
    return table.sort_values("home_road_rank")


def compare_pybaseball(path, team_games):
    if not path.is_file():
        return {"comparison": "Unavailable. No complete collector export was supplied."}
    scrape = pd.read_csv(path, parse_dates=["date"])
    columns = ["date", "team", "opponent", "home_away", "runs_for", "runs_against"]
    official = team_games[columns].assign(date=team_games.original_game_date)
    reference = Counter(official.itertuples(index=False, name=None))
    candidate = Counter(scrape[columns].itertuples(index=False, name=None))
    official_only, candidate_only = reference - candidate, candidate - reference
    return {"rows": len(scrape), "teams": scrape.team.nunique(), "matching_team_games": sum((reference & candidate).values()),
            "official_only_count": sum(official_only.values()), "pybaseball_only_count": sum(candidate_only.values()),
            "official_only_dates": sorted({x[0].date().isoformat() for x in official_only}),
            "official_only_examples": [str(x) for x in list(official_only.elements())[:8]],
            "pybaseball_only_examples": [str(x) for x in list(candidate_only.elements())[:8]],
            "comparison_basis": "Official game date, team, opponent, side, and both final scores."}


def pair_completion_table(game_path, pair_path):
    if pair_path.empty:
        return pd.DataFrame(columns=["team", "date", "pair_number", "e_value", "anytime_p_value", "ever_rejected"])
    games = game_path.assign(pair_number=game_path.groupby(["team", "home_away"]).cumcount() + 1)
    keys = ["team", "pair_number"]
    for side in ("home", "away"):
        lookup = games[games.home_away.eq(side.capitalize())][keys + ["game_number"]]
        pair_path = pair_path.merge(lookup.rename(columns={"game_number": f"{side}_game_number"}),
                                    on=keys, validate="one_to_one")
    pair_path["completion_game_number"] = pair_path[["home_game_number", "away_game_number"]].max(axis=1)
    pair_path["calendar_gap_days"] = (pair_path.home_date - pair_path.away_date).abs().dt.days
    pair_path = pair_path.merge(game_path[["team", "game_number", "date", "run_park_factor", "home_games", "away_games"]],
                                left_on=["team", "completion_game_number", "date"],
                                right_on=["team", "game_number", "date"], validate="one_to_one").drop(columns="game_number")
    clipped = []
    for _, group in pair_path.groupby("team", sort=False):
        h, a = group.home_pair_runs.to_numpy(), group.away_pair_runs.to_numpy()
        np.testing.assert_allclose(group.log_e_value, poisson_log_e(h, a), atol=1e-12)
        values = bounded_log_e(h, a)
        clipped.append(group.assign(clipped_e_value=np.exp(values),
                                    clipped_anytime_p_value=np.exp(-np.maximum(0, np.maximum.accumulate(values)))))
    return pd.concat(clipped, ignore_index=True)


def direction(factor):
    if pd.isna(factor):
        return "undefined"
    return "higher" if factor > 100 else "lower" if factor < 100 else "equal"


def club_summary(game_path, pair_path, cutoff):
    rows = []
    for team, games in game_path.groupby("team"):
        pairs = pair_path[pair_path.team.eq(team)]
        final = games.iloc[-1]
        paired_final = None if pairs.empty else pairs.iloc[-1]
        crossing = pairs[pairs.ever_rejected.eq(True)]
        first = None if crossing.empty else crossing.iloc[0]
        family_crossing = pairs if pairs.empty else pairs[pairs.log_e_value.ge(np.log(FAMILY_BOUNDARY))]
        first_family = None if family_crossing.empty else family_crossing.iloc[0]
        home = games[games.home_away.eq("Home")].total_runs
        away = games[games.home_away.eq("Away")].total_runs
        fixed = {}
        if cutoff == END:
            fixed_p = fixed_p_value(final.home_total_runs, final.away_total_runs, final.home_games, final.away_games)
            fixed = {"fixed_end_p_all_eligible": fixed_p, "fixed_end_bonferroni_reject": fixed_p <= ALPHA / 30,
                     "fixed_end_p_equal_pairs": fixed_p_value(paired_final.cumulative_home_pair_runs,
                                                               paired_final.cumulative_away_pair_runs, len(pairs), len(pairs))}
        end_direction = direction(final.run_park_factor)
        row = {"team": team, "as_of": cutoff.date(), "home_games": final.home_games, "away_games": final.away_games,
               "home_total_runs": final.home_total_runs, "away_total_runs": final.away_total_runs,
               "home_road_factor": final.run_park_factor, "ratio_direction_as_of": end_direction,
               "pairs": len(pairs), "paired_factor_as_of": None if paired_final is None else paired_final.paired_run_park_factor, **fixed,
               "paired_final_e": 1. if paired_final is None else paired_final.e_value, "paired_max_e": max(1., pairs.e_value.max()),
               "paired_anytime_p": 1. if paired_final is None else paired_final.anytime_p_value,
               "paired_bonferroni_anytime_p": 1. if paired_final is None else min(1., 30 * paired_final.anytime_p_value),
               "clipped_anytime_p": 1. if paired_final is None else paired_final.clipped_anytime_p_value,
               "single_club_status": "no rejection" if first is None else "crossed 20",
               "bonferroni_status": "no rejection" if first_family is None else "crossed 600",
               "bonferroni_first_pair": None if first_family is None else first_family.pair_number,
               "bonferroni_first_date": None if first_family is None else first_family.date.date(),
               "bonferroni_first_game": None if first_family is None else first_family.completion_game_number,
               "max_home_road_exposure_gap": (games.home_games - games.away_games).abs().max(),
               "median_pair_gap_days": None if pairs.empty else pairs.calendar_gap_days.median(),
               "max_pair_gap_days": None if pairs.empty else pairs.calendar_gap_days.max(),
               "home_run_variance_over_mean": home.var() / home.mean(), "away_run_variance_over_mean": away.var() / away.mean()}
        if first is not None:
            paired_direction = direction(first.paired_run_park_factor)
            game_direction = direction(first.run_park_factor)
            row.update({"first_pair": first.pair_number, "first_completion_date": first.date.date(),
                        "first_eligible_game": first.completion_game_number, "first_paired_games": 2 * first.pair_number,
                        "first_home_games": first.home_games, "first_away_games": first.away_games,
                        # Full-season denominators are descriptive summaries after the replay.
                        "fraction_of_eligible_season_at_first": first.completion_game_number / len(games) if cutoff == END else None,
                        "calendar_season_fraction_at_first": ((first.date - START).days + 1) / ((END - START).days + 1),
                        "first_paired_factor": first.paired_run_park_factor, "first_game_level_factor": first.run_park_factor,
                        "first_paired_direction_descriptive": paired_direction, "first_game_direction_descriptive": game_direction,
                        "first_paired_direction_agrees_with_season_end": paired_direction == end_direction if cutoff == END else None,
                        "first_game_direction_agrees_with_season_end": game_direction == end_direction if cutoff == END else None})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("home_road_factor", ascending=False)


def evidence_figures(game_path, pair_path, cutoff, output):
    timestamp = cutoff.date().isoformat()
    descriptive = "Descriptive home/road scoring ratio | combined runs per game | 100 = equal observed rates"
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained", sharex="col")
    for row, (team, color) in enumerate(COLORS.items()):
        g = game_path[game_path.team.eq(team)]
        for col, xlabel in enumerate(("Completed game date", "Eligible team-game number")):
            ax = axes[row, col]
            x = g.date if col == 0 else g.game_number
            ax.plot(x, g.run_park_factor, color=color, lw=1.8)
            ax.axhline(100, color="#59636e", lw=1, ls=":")
            ax.set(ylabel=f"{team} factor")
            if team == "CIN":
                ax.set_yscale("log")
                ax.set_yticks([100, 200, 400, 800], labels=[100, 200, 400, 800])
                ax.yaxis.set_minor_locator(NullLocator())
                ax.set_ylabel("CIN factor (log scale)")
            exposure = ax.twinx()
            exposure.plot(x, g.home_games, color="#ca6b32", lw=.8, alpha=.8, label="Home games")
            exposure.plot(x, g.away_games, color="#4b799e", lw=.8, ls="--", alpha=.8, label="Road games")
            exposure.set_ylim(0, 85)
            if col == 1:
                exposure.set_ylabel("Games played")
            else:
                exposure.set_yticks([])
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            if row == 0 and col == 1:
                exposure.legend(loc="upper right", fontsize=8)
            if row == 2:
                ax.set_xlabel(xlabel)
    fig.suptitle(f"2025 scoring paths through {timestamp}\n{descriptive}")
    fig.savefig(output / "descriptive_paths.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(6, 5, figsize=(14, 10), sharex=True, sharey=True, layout="constrained")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_yticks([25, 50, 100, 200, 400, 800], labels=[25, 50, 100, 200, 400, 800])
    axes[0, 0].yaxis.set_minor_locator(NullLocator())
    for ax, (club, g) in zip(axes.flat, game_path.groupby("team")):
        ax.axhline(100, color="#59636e", lw=.7, ls=":")
        ax.plot(g.game_number, g.run_park_factor, color=COLORS.get(club, "#426485"), lw=1.1)
        ax.set_title(club, loc="left", fontsize=9)
    for ax in list(axes.flat)[game_path.team.nunique():]:
        ax.set_visible(False)
    fig.supxlabel("Eligible team-game number")
    fig.supylabel("Home/road scoring factor (log scale)")
    fig.suptitle(f"{game_path.team.nunique()} clubs through {timestamp}\n{descriptive}")
    fig.savefig(output / "descriptive_30_clubs.png", dpi=150)
    plt.close(fig)

    if pair_path.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")
    highlight = set(COLORS) | set(pair_path.loc[pair_path.ever_rejected, "team"])
    palette = {team: plt.get_cmap("tab10")(i % 10) for i, team in enumerate(sorted(highlight))} | COLORS
    for team, p in sorted(pair_path.groupby("team"), key=lambda item: item[0] in highlight):
        selected = team in highlight
        style = {"color": palette.get(team, "#969ba3"), "alpha": .9 if selected else .22,
                 "lw": 1.7 if selected else .8, "where": "post"}
        axes[0].step(p.date, p.e_value, label=team if selected else None, **style)
        axes[1].step(p.date, p.anytime_p_value, **style)
        crossed = p[p.ever_rejected.eq(True)]
        if not crossed.empty:
            stop = crossed.iloc[0]
            axes[0].scatter(stop.date, stop.e_value, s=31, color=style["color"], edgecolor="white", zorder=3)
            axes[1].scatter(stop.date, stop.anytime_p_value, s=31, color=style["color"], edgecolor="white", zorder=3)
        family_crossed = p[p.e_value.ge(FAMILY_BOUNDARY)]
        if not family_crossed.empty:
            stop = family_crossed.iloc[0]
            axes[0].scatter(stop.date, stop.e_value, marker="D", s=40, color=style["color"], edgecolor="white", zorder=3)
            axes[1].scatter(stop.date, stop.anytime_p_value, marker="D", s=40, color=style["color"], edgecolor="white", zorder=3)
    for ax, levels in zip(axes, [(20, FAMILY_BOUNDARY), (ALPHA, ALPHA / 30)]):
        for value in levels:
            ax.axhline(value, color="#434b54", lw=.9, ls=":")
            ax.text(.015, value, f"{value:.4g}", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8)
        ax.set_yscale("log")
    axes[0].legend(ncol=5, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Mixture e-value (log scale)")
    axes[1].set_ylabel("Anytime p-value (log scale)")
    axes[1].set_xlabel("Pair completion date (dots mark first crossings of 20 and diamonds first crossings of 600)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle(f"2025 paired-game evidence through {timestamp}\n"
                 "Model-based | combined runs | home split Binomial(total, 0.5) given past pairs and the current total")
    fig.savefig(output / "paired_evidence_paths.png", dpi=150)
    plt.close(fig)


def run_analysis(args):
    cutoff = pd.Timestamp(args.as_of)
    if not START <= cutoff <= END:
        raise ValueError("Select a cutoff inside the 2025 regular season")
    verified = reconcile_season(args.schedule, args.retrosheet)
    full_team_games = team_game_view(verified)
    all_games = full_team_games[full_team_games.date.le(cutoff)]
    validate_cross_team_consistency(all_games)
    eligible = all_games[~all_games.is_neutral_site]
    if eligible.empty:
        raise ValueError("No eligible completed games at this cutoff")
    game_path = sequential_run_park_factors(eligible)
    pair_path = pair_completion_table(game_path, paired_poisson_eprocess(eligible, alpha=ALPHA, q_high=Q_HIGH))
    summary = club_summary(game_path, pair_path, cutoff)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "club_summary.csv", index=False)
    all_games.to_csv(out / "verified_team_games_all_venues.csv", index=False)
    eligible.to_csv(out / "verified_team_games_eligible.csv", index=False)
    game_path.to_csv(out / "game_paths.csv", index=False)
    pair_path.to_csv(out / "pair_paths.csv", index=False)

    neutral = verified[verified.is_neutral_site & verified.date.le(cutoff)]
    suspended = verified[verified.original_game_date.ne(verified.date) & verified.date.le(cutoff)]
    qa = {"season": 2025, "as_of_completion_date": args.as_of, "clubs": int(eligible.team.nunique()),
          "all_team_games": len(all_games), "eligible_team_games": len(eligible),
          "unique_eligible_games": int(eligible.mlb_game_pk.nunique()), "excluded_unique_neutral_games": len(neutral),
          "retrosheet_schedule_comparison": "Full-season 2,430 MLB game date/matchup/score records matched Retrosheet, and both Retrosheet score representations matched.",
          "doubleheader_games_by_mlb_flag_through_cutoff": int(verified[verified.date.le(cutoff)].doubleheader.sum()),
          "neutral_game_ids": neutral.mlb_game_pk.tolist(), "resumed_game_ids": suspended.mlb_game_pk.tolist(),
          "completed_early_unique_games": int(verified[verified.date.le(cutoff)].completed_early.sum()),
          "ordering": "Official baseball date or MLB resumption date, then scheduled start or resumption time within a club-day.",
          "eligible_games_with_home_batting_under_nine_innings": int(eligible[eligible.home_away.eq("Home")].home_batting_innings.lt(9).sum()),
          "eligible_games_with_extra_innings": int(eligible[eligible.home_away.eq("Home")].away_batting_innings.gt(9).sum()),
          "q_high": Q_HIGH, "single_club_alpha": ALPHA, "bonferroni_e_boundary": FAMILY_BOUNDARY,
          "bounded_clip": CLIP, "bounded_lambda_grid": LAMBDAS.tolist(),
          "table_notes": {
              "verified_team_games_all_venues.csv": "Descriptive team-game scores. No statistical null or conditioning.",
              "verified_team_games_eligible.csv": "Descriptive team-game scores after venue exclusions. No statistical null or conditioning.",
              "game_paths.csv": "Descriptive home/road factor using combined runs per game and observed venue counts. One row per eligible team-game. Factor 100 is equal observed rates.",
              "pair_paths.csv": "Model-based evidence per completed home/away pair, with a binomial half-split given earlier pairs and the current total. Clipped evidence instead assumes mean-zero clipped difference given earlier pairs.",
              "club_summary.csv": "One row per club. Descriptive game-level ratio and model-based pair process. At season end only, fixed tests condition independent Poisson totals on their sum with equal rates and observed exposures.",
              "statcast_runs_comparison.csv": "Descriptive 2025 club-venue comparisons with one-year MLB Statcast R. Rank ties averaged, signs compared to 100. No inferential null."
          }}
    if cutoff == END:
        qa["pybaseball_cross_check"] = compare_pybaseball(args.pybaseball, full_team_games)
        if args.statcast.is_file():
            venues = eligible[eligible.home_away.eq("Home")][["team", "venue_id", "venue"]].drop_duplicates()
            benchmark = statcast_benchmark(args.statcast, venues, summary)
            benchmark.to_csv(out / "statcast_runs_comparison.csv", index=False)
            qa["statcast_benchmark"] = {"venue_matches": len(benchmark), "sign_agreements": int(benchmark.sign_agrees.sum()),
                                        "rank_spearman_rho": float(spearmanr(benchmark.home_road_factor, benchmark.statcast_R).statistic)}
    (out / "data_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    evidence_figures(game_path, pair_path, cutoff, out)
    print(json.dumps(qa, indent=2))
    print(summary[["team", "home_road_factor", "paired_anytime_p", "single_club_status", "bonferroni_status"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default="2025-09-28", help="Inclusive game completion date (YYYY-MM-DD).")
    parser.add_argument("--schedule", type=Path, default=SOURCE_DIR / "mlb_schedule_2025.json")
    parser.add_argument("--retrosheet", type=Path, default=SOURCE_DIR / "2025box.zip")
    parser.add_argument("--statcast", type=Path, default=SOURCE_DIR / "statcast_2025.html")
    parser.add_argument("--pybaseball", type=Path, default=Path("output_2025_pybaseball_incomplete/team_games_2025_all_venues.csv"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir is None:
        folder = "output_2025_exploratory" if args.as_of == "2025-09-28" else f"output_2025_exploratory_{args.as_of}"
        args.output_dir = Path(folder)
    run_analysis(args)
