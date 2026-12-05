"""Replay the frozen 2021--2023 top-five park shortlist and run its model checks.

Run from the repository root:
    .venv/Scripts/python.exe -m project_report.analyze_top_five_sprt
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom, t

from adjusted_park_factors import load_open_air_season
from analysis_fixed_park_targets import season_rate_model
from analysis_monitor_calibration import matched_log_cutoffs
from analysis_statcast_park_targets import (
    club_games, fit_players, game_expectations, load_turns,
)
from project_report.analyze_park_factor_sprt import (
    ALPHA, BETA, METHODS, draw_counts, first_true, rate,
)
from project_report.analyze_sprt_model_checks import check_observed_splits


REPORT = Path("project_report")
TOP_FIVE = Path("output_historical_park_targets_2024_2026_top_5")
FULL_REFERENCE = Path("output_historical_park_targets_2024_2026")
SOURCE = Path("data_2021_present")
CACHE = Path(".venv/statcast_cache")
SEED = 2026120229
NULL_REPLICATES = 20_000
POWER_REPLICATES = 20_000
REFERENCE_YEARS = (2021, 2022, 2023)


def read_design():
    refs = pd.read_csv(TOP_FIVE / "historical_references.csv").set_index("team")
    full = pd.read_csv(FULL_REFERENCE / "historical_references.csv")
    ranking = (full.assign(distance=(full.reference_home_road_factor - 100).abs())
               .sort_values(["distance", "team", "venue_id"], ascending=[False, True, True]))
    np.testing.assert_array_equal(refs.index, ranking.head(5).team)
    np.testing.assert_allclose(refs.q_alternative, ranking.head(5).q_alternative, atol=1e-13)
    paths = pd.read_csv(TOP_FIVE / "pair_paths.csv", parse_dates=["date", "home_date", "away_date"])
    expected_share = paths.team.map(refs.q_alternative)
    np.testing.assert_allclose(paths.q_alternative, expected_share, atol=1e-13)
    if not paths.groupby("team").season.nunique().eq(3).all():
        raise ValueError("The historical cohort should have three holdout seasons")
    return refs, paths, len(full)


def log_path(home, road, q):
    factors = np.asarray(home) * np.log(2 * q) + np.asarray(road) * np.log(2 * (1 - q))
    return np.cumsum(factors, axis=-1)


def terminal_evidence(home, road, q):
    home_total, road_total = home.sum(axis=-1), road.sum(axis=-1)
    favorable = home_total if q > .5 else road_total
    return -binom.logsf(favorable - 1, home_total + road_total, .5)


def log_evidence(home, road, q):
    path = log_path(home, road, q)
    lower = first_true(path <= np.log(BETA))
    eligible = np.arange(path.shape[-1]) < lower[..., None]
    sprt = np.max(path, axis=-1, where=eligible, initial=-np.inf)
    return np.stack([sprt, path.max(axis=-1), terminal_evidence(home, road, q)])


def observed_stops(pairs, q, tests):
    home, road = (pairs[column].to_numpy() for column in ("home_pair_runs", "away_pair_runs"))
    path = log_path(home, road, q)
    upper = int(first_true(path >= np.log(tests / ALPHA)))
    lower = int(first_true(path <= np.log(BETA)))
    first = min(upper, lower)
    def crossing_date(position):
        return pairs.iloc[position].date.strftime("%Y-%m-%d") if position < len(pairs) else None

    return {
        "status": "signal" if upper < lower else "lower stop" if lower < upper else "unresolved",
        "date": crossing_date(first),
        "pair": first + 1 if first < len(pairs) else None,
        "upper_only_date": crossing_date(upper),
    }


def observed_table(refs, paths, full):
    seasons = pd.read_csv(TOP_FIVE / "holdout_park_seasons.csv")
    public = pd.read_csv("output_2025_exploratory/statcast_runs_comparison.csv").set_index("team")
    outcomes = pd.DataFrame(json.loads((REPORT / "sprt_extension_results.json").read_text(
        encoding="utf-8"))["open_air_outcome_comparison"]).set_index("team")
    records = []
    for ref in refs.itertuples():
        team, q = ref.Index, ref.q_alternative
        pooled = paths.loc[paths.team.eq(team)].sort_values("holdout_pair")
        season_blocks = dict(tuple(pooled.groupby("season")))
        single = season_blocks[2025]
        one_year = observed_stops(single, q, len(refs))
        broader_boundary = observed_stops(single, q, full)
        pooled_stop = observed_stops(pooled, q, len(refs))
        reset_stops = {str(year): observed_stops(block, q, len(refs) * len(season_blocks))
                       for year, block in season_blocks.items()}
        end_p = float(np.exp(-terminal_evidence(single.home_pair_runs.to_numpy(),
                                                single.away_pair_runs.to_numpy(), q)))
        all_games = seasons.loc[seasons.team.eq(team) & seasons.season.eq(2025)].iloc[0]
        np.testing.assert_allclose(single.paired_run_park_factor.iloc[-1], outcomes.at[team, "runs_paired_factor"])
        records.append({
            "team": team, "venue": ref.venue, "historical_pf": ref.reference_home_road_factor,
            "q_alternative": q, "direction": ref.alternative_direction,
            "pairs": len(single), "home_games": int(all_games.home_games),
            "road_games": int(all_games.away_games),
            "raw_pf": float(all_games.home_road_factor),
            "paired_pf": float(single.paired_run_park_factor.iloc[-1]),
            "paired_hr_pf": float(outcomes.at[team, "hr_paired_factor"]),
            "statcast_r": int(public.at[team, "statcast_R"]),
            "sprt_2025": one_year,
            "eligible_games_at_stop": int(single.iloc[one_year["pair"] - 1].season_eligible_game)
            if one_year["pair"] else None,
            "end_bonferroni_p": min(1., end_p * len(refs)),
            "full_eligible_cutoff_2025": broader_boundary,
            "pooled_2024_2026": pooled_stop,
            "reset_by_season": reset_stops,
        })
    return records


def family_maxima(records, rng, model):
    maxima = np.full((len(METHODS), NULL_REPLICATES), -np.inf)
    for row in records:
        scores = draw_counts(rng, (NULL_REPLICATES, row["pairs"]), 1., model)
        np.maximum(maxima, log_evidence(*scores, row["q_alternative"]), out=maxima)
    return maxima


def model_checks(records, full, seeds):
    analytic = np.log([len(records) / ALPHA] * len(METHODS))
    calibration_seed, null_seed, power_seed = seeds
    calibrated = matched_log_cutoffs(family_maxima(records, np.random.default_rng(calibration_seed), "Poisson"))
    null_rng = np.random.default_rng(null_seed)
    family_rates = {}
    for model in ("Poisson", "Shared gamma", "Independent gamma"):
        evidence = family_maxima(records, null_rng, model)
        family_rates[model] = {
            label: {method: rate(events) for method, events in zip(METHODS, evidence >= cut[:, None], strict=True)}
            for label, cut in (("analytic", analytic), ("matched", calibrated))
        }

    power = {}
    rng = np.random.default_rng(power_seed)
    for row in records:
        n, q = row["pairs"], row["q_alternative"]
        home, road = draw_counts(rng, (POWER_REPLICATES, n), row["historical_pf"] / 100, "Poisson")
        evidence = log_evidence(home, road, q)
        early_hits = log_evidence(home[:, :30], road[:, :30], q)[0] >= analytic[0]
        power[row["team"]] = {
            "analytic": {method: rate(evidence[i] >= analytic[i]) for i, method in enumerate(METHODS)},
            "matched": {method: rate(evidence[i] >= calibrated[i]) for i, method in enumerate(METHODS)},
            "analytic_sprt_by_30": rate(early_hits),
            "full_eligible_cutoff_sprt": rate(evidence[0] >= np.log(full / ALPHA)),
        }

    coors = next(row for row in records if row["team"] == "COL")
    coors_size_check = {}
    for ratio in (1.10, 1.20):
        counts = draw_counts(rng, (POWER_REPLICATES, coors["pairs"]), ratio, "Poisson")
        evidence = log_evidence(*counts, coors["q_alternative"])
        coors_size_check[str(ratio)] = {
            "top_five_cutoff": rate(evidence[0] >= analytic[0]),
            "full_eligible_cutoff": rate(evidence[0] >= np.log(full / ALPHA)),
        }
    return {
        "null_replicates": NULL_REPLICATES, "power_replicates": POWER_REPLICATES,
        "calibrated_cutoffs": {"sprt_upper_lr": float(np.exp(calibrated[0])),
                               "continuing_upper_lr": float(np.exp(calibrated[1])),
                               "endpoint_p": float(np.exp(-calibrated[2]))},
        "family_rates": family_rates, "power": power,
        "coors_target_sensitivity": coors_size_check,
    }


def player_adjustment(refs):
    train = [load_turns(CACHE, load_open_air_season(SOURCE / "open_air_games.csv", year), year)
             for year in REFERENCE_YEARS]
    model, fit = fit_players(pd.concat(train, ignore_index=True))
    schedule = load_open_air_season(SOURCE / "open_air_games.csv", 2025)
    turns = load_turns(CACHE, schedule, 2025)
    expected = game_expectations(turns, model)
    games, _ = club_games(SOURCE / "open_air_team_games.csv", schedule, expected)
    estimates = []
    for ref in refs.itertuples():
        club = games.loc[games.team.eq(ref.Index)
                         & (games.home_away.eq("Away") | games.venue_id.eq(ref.venue_id))]
        home = club.home_away.eq("Home")
        raw = club.groupby("home_away").runs_against.mean()
        beta, se, _, df = season_rate_model(club, club.expected_opponent_runs)
        radius = t.isf(ALPHA / (2 * len(refs)), df) * se
        estimates.append({
            "team": ref.Index, "venue": ref.venue, "raw_opponent_pf": float(100 * raw["Home"] / raw["Away"]),
            "player_adjusted_pf": float(100 * np.exp(beta)),
            "simultaneous_low": float(100 * np.exp(beta - radius)),
            "simultaneous_high": float(100 * np.exp(beta + radius)),
            "home_games": int(home.sum()), "road_games": int((~home).sum()),
        })
    return {"training_fit": fit, "estimates": estimates}


def draw_paths(refs, paths, records, full):
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42})
    figure, panel = plt.subplots(figsize=(5.5, 2.6))
    figure.subplots_adjust(left=.13, right=.98, top=.94, bottom=.30)
    colors = ("#21547b", "#a3482a", "#386e5b", "#784887", "#665332")
    for row, color in zip(records, colors, strict=True):
        group = paths.loc[paths.team.eq(row["team"]) & paths.season.eq(2025)].sort_values("season_pair")
        q = refs.at[row["team"], "q_alternative"]
        evidence = log_path(group.home_pair_runs, group.away_pair_runs, q) / np.log(10)
        stop = row["sprt_2025"]["pair"] or len(group)
        panel.plot(group.date.iloc[:stop], evidence[:stop], color=color, lw=1.2, label=row["venue"])
        if row["sprt_2025"]["pair"]:
            panel.scatter(group.date.iloc[stop - 1], evidence[stop - 1], color=color, s=13, zorder=3)
    panel.axhline(np.log10(len(records) / ALPHA), color="#424242", lw=.85)
    panel.axhline(np.log10(full / ALPHA), color="#5e5e5e", lw=.8, linestyle="--")
    panel.axhline(np.log10(BETA), color="#6e6e6e", lw=.75, linestyle=":")
    panel.set(ylabel=r"$\log_{10}$ likelihood ratio", xlabel="Pair completion date in 2025")
    panel.xaxis.set_major_locator(mdates.MonthLocator())
    panel.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    panel.spines[["top", "right"]].set_visible(False)
    lines, labels = panel.get_legend_handles_labels()
    figure.legend(lines, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.4)
    figure.savefig(REPORT / "top_five_sprt_paths.pdf", metadata={"CreationDate": None})


def main():
    refs, paths, full = read_design()
    rows = observed_table(refs, paths, full)
    print("Observed top-five replays:", [(row["team"], row["sprt_2025"]) for row in rows], flush=True)
    seeds = np.random.SeedSequence(SEED).spawn(4)
    split = check_observed_splits(paths.loc[paths.season.eq(2025)], np.random.default_rng(seeds[0]))
    operating = model_checks(rows, full, seeds[1:])
    print("Simulations complete; fitting the shared historical player model.", flush=True)
    adjusted = player_adjustment(refs)
    result = {
        "seed": SEED, "reference_years": list(REFERENCE_YEARS), "full_eligible_family": full,
        "top_five": rows, "observed_split_check": split.to_dict("records"),
        "operating_characteristics": operating, "player_adjusted_benchmark": adjusted,
    }
    (REPORT / "top_five_sprt_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    draw_paths(refs, paths, rows, full)
    print("Saved top_five_sprt_results.json and top_five_sprt_paths.pdf.")


if __name__ == "__main__":
    main()

