"""Reproduce the neutral-100 SPRT analysis and its report figure.

Run from the repository root:
    .venv/Scripts/python.exe -m project_report.analyze_park_factor_sprt
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom

from simulation_adjusted_parks import gamma_multiplier, summarize_binary


ROOT = Path("output_2025_exploratory")
HISTORY = Path("output_historical_park_targets_2024_2026")
OPEN_AIR = Path("output_open_air_2025")
REPORT = Path("project_report")
ALPHA = .05
BETA = .20
ALTERNATIVE = 1.20
SEED = 2026120213
FAMILY_REPLICATES = 5_000
POWER_REPLICATES = 20_000
GAME_MEAN = 9.
GAMMA_VARIANCE = .125
METHODS = ("sprt", "upper_only", "end_only")


def log_likelihood_ratios(home, road):
    ratios = np.array([ALTERNATIVE, 1 / ALTERNATIVE])
    share = ratios / (1 + ratios)
    factors = (np.asarray(home)[..., None] * np.log(2 * share)
               + np.asarray(road)[..., None] * np.log(2 * (1 - share)))
    return np.cumsum(factors, axis=-2)


def first_true(events, axis=-1):
    return np.where(events.any(axis=axis), events.argmax(axis=axis), events.shape[axis])


def boundary_times(evidence, hypotheses):
    """Return first upper and lower hits for each component, before truncation."""
    upper = np.log(hypotheses / ALPHA)
    return first_true(evidence >= upper, axis=-2), first_true(evidence <= np.log(BETA), axis=-2)


def decisions(home, road, clubs):
    """Return outcome flags and observed decision times (pair positions are zero-based)."""
    home, road = np.asarray(home), np.asarray(road)
    length = home.shape[-1]
    log_lr = log_likelihood_ratios(home, road)
    upper, lower = boundary_times(log_lr, 2 * clubs)
    hits = np.where(upper < lower, upper, length)
    first_signal = hits.min(axis=-1)
    both_lower = (lower < upper).all(axis=-1)
    totals_home, totals_road = np.sum(home, axis=-1), np.sum(road, axis=-1)
    endpoint_p = np.minimum(1., 2 * binom.cdf(np.minimum(totals_home, totals_road),
                                             totals_home + totals_road, .5))
    stop = np.where(both_lower, lower.max(axis=-1), first_signal)
    return {
        "sprt": first_signal < length,
        "upper_only": upper.min(axis=-1) < length,
        "end_only": endpoint_p <= ALPHA / clubs,
        "first_signal": first_signal,
        "both_lower": both_lower,
        "stop": stop,
        "direction": hits.argmin(axis=-1),
        "endpoint_p": endpoint_p,
    }


def game_paths():
    paths = pd.read_csv(ROOT / "pair_paths.csv", parse_dates=["date", "home_date", "away_date"])
    game_summary = pd.read_csv(ROOT / "club_summary.csv").set_index("team")
    benchmark = pd.read_csv(ROOT / "statcast_runs_comparison.csv").set_index("team")
    adjusted = pd.read_csv("output_adjusted_open_air_2025/season_end_factors.csv").set_index("home_team")
    summaries = []
    for team, pairs in paths.groupby("team", sort=True):
        pairs = pairs.sort_values("pair_number")
        outcome = decisions(pairs.home_pair_runs, pairs.away_pair_runs, len(game_summary))
        first = outcome["first_signal"].item()
        crossed = pairs.iloc[first] if outcome["sprt"] else None
        lower = pairs.iloc[outcome["stop"].item()] if outcome["both_lower"] else None
        prior = pairs.loc[pairs.e_value.ge(len(game_summary) / ALPHA)]
        park = game_summary.loc[team]
        np.testing.assert_allclose(outcome["endpoint_p"], park.fixed_end_p_equal_pairs, atol=1e-12)
        summaries.append({
            "team": team, "venue": benchmark.at[team, "venue"],
            "pairs": len(pairs), "raw_factor": park.home_road_factor,
            "paired_factor": pairs.paired_run_park_factor.iloc[-1],
            "statcast_run_factor": int(benchmark.at[team, "statcast_R"]),
            "adjusted_run_factor": float(adjusted.at[team, "adjusted_park_factor"]) if team in adjusted.index else None,
            "fixed_p_bonferroni": min(1., len(game_summary) * outcome["endpoint_p"].item()),
            "fixed_reject": bool(outcome["end_only"]),
            "upper_only_reject": bool(outcome["upper_only"]),
            "sprt_status": ("higher" if outcome["direction"] == 0 else "lower") if crossed is not None
                           else "both_lower" if lower is not None else "unresolved",
            "signal_date": crossed.date.strftime("%Y-%m-%d") if crossed is not None else None,
            "signal_pair": int(crossed.pair_number) if crossed is not None else None,
            "signal_eligible_game": int(crossed.completion_game_number) if crossed is not None else None,
            "signal_pair_factor": float(crossed.paired_run_park_factor) if crossed is not None else None,
            "both_lower_pair": int(lower.pair_number) if lower is not None else None,
            "earlier_mixture_date": prior.date.iloc[0].strftime("%Y-%m-%d") if not prior.empty else None,
            "earlier_mixture_pair": int(prior.pair_number.iloc[0]) if not prior.empty else None,
        })
    return paths, pd.DataFrame(summaries)


def compare_outcomes():
    runs = pd.read_csv(OPEN_AIR / "pair_paths.csv").sort_values(["team", "pair_number"])
    games = pd.read_csv("data_2021_present/open_air_team_games.csv")
    games = games.loc[games.season.eq(2025) & games.team.isin(runs.team.unique())].copy()
    turns = pd.read_parquet(".venv/statcast_cache/prepared/turns_2025.parquet",
                            columns=["game_pk", "events"])
    homers = turns.assign(hr=turns.events.eq("home_run").fillna(False)).groupby("game_pk").hr.sum()
    games = games.join(homers, on="mlb_game_pk", validate="many_to_one")
    missing = int(games.loc[games.hr.isna(), "mlb_game_pk"].nunique())
    if missing:
        raise ValueError(f"Expected complete Statcast coverage for this comparison, found {missing} missing games")
    games = games.sort_values(["team", "date", "source_game_order"])
    games["pair_number"] = games.groupby(["team", "home_away"]).cumcount() + 1
    for side in ("home", "away"):
        side_games = games.loc[games.home_away.eq(side.capitalize())]
        runs = runs.merge(side_games[["team", "pair_number", "date", "total_runs", "hr"]].rename(columns={
            "date": f"{side}_check_date", "total_runs": f"{side}_check_runs", "hr": f"{side}_pair_hr",
        }), on=["team", "pair_number"], how="left", validate="one_to_one")
        np.testing.assert_array_equal(runs[f"{side}_check_date"], runs[f"{side}_date"])
        np.testing.assert_array_equal(runs[f"{side}_check_runs"], runs[f"{side}_pair_runs"])
    family = 2 * runs.team.nunique()  # Both outcomes are in one supplementary family.
    entries = []
    for team, pairs in runs.groupby("team", sort=True):
        row = {"team": team}
        for outcome in ("runs", "hr"):
            home, away = pairs[f"home_pair_{outcome}"], pairs[f"away_pair_{outcome}"]
            decision = decisions(home, away, family)
            row[f"{outcome}_paired_factor"] = float(100 * home.sum() / away.sum())
            row[f"{outcome}_sprt_reject"] = bool(decision["sprt"])
            row[f"{outcome}_fixed_reject"] = bool(decision["end_only"])
        entries.append(row)
    return pd.DataFrame(entries)


def compare_horizons():
    paths = pd.read_csv(HISTORY / "pair_paths.csv", parse_dates=["date"])
    continuity = paths.groupby("team").agg(seasons=("season", "nunique"), venues=("venue_id", "nunique"))
    chosen = continuity.index[continuity.seasons.eq(3) & continuity.venues.eq(1)]
    entries = []
    for team, pairs in paths.loc[paths.team.isin(chosen)].groupby("team", sort=True):
        pairs = pairs.sort_values("holdout_pair")
        pooled = decisions(pairs.home_pair_runs, pairs.away_pair_runs, len(chosen))
        row = {
            "team": team, "pooled_pairs": len(pairs),
            "pooled_pf": float(100 * pairs.home_pair_runs.sum() / pairs.away_pair_runs.sum()),
            "pooled_first": pairs.date.iloc[pooled["first_signal"].item()].strftime("%Y-%m-%d")
            if pooled["sprt"] else None,
            "pooled_first_pair": pooled["first_signal"].item() + 1 if pooled["sprt"] else None,
            "pooled_both_lower": bool(pooled["both_lower"]),
            "pooled_both_lower_date": pairs.date.iloc[pooled["stop"].item()].strftime("%Y-%m-%d")
            if pooled["both_lower"] else None,
        }
        for season, annual in pairs.groupby("season"):
            stopped = decisions(annual.home_pair_runs, annual.away_pair_runs, 3 * len(chosen))
            row[f"reset_first_{season}"] = (
                annual.date.iloc[stopped["first_signal"].item()].strftime("%Y-%m-%d")
                if stopped["sprt"] else None
            )
        entries.append(row)
    return pd.DataFrame(entries)


def draw_counts(rng, shape, ratio, model):
    if model == "Poisson":
        return rng.poisson(GAME_MEAN * ratio, shape), rng.poisson(GAME_MEAN, shape)
    home_shock = gamma_multiplier(rng, GAMMA_VARIANCE, shape)
    road_shock = home_shock if model == "Shared gamma" else gamma_multiplier(rng, GAMMA_VARIANCE, shape)
    return rng.poisson(GAME_MEAN * ratio * home_shock), rng.poisson(GAME_MEAN * road_shock)


def rate(events):
    estimate, lower, upper = summarize_binary(events)
    return {"rate": estimate, "low": lower, "high": upper}


def simulations(lengths):
    calibration_seed, power_seed = np.random.SeedSequence(SEED).spawn(2)
    rng = np.random.default_rng(calibration_seed)
    scenarios = {}
    for model in ("Poisson", "Shared gamma", "Independent gamma"):
        family_events = {method: np.zeros(FAMILY_REPLICATES, dtype=bool) for method in METHODS}
        for length in lengths:
            samples = draw_counts(rng, (FAMILY_REPLICATES, length), 1., model)
            result = decisions(*samples, len(lengths))
            for method in METHODS:
                family_events[method] |= result[method]
        scenarios[model] = {method: rate(events) for method, events in family_events.items()}

    rng = np.random.default_rng(power_seed)
    power = []
    for ratio in (1 / ALTERNATIVE, 1.05, 1.10, ALTERNATIVE, 1.30):
        horizon = 81
        counts = draw_counts(rng, (POWER_REPLICATES, horizon), ratio, "Poisson")
        result = decisions(*counts, len(lengths))
        correct_sign = 0 if ratio > 1 else 1
        correct = result["sprt"] & (result["direction"] == correct_sign)
        power.append({
            "rate_ratio": ratio,
            "sprt_correct": rate(correct),
            "sprt_wrong": rate(result["sprt"] & ~correct),
            "sprt_both_lower": rate(result["both_lower"]),
            "sprt_unresolved": rate(~result["sprt"] & ~result["both_lower"]),
            "sprt_by_pair_40": rate(correct & (result["first_signal"] < 40)),
            "sprt_mean_pairs_to_stop_or_end": float(np.minimum(result["stop"] + 1, horizon).mean()),
            "upper_only": rate(result["upper_only"]),
            "end_only": rate(result["end_only"]),
        })
    return {"seed": SEED, "family_replicates": FAMILY_REPLICATES, "power_replicates": POWER_REPLICATES,
            "gamma_variance": GAMMA_VARIANCE, "away_game_mean": GAME_MEAN,
            "family_false_alarms": scenarios, "power": power}


def draw_replay(paths):
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42})
    figure, panels = plt.subplots(2, 1, figsize=(5.5, 3.3), sharex=True, sharey=True)
    figure.subplots_adjust(left=.13, right=.985, top=.91, bottom=.23, hspace=.41)
    for panel, title, team in zip(panels, ("Coors Field", "T-Mobile Park"), ("COL", "SEA"), strict=True):
        pairs = paths.loc[paths.team.eq(team)].sort_values("pair_number")
        evidence = log_likelihood_ratios(pairs.home_pair_runs, pairs.away_pair_runs)
        upper, lower = boundary_times(evidence, 60)
        for direction, (label, color, line) in enumerate((
            ("Higher scoring", "#235780", "-"), ("Lower scoring", "#a04f2d", "--"),
        )):
            stop = min(upper[direction], lower[direction], len(pairs) - 1)
            panel.plot(pairs.date.iloc[:stop + 1], evidence[:stop + 1, direction] / np.log(10),
                       color=color, linestyle=line, lw=1.3, label=label)
            if min(upper[direction], lower[direction]) < len(pairs):
                panel.scatter(pairs.date.iloc[stop], evidence[stop, direction] / np.log(10),
                              s=19, color=color, zorder=3)
            if lower[direction] < upper[direction] < len(pairs):
                crossing = upper[direction]
                panel.plot(pairs.date.iloc[stop:crossing + 1], evidence[stop:crossing + 1, direction] / np.log(10),
                           color=color, linestyle=":", lw=1.1, label="Continued after lower stop")
                panel.scatter(pairs.date.iloc[crossing], evidence[crossing, direction] / np.log(10),
                              s=18, color="white", edgecolor=color, zorder=3)
        panel.axhline(np.log10(60 / ALPHA), color="#555555", lw=.8)
        panel.axhline(np.log10(BETA), color="#888888", lw=.75, ls=":")
        panel.set_title(title, fontsize=9)
        panel.spines[["top", "right"]].set_visible(False)
    panels[1].xaxis.set_major_locator(mdates.MonthLocator())
    panels[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    figure.supylabel(r"$\log_{10}$ likelihood ratio", x=.016, fontsize=8.5)
    figure.supxlabel("Pair completion date in 2025", y=.10, fontsize=8.5)
    legend = {}
    for panel in panels:
        lines, labels = panel.get_legend_handles_labels()
        legend.update(zip(labels, lines, strict=True))
    figure.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    figure.savefig(REPORT / "sprt_2025_paths.pdf", metadata={"CreationDate": None})


def main():
    paths, summary = game_paths()
    outcomes = compare_outcomes()
    horizons = compare_horizons()
    operating = simulations(summary.pairs)
    summary.to_csv(REPORT / "sprt_2025_club_results.csv", index=False)
    results = {"open_air_outcome_comparison": outcomes.to_dict("records"),
               "open_air_horizon_comparison": horizons.astype(object).where(horizons.notna(), None).to_dict("records"),
               "simulations": operating}
    (REPORT / "sprt_extension_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draw_replay(paths)
    print(summary.sprt_status.value_counts().to_string())
    print(summary.loc[summary.sprt_status.isin(["higher", "lower"]) | summary.fixed_reject,
                      ["team", "sprt_status", "signal_date", "signal_pair", "signal_eligible_game",
                       "fixed_p_bonferroni", "earlier_mixture_date"]].to_string(index=False))
    print("Open-air outcomes:", outcomes.filter(like="reject").sum().to_dict())
    print("Open-air multi-season:", horizons.filter(like="first").notna().sum().to_dict())


if __name__ == "__main__":
    main()

