"""Recover complete stopping distributions and conditional split diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_monitor_calibration import matched_log_cutoffs
from project_report.analyze_park_factor_sprt import ALPHA, BETA, draw_counts, first_true
from project_report.analyze_sprt_model_checks import check_observed_splits
from project_report.analyze_top_five_sprt import SEED as ARCHIVE_SEED
from project_report.analyze_top_five_sprt import family_maxima, log_path, terminal_evidence
from project_report.final_revision_support.forecast_tolerance import probability


OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parent / "top_five_sprt_results.json"
LONG = Path("output_historical_park_targets_2017_2026_top_5_opponent_runs")
SEED = 2026120602
TRIALS = 20_000
METHODS = ("sprt", "one_boundary", "fixed_sample")


def stopping_records(record, name, true_factor, counts, cutoffs):
    home, road = counts
    q = record["q_alternative"]
    path = log_path(home, road, q)
    n = path.shape[1]
    lower = first_true(path <= np.log(BETA))
    endpoint = terminal_evidence(home, road, q)
    summaries, curves = [], []
    for regime, cutoff in cutoffs.items():
        sprt_upper = first_true(path >= cutoff[0])
        continuing_upper = first_true(path >= cutoff[1])
        fixed_upper = np.where(endpoint >= cutoff[2], n-1, n)
        for method, first_upper, first_lower, limit in zip(
            METHODS, (sprt_upper, continuing_upper, fixed_upper), (lower, n, n), cutoff, strict=True,
        ):
            reject = first_upper < first_lower
            futile = first_lower < first_upper
            unresolved = ~(reject | futile)
            used = np.minimum(np.minimum(first_upper, first_lower)+1, n)
            fields = {"team": record["team"], "venue": record["venue"], "scenario": name,
                      "true_factor": true_factor, "design_factor": record["historical_pf"],
                      "regime": regime, "method": method, "total_available_pairs": n,
                      "upper_lr": np.exp(limit) if method != "fixed_sample" else None,
                      "raw_endpoint_p_cutoff": np.exp(-limit) if method == "fixed_sample" else None}
            for k in range(1, n+1):
                curves.append(fields | {"completed_pairs": k} | probability(reject & (first_upper < k)))
            outcomes = {"reject": reject, "futility": futile, "unresolved": unresolved}
            outcomes.update({f"reject_by_pair_{k}": reject & (first_upper < k) for k in (5, 10, 20, 30)})
            if method == "sprt":
                late = futile & (first_upper < n)
                outcomes["futility_then_upper_same_cutoff"] = late
                if futile.any():
                    outcomes["later_upper_given_futility"] = late[futile]
                continuing_would_reject = continuing_upper < n
                outcomes["one_boundary_only_at_regime_cutoffs"] = continuing_would_reject & ~reject
                outcomes["sprt_only_at_regime_cutoffs"] = reject & ~continuing_would_reject
                assert np.array_equal(reject | late, first_upper < n)
            for outcome, events in outcomes.items():
                summaries.append(fields | {"outcome": outcome, "mean_pairs": used.mean(),
                                           "median_pairs": np.median(used),
                                           "mean_pairs_mc_se": used.std(ddof=1)/np.sqrt(len(used))}
                                 | probability(events))
    return summaries, curves


def dispersion_tables(archive):
    references = pd.read_csv(LONG / "historical_references.csv")
    paths = pd.read_csv(LONG / "pair_paths.csv")
    long = check_observed_splits(paths, np.random.default_rng(SEED + 1))
    short = pd.DataFrame(archive["observed_split_check"])
    short["venue"] = short.team.map({item["team"]: item["venue"] for item in archive["top_five"]})
    long["venue"] = long.team.map(references.set_index("team").venue).replace({"AT&T Park": "Oracle Park"})
    short["analysis"], long["analysis"] = "combined_runs_2025", "opponent_runs_2017_2026"
    short["completed_pairs"] = short.team.map({item["team"]: item["pairs"] for item in archive["top_five"]})
    long["completed_pairs"] = long.team.map(paths.team.value_counts())
    full = pd.concat([short, long], ignore_index=True)
    full["allocations"] = 20_000
    full["monte_carlo_exceedances"] = np.round(full.conditional_p * 20_001 - 1).astype(int)
    full.to_csv(OUT / "park_dispersion_diagnostics.csv", index=False)
    qstar = references.q_alternative
    q0 = -np.log(2*(1-qstar)) / np.log(qstar/(1-qstar))
    references.assign(zero_growth_home_share=q0, zero_growth_park_factor=100*q0/(1-q0)).to_csv(
        OUT / "sprt_zero_drift_factors.csv", index=False,
        columns=["team", "venue", "reference_home_road_factor", "q_alternative",
                 "zero_growth_home_share", "zero_growth_park_factor"],
    )
    totals = pd.concat([paths.assign(analysis="opponent_runs_2017_2026"),
                       pd.read_csv("output_historical_park_targets_2024_2026_top_5/pair_paths.csv")
                       .query("season == 2025").assign(analysis="combined_runs_2025")])
    totals["paired_runs"] = totals.home_pair_runs + totals.away_pair_runs
    totals = totals.loc[totals.paired_runs.gt(0)]
    totals["beta_binomial_variance_inflation"] = (totals.paired_runs + 16)/17
    totals.groupby("analysis")["beta_binomial_variance_inflation"].describe().to_csv(
        OUT / "gamma_split_variance_reference.csv"
    )


def main():
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    records = archive["top_five"]
    # Reuse the historical draws via the original seed and generation order.
    _, calibration_seed, _, power_seed = np.random.SeedSequence(ARCHIVE_SEED).spawn(4)
    matched = matched_log_cutoffs(family_maxima(records, np.random.default_rng(calibration_seed), "Poisson"))
    recorded = archive["operating_characteristics"]["calibrated_cutoffs"]
    np.testing.assert_allclose([*np.exp(matched[:2]), np.exp(-matched[2])], list(recorded.values()))
    cutoffs = {"analytic": np.repeat(np.log(5/ALPHA), 3), "matched": matched}
    rng, moderate = np.random.default_rng(power_seed), np.random.default_rng(SEED)
    summaries, curves = [], []
    for record in records:
        shape = (TRIALS, record["pairs"])
        factor = record["historical_pf"]
        summary, curve = stopping_records(record, "historical", factor, draw_counts(rng, shape, factor/100, "Poisson"), cutoffs)
        saved = archive["operating_characteristics"]["power"][record["team"]]
        for regime, old in (("analytic", "analytic"), ("matched", "matched")):
            for row, value in zip([row for row in summary if row["regime"] == regime and row["outcome"] == "reject"],
                                  saved[old].values(), strict=True):
                assert row["rate"] == value["rate"], (record["team"], row, value)
        summaries.extend(summary)
        curves.extend(curve)
        factor = 110 if factor > 100 else 100/1.10
        summary, curve = stopping_records(record, "moderate", factor,
                                          draw_counts(moderate, shape, factor/100, "Poisson"), cutoffs)
        summaries.extend(summary)
        curves.extend(curve)
    coors = records[0]
    # Skip the archived PF 110 draw to recover its original PF 120 trials.
    shape = (TRIALS, coors["pairs"])
    draw_counts(rng, shape, 1.10, "Poisson")
    counts = draw_counts(rng, shape, 1.20, "Poisson")
    summary, curve = stopping_records(coors, "coors_pf120", 120, counts, cutoffs)
    summaries.extend(summary)
    curves.extend(curve)
    path = log_path(*counts, coors["q_alternative"])
    futility = first_true(path <= np.log(BETA))
    ranking = pd.read_csv("output_historical_park_targets_2024_2026/historical_references.csv")
    ranking["distance"] = (ranking.reference_home_road_factor - 100).abs()
    ranking = ranking.sort_values(["distance", "team", "venue_id"], ascending=[False, True, True])
    size_check = [{"shortlist_size": size, "coors_true_factor": 120, "coors_upper_lr": size/ALPHA,
                   "tested_clubs_in_rank_order": " ".join(ranking.head(size).team),
                   **probability(first_true(path >= np.log(size/ALPHA)) < futility)}
                  for size in (3, 5, 10, 22)]
    pd.DataFrame(size_check).to_csv(OUT / "coors_shortlist_sensitivity.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "sprt_detection_curves.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "sprt_stopping_summary.csv", index=False)
    dispersion_tables(archive)


if __name__ == "__main__":
    main()
