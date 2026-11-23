"""Calibrate the adjusted monitoring design on the three historical schedules."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit
from scipy.stats import binomtest, false_discovery_control, t

from analysis_fixed_park_targets import season_rate_model
from analysis_historical_park_targets import REFERENCE_SEASONS
from analysis_open_air import FAMILY_ALPHA
from analysis_statcast_park_targets import PARK_COUNT, bh_monitoring_p_values


HISTORICAL_LOOKS = ("2021-06-30", "2021-08-31", "2021-10-03", "2022-06-30", "2022-08-31", "2022-10-05",
                    "2023-06-30", "2023-08-31", "2023-10-04")
SEED = 2212023
SHARED_SERIES_VARIANCE = .02


def aggregate_matrix(labels):
    codes = pd.factorize(labels, sort=True)[0]
    return codes, csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))


def grouped_test(games, response, sign, expected_column="expected_opponent_runs"):
    """Vectorized profile fit and sandwich test for independent simulated replays."""
    home = games.home_away.eq("Home").to_numpy()
    exp = games[expected_column].to_numpy()
    year, year_sum = aggregate_matrix(games.season)
    series = pd.MultiIndex.from_frame(games[["season", "series_id"]])
    _, series_sum = aggregate_matrix(series)
    groups = series_sum.shape[0]
    df = min(series[home].nunique(), series[~home].nunique()) - 1
    h_exp, a_exp = year_sum @ (exp * home), year_sum @ (exp * ~home)
    totals = year_sum @ response
    home_count = response[home].sum(axis=0)
    beta = np.zeros(response.shape[1])
    log_exposure_ratio = np.log(h_exp / a_exp)[:, None]
    for _ in range(16):
        share = expit(log_exposure_ratio + beta)
        information = (totals * share * (1-share)).sum(axis=0)
        step = (home_count - (totals * share).sum(axis=0)) / information
        if np.max(np.abs(step)) < 1e-10:
            break
        beta += step
    else:
        raise RuntimeError("Historical calibration fit failed to converge")
    multiplier = np.exp(beta)
    road_rate = totals / (a_exp[:, None] + h_exp[:, None] * multiplier)
    fitted = exp[:, None] * road_rate[year] * np.where(home[:, None], multiplier, 1.)
    score = series_sum @ ((home[:, None] - share[year]) * (response - fitted))
    correction = groups / (groups - 1) * (len(games) - 1) / (len(games) - len(h_exp) - 1)
    se = np.sqrt(correction * (score**2).sum(axis=0)) / information
    return t.sf(sign * beta / se, df)


def run_calibration(output, replicates):
    rng = np.random.default_rng(SEED)
    analysis = json.loads((output / "analysis_settings.json").read_text(encoding="utf-8"))
    metric = analysis.get("metric", "runs")
    multiplicity = analysis.get("multiplicity", "bonferroni")
    count_column, expected_column = f"{metric}_against", f"expected_opponent_{metric}"
    references = pd.read_csv(output / "historical_adjusted_references.csv").head(PARK_COUNT)
    games = pd.read_csv(output / "focal_game_expectations.csv")
    games = games.loc[games.season.isin(REFERENCE_SEASONS)].reset_index(drop=True)
    games["home"] = games.home_away.eq("Home")
    exp = games[expected_column]
    total_by_side = games.groupby(["season", "team", "home"])[[expected_column, count_column]].transform("sum")
    fitted = exp * total_by_side[count_column] / total_by_side[expected_column]
    marginal_variance = max(0., float((((games[count_column] - fitted) / fitted)**2 - 1/fitted).mean()))
    score_variance = max(0., (1 + marginal_variance) / (1 + SHARED_SERIES_VARIANCE) - 1)
    total_by_year = games.groupby(["season", "team"])[[expected_column, count_column]].transform("sum")
    null_mean = (exp * total_by_year[count_column] / total_by_year[expected_column]).to_numpy()
    series, series_sum = aggregate_matrix(pd.MultiIndex.from_frame(games[["season", "series_id"]]))
    focal = references.iloc[len(references)//2]
    sign = 1 if focal.alternative_direction == "higher" else -1
    signal = np.where(games.team.eq(focal.team) & games.home, 1.2**sign, 1.)
    true_effect = 100 * 1.2**sign
    results = []
    for scenario, means in (("all five neutral", null_mean), ("one nonneutral park", null_mean * signal)):
        shared = rng.gamma(1/SHARED_SERIES_VARIANCE, SHARED_SERIES_VARIANCE, (series_sum.shape[0], replicates))[series]
        if score_variance > 0:
            shared *= rng.gamma(1/score_variance, score_variance, (len(games), replicates))
        simulated = rng.poisson(means[:, None] * shared)
        all_p = []
        for ref in references.itertuples(index=False):
            ref_sign = 1 if ref.alternative_direction == "higher" else -1
            p = []
            for cutoff in HISTORICAL_LOOKS:
                mask = games.team.eq(ref.team) & games.date.le(cutoff)
                through = games.loc[mask]
                scores = through[count_column].to_numpy()[:, None]
                beta, se, _, df = season_rate_model(through, through[expected_column], count_column)
                np.testing.assert_allclose(grouped_test(through, scores, ref_sign, expected_column), t.sf(ref_sign*beta/se, df), rtol=1e-8)
                p.append(grouped_test(through, simulated[mask], ref_sign, expected_column))
            all_p.append(p)
        p = np.array(all_p)
        if multiplicity == "bh":
            _, adjusted = bh_monitoring_p_values(p)
            monitoring = adjusted <= FAMILY_ALPHA
            final = false_discovery_control(p[:, -1], axis=0, method="bh") <= FAMILY_ALPHA
        else:
            monitoring = p <= FAMILY_ALPHA / (len(references) * len(HISTORICAL_LOOKS))
            final = p[:, -1] <= FAMILY_ALPHA / len(references)
        if scenario == "all five neutral":
            metrics = {"false_alarm_any_park_monitoring": monitoring.any(axis=(0,1)), "false_alarm_any_park_endpoint": final.any(axis=0)}
        else:
            idx = references.team.tolist().index(focal.team)
            metrics = {"detect_focal_park_monitoring": monitoring[idx].any(axis=0), "detect_focal_park_endpoint": final[idx]}
            if multiplicity == "bh":
                for suffix, selected in [("monitoring", monitoring[:, -1]), ("endpoint", final)]:
                    discoveries = selected.sum(axis=0)
                    fdp = (discoveries - selected[idx]) / np.maximum(1, discoveries)
                    error = float(fdp.mean())
                    margin = 1.96 * float(fdp.std(ddof=1)) / np.sqrt(replicates) if replicates > 1 else np.nan
                    results.append({"scenario": scenario, "metric": f"false_discovery_rate_{suffix}", "events": None,
                                    "replicates": replicates, "fraction": error,
                                    "mc_95_low": max(0., error - margin) if np.isfinite(margin) else np.nan,
                                    "mc_95_high": min(1., error + margin) if np.isfinite(margin) else np.nan})
        for calibration_metric, events in metrics.items():
            k = int(events.sum())
            interval = binomtest(k, replicates).proportion_ci(method="wilson")
            results.append({"scenario": scenario, "metric": calibration_metric, "events": k, "replicates": replicates,
                            "fraction": k/replicates, "mc_95_low": interval.low, "mc_95_high": interval.high})
    result = pd.DataFrame(results)
    result.to_csv(output / "monitoring_calibration.csv", index=False)
    settings = {"calendar_years": REFERENCE_SEASONS, "seed": SEED, "looks": HISTORICAL_LOOKS, "metric": metric, "multiplicity": multiplicity,
                "focal_venue": focal.venue, "focal_factor_in_power_scenario": true_effect,
                "series_gamma_variance": SHARED_SERIES_VARIANCE, "individual_gamma_variance": score_variance,
                "assumptions": "Fixed adjusted exposures and schedules. Simulate overdispersed Poisson scores with a shared series shock. Both monitored and endpoint models are refit in every replicate. Calibration conditional on the fitted neutral game means."}
    (output / "calibration_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output_statcast_park_targets_2024_2026"))
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    print(run_calibration(args.output_dir, args.replicates).to_string(index=False))
