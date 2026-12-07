"""Out-of-time series checks and negative-binomial information calculations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from analysis_chronological_replay import estimate_dispersion
from analysis_monitor_calibration import load_replay
from analysis_stadium_changes import RATE_RATIOS, log_factors
from project_report.final_revision_support.forecast_tolerance import DELTAS, SHIFTS
from simulation_adjusted_parks import gamma_multiplier


OUT = Path(__file__).resolve().parent
SEED = 2026120603
INFORMATION_TRIALS = 10_000


def lag_correlation(group):
    blocks = [rows.standardized_residual.to_numpy() for _, rows in group.groupby("home_team")]
    centered = [values - values.mean() for values in blocks if len(values) > 2]
    if not centered:
        return np.nan
    lagged = np.concatenate([values[:-1] for values in centered])
    current = np.concatenate([values[1:] for values in centered])
    return np.corrcoef(lagged, current)[0, 1] if lagged.std() and current.std() else np.nan


def score_rows(group, phi, jitters):
    y, mu = group.observed.to_numpy(), group.prior_league.to_numpy()
    sd = np.sqrt(mu+phi*mu**2)
    dist = nbinom(1/phi, 1/(1+phi*mu)) if phi else poisson(mu)
    scored = group.assign(phi=phi, standardized_residual=(y-mu)/sd,
                          pit=dist.cdf(y-1)+jitters*dist.pmf(y))
    for level in (.90, .95):
        label = str(round(level*100))
        lower, upper = dist.ppf((1-level)/2), dist.ppf((1+level)/2)
        scored[f"covered_{label}"] = (y >= lower) & (y <= upper)
        scored[f"model_coverage_{label}"] = dist.cdf(upper)-dist.cdf(lower-1)
    scored["model_abs_z_over_2"] = dist.cdf(np.ceil(mu-2*sd)-1) + dist.sf(np.floor(mu+2*sd))
    scored["model_abs_z_over_3"] = dist.cdf(np.ceil(mu-3*sd)-1) + dist.sf(np.floor(mu+3*sd))
    return scored


def summarize(group, grouping, key):
    z, p = group.standardized_residual, group.pit
    return {
        "sample": group["sample"].iloc[0], "season": group.season.iloc[0], "outcome": group.metric.iloc[0],
        "model": group.model.iloc[0], "phi": group.phi.iloc[0], "grouping": grouping, "group": key,
        "series": len(group), "series_forecast_mean": group.prior_league.mean(),
        "observed_over_expected": group.observed.sum()/group.prior_league.sum(),
        "z_mean": z.mean(), "z_variance": z.var(ddof=1), "z_q05": z.quantile(.05),
        "z_median": z.median(), "z_q95": z.quantile(.95),
        "z_abs_over_2": z.abs().gt(2).mean(), "z_abs_over_3": z.abs().gt(3).mean(),
        "expected_abs_over_2": group.model_abs_z_over_2.mean(), "expected_abs_over_3": group.model_abs_z_over_3.mean(),
        "pit_mean": p.mean(), "pit_below_05": p.lt(.05).mean(), "pit_above_95": p.gt(.95).mean(),
        "coverage_90": group.covered_90.mean(), "coverage_95": group.covered_95.mean(),
        "discrete_reference_coverage_90": group.model_coverage_90.mean(),
        "discrete_reference_coverage_95": group.model_coverage_95.mean(),
        "within_club_lag_one": lag_correlation(group) if grouping in ("overall", "home_team") else np.nan,
    }


def historical_checks(audit, rng):
    rows, all_series = [], []
    usual = audit.loc[audit.usual_venue & audit.season.isin([2023, 2024])]
    for outcome, subset in usual.groupby("metric", sort=True):
        prior = subset.loc[subset.season.eq(2023)]
        dispersion = estimate_dispersion(prior, "prior_league")
        for year, data in subset.groupby("season"):
            assert data.train_through_year.eq(year-1).all()
            data = data.sort_values(["home_team", "series_complete", "opener", "series_id"])
            jitters = rng.uniform(size=len(data))
            for model, phi in (("negative_binomial", dispersion), ("poisson", 0)):
                scores = score_rows(data, phi, jitters)
                scores["model"] = model
                scores["sample"] = "held_out" if year == 2024 else "dispersion_estimation"
                scores["opener_month"] = scores.opener.dt.month
                scores["forecast_magnitude_quartile"] = pd.qcut(scores.prior_league, 4, labels=[1, 2, 3, 4])
                rows.append(summarize(scores, "overall", "all"))
                for grouping in ("home_team", "opener_month", "forecast_magnitude_quartile"):
                    rows.extend(summarize(group, grouping, key)
                                for key, group in scores.groupby(grouping, observed=True))
                all_series.append(scores)
    pd.DataFrame(rows).to_csv(OUT / "historical_forecast_diagnostics.csv", index=False)
    pd.concat(all_series, ignore_index=True).to_csv(OUT / "historical_forecast_residuals.csv", index=False)


def expected_log_increment(mean, actual, alternative, edge, phi):
    if phi == 0:
        return actual*mean*np.log(alternative/edge) - mean*(alternative-edge)
    return actual*mean*np.log(alternative/edge) - (actual*mean+1/phi)*np.log1p(
        phi*mean*(alternative-edge)/(1+phi*mean*edge)
    )


def information(series, phi, rng):
    affected = series.iloc[np.flatnonzero(series.season.eq(2025))[12]:]
    mu = affected.prior_league.to_numpy()
    threshold = np.log(56_320*len(RATE_RATIOS))
    summary, series_rows = [], []
    for actual in SHIFTS:
        counts = rng.poisson(actual*mu*gamma_multiplier(rng, phi, (INFORMATION_TRIALS, len(mu))))
        for delta in DELTAS:
            edges = np.where(RATE_RATIOS > 1, 1+delta, 1-delta)
            analytic = expected_log_increment(mu[:, None], actual, RATE_RATIOS, edges, phi)
            empirical = log_factors(counts, mu, phi, forecast_tolerance=delta)
            sample_mean = empirical.mean(axis=0)
            cumulative = analytic.cumsum(axis=0)
            best = analytic.mean(axis=0).argmax()
            for i, (alternative, edge) in enumerate(zip(RATE_RATIOS, edges, strict=True)):
                crossings = np.flatnonzero(cumulative[:, i] >= threshold)
                average_per_trial = empirical[:, :, i].mean(axis=1)
                fields = {"actual_multiplier": actual, "delta": delta, "design_multiplier": alternative,
                          "edge_multiplier": edge, "phi": phi, "is_best_mean_growth": i == best}
                summary.append(fields | {
                    "mean_expected_log_growth": analytic[:, i].mean(),
                    "cumulative_expected_log_growth": cumulative[-1, i],
                    "mean_empirical_log_growth": average_per_trial.mean(),
                    "mean_empirical_mc_se": average_per_trial.std(ddof=1)/np.sqrt(INFORMATION_TRIALS),
                    "heuristic_first_series_at_log_6B": crossings[0]+1 if len(crossings) else None,
                    "affected_series": len(mu), "trials": INFORMATION_TRIALS,
                })
                for k, (row, value, total, empirical_mean) in enumerate(
                    zip(affected.itertuples(), analytic[:, i], cumulative[:, i], sample_mean[:, i], strict=True), 1,
                ):
                    series_rows.append(fields | {"affected_series": k, "completion_date": row.series_complete.date(),
                                                  "forecast_mean": row.prior_league, "expected_log_growth": value,
                                                  "cumulative_expected_log_growth": total,
                                                  "empirical_mean_log_growth": empirical_mean})
    pd.DataFrame(summary).to_csv(OUT / "negative_binomial_information.csv", index=False)
    pd.DataFrame(series_rows).to_csv(OUT / "negative_binomial_information_by_series.csv", index=False)


def main():
    audit, streams, dispersions, _, _ = load_replay(Path("output_chronological_park_replay"))
    diagnostic, numerical = [np.random.default_rng(seed) for seed in np.random.SeedSequence(SEED).spawn(2)]
    historical_checks(audit, diagnostic)
    information(streams["KCR", "runs"], dispersions["runs"], numerical)


if __name__ == "__main__":
    main()
