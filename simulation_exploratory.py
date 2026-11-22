"""Exploratory reference: Monte Carlo checks of 80-pair stopping rules."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binom, binomtest

from sequential_run_pf import DEFAULT_Q_HIGH as Q_HIGH


SEED = 2232025
N_PAIRS = 80
ALPHA = .05
CLIP = 20
LAMBDAS = np.array([.0025, .005, .01, .02, .04])


def simulation_date(pair):
    """Illustrative dates for a fixed 160-game calendar, independent of scores."""
    start, end = date(2025, 3, 27), date(2025, 9, 28)
    return start + timedelta(days=round((2 * pair - 1) * (end - start).days / 159))


def poisson_log_e(home, away):
    h, a = home.cumsum(axis=-1), away.cumsum(axis=-1)
    high, low = np.log(2 * Q_HIGH), np.log(2 * (1 - Q_HIGH))
    return np.logaddexp(high * h + low * a, low * h + high * a) - np.log(2)


def bounded_log_e(home, away):
    """Fixed, equal-weight mixture over both signs and five betting rates."""
    differences = np.minimum(home, CLIP) - np.minimum(away, CLIP)
    sums = differences.cumsum(axis=-1)
    looks = np.arange(1, sums.shape[-1] + 1)
    penalties = looks[:, None] * (CLIP * LAMBDAS) ** 2 / 2
    signed = sums[..., None] * LAMBDAS
    return logsumexp(np.logaddexp(signed - penalties, -signed - penalties), axis=-1) - np.log(2 * len(LAMBDAS))


def stress_cases(rng, shape):
    """Yield a sample and explicit null classification for each stress case."""
    def poisson(mean):
        return rng.poisson(mean, shape)

    means = np.linspace(7, 11, shape[-1])
    yield ("shared predictable drift", poisson(means), poisson(means), True, True,
           "Same deterministic rate for both games in each pair (7 to 11).")
    shared_rate = rng.gamma(2, 4.5, shape)
    yield ("shared Gamma rate", poisson(shared_rate), poisson(shared_rate), True, True,
           "Jointly overdispersed and correlated. Split given total is still binomial.")
    lead, trail = rng.gamma(2, 4.5, shape), rng.gamma(2, 4.5, shape)
    yield ("independent overdispersion", poisson(lead), poisson(trail), False, True,
           "Independent Gamma-Poisson games, identical marginals (mean 9, variance 49.5).")
    common_count = poisson(3)
    yield ("shared count correlation", common_count + poisson(6), common_count + poisson(6), False, True,
           "Shared Poisson(3) run component. Equal Poisson marginals with correlation 1/3.")
    yield ("unbalanced opponents", poisson(10.5), poisson(7.5), False, False,
           "No simulated venue effect. Different strengths make home opponents higher-scoring.")
    home_schedule = np.repeat([7.25, 10.75], shape[-1] // 2)
    away_schedule = home_schedule[::-1]
    yield ("drift with schedule allocation", poisson(home_schedule), poisson(away_schedule), False, False,
           "Opposite early/late rate profiles. Both full-season expected rates equal 9.")
    yield ("uneven home batting advantage", poisson(5.1) + poisson(4.5),
           poisson(4.7) + poisson(4.5), False, False,
           "Listed home offenses gain 0.6 for focal club or 0.2 for road opponents. No simulated venue effect.")

    def regulation(omit_bottom, extend, batting_rate):
        visitor = poisson(.5 * 9)
        host_through_eight = poisson(batting_rate * 8)
        host_ninth = poisson(batting_rate)
        host = host_through_eight + (host_ninth if not omit_bottom else
                                     host_ninth * (host_through_eight <= visitor))
        total = host + visitor
        if extend:
            # Toy extension: once tied, add two 0.8-rate halves until unequal.
            tied = host == visitor
            while tied.any():
                extra_h, extra_a = rng.poisson(.8, (2, int(tied.sum())))
                total[tied] += extra_h + extra_a
                tied[tied] = extra_h == extra_a
        return total

    for name, omit, extend in (("missing bottom ninth", True, False), ("extra innings", False, True),
                               ("missing bottoms and extras", True, True)):
        yield (name, regulation(omit, extend, .5), regulation(omit, extend, .5), False, True,
               "Identical inning rules on both sides. Scores are exchangeable within pairs, "
               "with a toy extension that plays both halves and ignores walk-off truncation.")


def operating_characteristics(label, home, away, ratio, split_null, clipped_null, design):
    rows, timing = [], []
    h, a = home.cumsum(axis=1), away.cumsum(axis=1)
    split = poisson_log_e(home, away)
    clipped = bounded_log_e(home, away)
    # The ordinary two-sided binomial test at p0=.5 uses twice the smaller tail.
    fixed_p = np.minimum(1, 2 * binom.cdf(np.minimum(h, a), h + a, .5))
    end_only = np.zeros(home.shape, dtype=bool)
    end_only[:, -1] = fixed_p[:, -1] <= ALPHA
    methods = {
        "paired e >= 20": split >= np.log(20),
        "paired e >= 600": split >= np.log(600),
        "clipped mean e >= 20": clipped >= np.log(20),
        "paired fixed end p <= .05": end_only,
        "invalid repeated fixed p <= .05": fixed_p <= ALPHA,
    }
    n = len(home)
    for method, crossing in methods.items():
        rejected = crossing.any(axis=1)
        indices = np.flatnonzero(rejected)
        first = crossing[rejected].argmax(axis=1)
        k = len(indices)
        lower, upper = binomtest(k, n).proportion_ci(method="wilson")
        directions = np.sign(h[indices, first] - a[indices, first])
        if method.startswith("clipped"):
            d = (np.minimum(home, CLIP) - np.minimum(away, CLIP)).cumsum(axis=1)
            directions = np.sign(d[indices, first])
        median_pair = int(np.ceil(np.median(first + 1))) if k else None
        wrong = int((directions == -np.sign(ratio - 1)).sum()) if ratio is not None and ratio != 1 else None
        rows.append({
            "scenario": label, "method": method, "design": design, "simulations": n, "pairs": N_PAIRS,
            "conditional_binomial_null": split_null, "conditional_clipped_mean_null": clipped_null,
            "fixed_end_binomial_null": split_null or label == "drift with schedule allocation",
            "generating_rate_ratio": ratio, "observed_pooled_ratio": home.mean() / away.mean(),
            "ever_rejected": k, "rejection_fraction": k / n, "mc_95_low": lower, "mc_95_high": upper,
            "right_censored": n - k, "median_first_pair_given_rejection_rounded_up": median_pair,
            "median_first_games_on_balanced_calendar": 2 * median_pair if median_pair else None,
            "median_first_date_on_synthetic_calendar": simulation_date(median_pair) if median_pair else None,
            "first_crossing_higher": int((directions > 0).sum()), "first_crossing_lower": int((directions < 0).sum()),
            "false_direction_count": wrong, "false_direction_fraction_of_rejections": wrong / k if k and wrong is not None else None,
        })
        for pair, count in enumerate(np.bincount(first + 1, minlength=N_PAIRS + 1)[1:], start=1):
            timing.append({"scenario": label, "method": method, "pair": pair,
                           "eligible_games_on_balanced_calendar": 2 * pair,
                           "synthetic_calendar_date": simulation_date(pair), "first_crossings": count,
                           "right_censored_at_pair_80": n - k if pair == N_PAIRS else 0})
    return rows, timing


def run_simulation(n, output):
    rng = np.random.default_rng(SEED)
    shape = (n, N_PAIRS)
    rows, timing = [], []
    for r in (.9, 1., 1.1, 1.2, 1.3):
        home, away = rng.poisson(9 * r, shape), rng.poisson(9, shape)
        stats, dates = operating_characteristics(f"ideal ratio {r:g}", home, away, r, r == 1, r == 1,
                                                 "Independent Poisson game totals with road mean 9.")
        rows.extend(stats)
        timing.extend(dates)
    for label, home, away, split_null, clipped_null, design in stress_cases(rng, shape):
        stats, dates = operating_characteristics(label, home, away, None, split_null, clipped_null, design)
        rows.extend(stats)
        timing.extend(dates)
    summary = pd.DataFrame(rows).assign(seed=SEED)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "simulation_operating_characteristics.csv", index=False)
    pd.DataFrame(timing).to_csv(output / "simulation_first_crossings.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 5.1), layout="constrained")
    for label, group in summary[summary.scenario.str.startswith("ideal ratio")].groupby("method", sort=False):
        center = group.rejection_fraction.to_numpy()
        ax.errorbar(group.generating_rate_ratio, center, fmt="o-", capsize=3, label=label,
                    yerr=[np.maximum(0, center - group.mc_95_low), np.maximum(0, group.mc_95_high - center)])
    ax.axhline(.05, color="gray", lw=1, ls=":", label="Nominal single-club .05")
    ax.axvline(1, color="gray", lw=1, ls="--")
    ax.set(xlabel="True home/road rate ratio", ylabel="Fraction of seasons rejecting by pair 80", ylim=(-.025, 1.025),
           title=f"Simulated 2025-length seasons | {n:,} per ratio, 95% Monte Carlo intervals\n"
                 "Independent Poisson game totals, road mean 9, null ratio 1")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(output / "simulation_power.png", dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--output-dir", type=Path, default=Path("output_2025_exploratory"))
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    table = run_simulation(args.replicates, args.output_dir)
    print(table[table.method.eq("paired e >= 20")][
        ["scenario", "rejection_fraction", "mc_95_low", "mc_95_high"]].to_string(index=False))
