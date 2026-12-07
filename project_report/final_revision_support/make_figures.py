"""Make vector figures from the supporting numerical outputs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from project_report.final_revision_support.forecast_tolerance import OUT


BLUE, ORANGE, GREEN, PURPLE = "#216893", "#b64830", "#317358", "#704a88"
PROFILE_LINES = {"exact": ("Exact forecast", BLUE, "-"), "minus_5": ("−5% forecast error", PURPLE, "--"),
                 "plus_5": ("+5% forecast error", ORANGE, "-"), "drift_minus_5_to_plus_5": ("−5% to +5% drift", GREEN, ":")}
METHOD_LINES = {"sprt": ("Two boundaries", BLUE, "-"),
                "one_boundary": ("One boundary", ORANGE, "--"), "fixed_sample": ("Fixed sample", GREEN, ":")}


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def style(axis, probability=True, tolerance=True):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.20)
    axis.set_axisbelow(True)
    if probability:
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if tolerance:
        axis.set_xticks([0, 1, 2.5, 5, 7.5])


def curve(axis, rows, x, label, color, linestyle="-", band=True):
    axis.plot(rows[x], rows.rate, color=color, linestyle=linestyle, lw=1.65, label=label)
    if band:
        axis.fill_between(rows[x], rows.wilson_low, rows.wilson_high, color=color, alpha=.11, linewidth=0)


def save(figure, name, preview_dir):
    figure.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    if preview_dir is not None:
        figure.savefig(preview_dir / f"{name}.png", dpi=135)
    plt.close(figure)


def tolerance_sensitivity(preview_dir):
    alarm = read("forecast_tolerance_sensitivity").assign(tolerance=lambda d: 100*d.delta)
    power = read("forecast_tolerance_power").query("outcome == 'detected_by_final'").assign(tolerance=lambda d: 100*d.delta)
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharex=True, layout="constrained")
    for j, (policy, title) in enumerate((("analytic", "Common cutoff of 56,320"), ("calibrated", "Separately calibrated cutoffs"))):
        for profile, (label, color, linestyle) in PROFILE_LINES.items():
            curve(axes[0, j], alarm.query("policy == @policy and profile == @profile"), "tolerance", label, color, linestyle)
        axes[0, j].axhline(.05, color="#999999", linestyle="--", lw=.7)
        axes[0, j].set(title=title, ylim=(0, .10))
        for shift, color, linestyle in [(1.10, GREEN, ":"), (1.20, BLUE, "-"), (1.30, ORANGE, "--")]:
            curve(axes[1, j], power.query("policy == @policy and scoring_multiplier == @shift"), "tolerance",
                  f"+{round(100*(shift-1))}% shift", color, linestyle)
        axes[1, j].set(xlabel="Forecast tolerance (%)", ylim=(0, 1))
        for ax in axes[:, j]:
            style(ax)
    axes[0, 0].set_ylabel("Family alarm probability")
    axes[1, 0].set_ylabel("Detection by final series")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=7, ncol=2)
    axes[1, 0].legend(loc="upper right", frameon=False, fontsize=7)
    save(figure, "forecast_tolerance_sensitivity", preview_dir)


def tolerance_curves(preview_dir):
    data = read("forecast_tolerance_power_curves").query("scoring_multiplier == 1.20")
    cases = read("forecast_tolerance_case_replays").assign(tolerance=lambda d: 100*d.delta)
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), layout="constrained")
    for j, (policy, title) in enumerate((("analytic", "Common cutoff of 56,320"), ("calibrated", "Separately calibrated cutoffs"))):
        for delta, color, linestyle in [(0., BLUE, "-"), (.025, GREEN, "--"), (.05, ORANGE, ":"), (.075, PURPLE, "-.")]:
            curve(axes[0, j], data.query("policy == @policy and delta == @delta"), "affected_series",
                  f"{100*delta:g}% tolerance", color, linestyle)
        axes[0, j].set(title=title, xlabel="Affected home series", ylim=(0, .5))
        style(axes[0, j], tolerance=False)
    axes[0, 0].set_ylabel("Cumulative detection")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7, ncol=2)
    for j, venue in enumerate(("Camden Yards", "Sutter Health Park")):
        ax = axes[1, j]
        for policy, label, color, linestyle in [("analytic", "Common cutoff", BLUE, "-"),
                                                ("calibrated", "Calibrated cutoff", ORANGE, "--")]:
            subset = cases.query("venue == @venue and policy == @policy")
            ax.plot(subset.tolerance, subset.maximum_over_threshold, marker="o", markersize=3, lw=1.5,
                    label=label, color=color, linestyle=linestyle)
        ax.axhline(1, color="#555555", lw=.8, linestyle=":")
        ax.set(title=venue, yscale="log", xlabel="Forecast tolerance (%)")
        style(ax, probability=False)
    axes[1, 0].set_ylabel("Peak statistic / cutoff")
    axes[1, 1].legend(loc="best", frameon=False, fontsize=7)
    save(figure, "forecast_tolerance_detection_curves", preview_dir)


def information_figure(preview_dir):
    data = read("negative_binomial_information").query("is_best_mean_growth").assign(tolerance=lambda d: 100*d.delta)
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True, layout="constrained")
    for axis, direction in zip(axes, ("Increase", "Decrease"), strict=True):
        subset = data.loc[data.actual_multiplier.gt(1) if direction == "Increase" else data.actual_multiplier.lt(1)]
        for (ratio, rows), color, line in zip(subset.groupby("actual_multiplier"), (BLUE, ORANGE, GREEN),
                                            ("-", "--", ":"), strict=True):
            axis.plot(rows.tolerance, rows.mean_expected_log_growth, lw=1.8, color=color, linestyle=line,
                      marker="o", markersize=3, label=f"{100*(ratio-1):+.0f}%")
        axis.axhline(0, color="#555555", lw=.8)
        axis.set(title=f"{direction} in scoring mean", xlabel="Forecast tolerance (%)")
        style(axis, probability=False)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Mean log increment, best component")
    save(figure, "negative_binomial_information", preview_dir)


def historical_figure(preview_dir):
    frame = read("historical_forecast_residuals").query("sample == 'held_out'")
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 5), layout="constrained")
    for i, (outcome, label) in enumerate((("runs", "Runs"), ("home_runs", "Home runs"))):
        data = frame.query("metric == @outcome")
        for model, name, color in [("poisson", "Poisson", ORANGE), ("negative_binomial", "Negative binomial", BLUE)]:
            axes[i, 0].hist(data.loc[data.model.eq(model), "pit"], bins=np.linspace(0, 1, 11), density=True,
                            histtype="step", lw=1.6, color=color, label=name)
        axes[i, 0].axhline(1, color="#555555", lw=.8, linestyle=":")
        axes[i, 0].set(title=f"{label} | randomized PIT", ylabel="Density", xlim=(0, 1), ylim=(0, 2.5))
        residuals = data.query("model == 'negative_binomial'")
        for month, group in residuals.groupby("opener_month"):
            axes[i, 1].scatter(group.prior_league, group.standardized_residual, s=8, alpha=.32, color=BLUE,
                               edgecolors="none")
        axes[i, 1].axhline(0, color="#555555", lw=.8)
        for bound in (-2, 2):
            axes[i, 1].axhline(bound, color="#777777", lw=.7, linestyle=":")
        axes[i, 1].set(title=f"{label} | negative-binomial residuals", ylabel="Standardized residual")
        for axis in axes[i]:
            style(axis, probability=False, tolerance=False)
    axes[0, 0].legend(loc="upper center", ncol=2, frameon=False, fontsize=7)
    axes[1, 0].set_xlabel("Predictive quantile")
    axes[1, 1].set_xlabel("Predicted count per series")
    save(figure, "historical_forecast_diagnostics", preview_dir)


def sprt_figure(preview_dir):
    data = read("sprt_detection_curves")
    figure, axes = plt.subplots(3, 2, figsize=(7.4, 6.15), sharey=True, layout="constrained")
    panels = [("COL", "historical", "Coors: historical effect (141.2)"),
              ("COL", "coors_pf120", "Coors: factor 120"),
              ("BOS", "moderate", "Fenway: factor 110")]
    for i, (team, scenario, label) in enumerate(panels):
        for j, (regime, title) in enumerate((("analytic", "Analytic cutoffs"), ("matched", "Matched simulated error"))):
            ax = axes[i, j]
            rows = data.query("team == @team and scenario == @scenario and regime == @regime")
            for method, (name, color, line) in METHOD_LINES.items():
                p = rows.loc[rows.method.eq(method)]
                if method == "fixed_sample":
                    ax.step(p.completed_pairs, p.rate, where="post", label=name, lw=1.8, color=color, linestyle=line)
                    ax.scatter(p.completed_pairs.iloc[-1], p.rate.iloc[-1], color=color, s=15)
                else:
                    curve(ax, p, "completed_pairs", name, color, line, band=False)
            ax.set(title=f"{title}\n{label}" if i == 0 else label, ylim=(0, 1.04))
            style(ax, tolerance=False)
        axes[i, 0].set_ylabel("Cumulative rejection")
    for ax in axes[-1]:
        ax.set_xlabel("Completed game pairs")
    axes[0, 1].legend(frameon=False, fontsize=7, loc="lower right")
    save(figure, "sprt_detection_curves", preview_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.2, "pdf.fonttype": 42})
    for plot in (tolerance_sensitivity, tolerance_curves, information_figure, historical_figure, sprt_figure):
        plot(args.preview_dir)


if __name__ == "__main__":
    main()
