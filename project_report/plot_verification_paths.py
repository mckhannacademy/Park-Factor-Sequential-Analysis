"""Plot the archived likelihood-ratio paths reviewed in report_verification.md."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
SHORT = ROOT / "output_historical_park_targets_2024_2026_top_5"
LONG = ROOT / "output_historical_park_targets_2017_2026_top_5_opponent_runs"
COLORS = {"COL": "#155582", "SDP": "#aa4526", "BOS": "#296a54", "NYM": "#73528e",
          "KCR": "#8a6516", "SFG": "#296a54", "LAD": "#73528e", "LAA": "#8a6516"}
UPPER = 100.0
LARGER_FAMILY = 440.0
FUTILITY = 0.20
DIAGNOSTIC = (0, (4, 2.2))


def format_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e2e6eb", linewidth=0.65)
    axis.set_axisbelow(True)


def boundary(axis, value, linestyle):
    axis.axhline(np.log10(value), color="#555a63", linestyle=linestyle, linewidth=0.9)


def marker(axis, row, value, color, shape="o"):
    axis.scatter(row.date, value, s=32, marker=shape, color=color, edgecolors="white",
                 linewidths=0.7, zorder=5)


def annotation(axis, row, value, label, offset):
    axis.annotate(
        label, (row.date, value), xytext=offset, textcoords="offset points",
        ha="left" if offset[0] >= 0 else "right",
        va="bottom" if offset[1] >= 0 else "top", fontsize=7.6,
        arrowprops={"arrowstyle": "-", "color": "#555a63", "lw": 0.75, "shrinkB": 3},
    )


def plot_short(output):
    paths = pd.read_csv(SHORT / "pair_paths.csv", parse_dates=["date"])
    report = json.loads((REPORT / "top_five_sprt_results.json").read_text(encoding="utf-8"))
    figure, (main, zoom) = plt.subplots(1, 2, figsize=(7.6, 3.6), width_ratios=(3.1, 1.45))
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.31, top=0.87, wspace=0.33)
    clubs = []
    for record in report["top_five"]:
        team = record["team"]
        group = paths.loc[paths.team.eq(team) & paths.season.eq(2025)].sort_values("season_pair").reset_index(drop=True)
        y = group.season_log_e_value / np.log(10)
        stop = record["sprt_2025"]["pair"] or len(group)
        color = COLORS[team]
        line, = main.plot(group.date.iloc[:stop], y.iloc[:stop], color=color, lw=1.5, label=record["venue"])
        clubs.append(line)
        if record["sprt_2025"]["pair"] is not None:
            marker(main, group.iloc[stop - 1], y.iloc[stop - 1], color)
        if team == "COL":
            higher = record["full_eligible_cutoff_2025"]["pair"]
            if not (stop < higher and y.iloc[stop - 1] >= np.log10(UPPER)
                    and y.iloc[higher - 1] >= np.log10(LARGER_FAMILY)):
                raise ValueError("Archived Coors path does not agree with the two crossings.")
            for axis in (main, zoom):
                axis.plot(group.date.iloc[stop - 1:higher], y.iloc[stop - 1:higher],
                          color=color, linestyle=DIAGNOSTIC, lw=2)
                marker(axis, group.iloc[higher - 1], y.iloc[higher - 1], color, "D")
            zoom.plot(group.date.iloc[:stop], y.iloc[:stop], color=color, lw=1.7)
            marker(zoom, group.iloc[stop - 1], y.iloc[stop - 1], color)
            annotation(zoom, group.iloc[stop - 1], y.iloc[stop - 1], "Apr 10", (10, -19))
            annotation(zoom, group.iloc[higher - 1], y.iloc[higher - 1], "Apr 19", (-9, 17))
    for axis in (main, zoom):
        format_axis(axis)
        boundary(axis, UPPER, "-")
        boundary(axis, LARGER_FAMILY, "--")
        boundary(axis, FUTILITY, ":")
    main.set(title="Five-park replay", ylabel=r"$\log_{10}$ likelihood ratio",
             xlabel="Pair completion date in 2025", ylim=(-1.05, 3.55))
    main.xaxis.set_major_locator(mdates.MonthLocator())
    main.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    zoom.set(title="Coors Field in April", xlim=(pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-23")),
             ylim=(-1.05, 3.75))
    zoom.set_xticks(pd.to_datetime(["2025-04-04", "2025-04-11", "2025-04-18"]), ["Apr 4", "Apr 11", "Apr 18"])
    figure.legend(handles=clubs, loc="lower center", bbox_to_anchor=(0.53, 0.105), ncol=5,
                  frameon=False, handlelength=1.75, columnspacing=1.1)
    legend = [
        Line2D([0], [0], color="#555a63", label="Reject at 100"),
        Line2D([0], [0], color="#555a63", linestyle="--", label="Reject at 440"),
        Line2D([0], [0], color="#555a63", linestyle=":", label="Futility at 0.20"),
        Line2D([0], [0], color=COLORS["COL"], linestyle=DIAGNOSTIC,
               label="Coors continuation after formal stop"),
    ]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.53, 0.025),
                  ncol=4, frameon=False, handlelength=1.8, columnspacing=1.1)
    figure.savefig(output, metadata={"CreationDate": None})
    plt.close(figure)


def plot_long(output):
    paths = pd.read_csv(LONG / "pair_paths.csv", parse_dates=["date"])
    figure, axes = plt.subplots(3, 2, figsize=(7.6, 6.8))
    figure.subplots_adjust(left=0.085, right=0.975, bottom=0.17, top=0.91, wspace=0.25, hspace=0.55)
    venues = {"COL": "Coors Field", "SFG": "Oracle Park", "LAD": "Dodger Stadium",
              "SDP": "Petco Park", "LAA": "Angel Stadium"}
    zoom = axes.ravel()[-1]
    for axis, (team, label) in zip(axes.ravel()[:5], venues.items(), strict=True):
        data = paths.loc[paths.team.eq(team)].sort_values("holdout_pair").reset_index(drop=True)
        y = data.holdout_log_e_value.to_numpy() / np.log(10)
        upper = np.flatnonzero(y >= np.log10(UPPER))
        lower = np.flatnonzero(y <= np.log10(FUTILITY))
        color = COLORS[team]
        reject = int(upper[0]) if upper.size else None
        stop = len(data) if reject is None else reject + 1
        axis.plot(data.date.iloc[:stop], y[:stop], color=color, lw=1.5)
        if reject is None:
            detail = "No rejection"
        else:
            axis.plot(data.date.iloc[reject:], y[reject:], color=color, linestyle=DIAGNOSTIC, lw=1.15)
            marker(axis, data.iloc[reject], y[reject], color)
            detail = "First rejection " + data.iloc[reject].date.strftime("%b %d, %Y").replace(" 0", " ")
        if lower.size and (reject is None or lower[0] < reject):
            marker(axis, data.iloc[lower[0]], y[lower[0]], color, "v")
        if team in ("SFG", "LAD"):
            final = 10 ** y[-1]
            axis.annotate(f"Final LR {final:.2g}", (data.date.iloc[-1], y[-1]), xytext=(-7, 5),
                          textcoords="offset points", ha="right", va="bottom", fontsize=7.3,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
        axis.set_title(f"{label}  |  {detail}", loc="left", fontsize=8.8)
        axis.set_xlim(pd.Timestamp("2017-01-01"), pd.Timestamp("2027-02-01"))
        axis.set_ylim(min(-1.5, y.min() - .72), max(2.8, y.max() + .6))
        axis.xaxis.set_major_locator(mdates.YearLocator(3))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if team == "SDP":
            close = data.date.le("2018-04-20").sum()
            zoom.plot(data.date.iloc[:stop], y[:stop], color=color, lw=1.55)
            zoom.plot(data.date.iloc[reject:close], y[reject:close], color=color, lw=1.35, linestyle=DIAGNOSTIC)
            marker(zoom, data.iloc[lower[0]], y[lower[0]], color, "v")
            marker(zoom, data.iloc[reject], y[reject], color)
            annotation(zoom, data.iloc[lower[0]], y[lower[0]], "May 16, 2017\nFutility", (14, 17))
            annotation(zoom, data.iloc[reject], y[reject], "Apr 9, 2018\nFirst rejection", (-10, 10))
            zoom.set(xlim=(pd.Timestamp("2017-03-01"), pd.Timestamp("2018-04-28")),
                     ylim=(min(-1.9, y[:close].min() - 0.55), max(3.15, y[:close].max() + 0.5)))
    zoom.set_title("Petco Park  |  First crossings", loc="left", fontsize=8.8)
    zoom.set_xticks(pd.to_datetime(["2017-04-01", "2017-10-01", "2018-04-01"]),
                    ["Apr 2017", "Oct 2017", "Apr 2018"])
    for axis in axes.ravel():
        format_axis(axis)
        boundary(axis, UPPER, "--")
        boundary(axis, FUTILITY, ":")
    figure.supylabel(r"$\log_{10}$ likelihood ratio", x=0.025, y=0.54)
    figure.supxlabel("Completed-pair date. Vertical ranges vary by panel.", y=0.115, fontsize=8.6)
    legend = [
        Line2D([0], [0], color="#394554", lw=1.5, label="One-boundary path before rejection"),
        Line2D([0], [0], color="#394554", linestyle=DIAGNOSTIC, label="Diagnostic after rejection"),
        Line2D([0], [0], color="#555a63", linestyle="--", marker="o", markersize=4, label="Reject at 100"),
        Line2D([0], [0], color="#555a63", linestyle=":", marker="v", markersize=4,
               label="Futility at 0.20 in the two-boundary comparison"),
    ]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.54, 0.022),
                  frameon=False, ncol=2, handlelength=2.1)
    figure.savefig(output, metadata={"CreationDate": None})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    plot_short(args.output_dir / "top_five_sprt_paths_verified.pdf")
    plot_long(args.output_dir / "opponent_runs_ten_season_paths.pdf")


if __name__ == "__main__":
    main()
