"""Plot the paired game replays and simulation results as vector PDFs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from project_report.final_revision_support.opponent_matching.pairing_analysis import METHODS, OUT


TEAMS = {"COL":"Coors Field","SDP":"Petco Park","BOS":"Fenway Park","NYM":"Citi Field","KCR":"Kauffman Stadium"}
COLORS = {METHODS[0]:"#216893", METHODS[1]:"#777777", METHODS[2]:"#b64830"}
LABELS = {METHODS[0]:"Chronological", METHODS[1]:"Chronological on retained games", METHODS[2]:"Opponent matched"}
CORE = (METHODS[0],METHODS[2])


def read(name, dates=None):
    return pd.read_csv(OUT/f"{name}.csv",parse_dates=dates)


def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#e6e7e9",linewidth=.7)
    ax.set_axisbelow(True)


def date_ticks(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def save(fig,name,preview_dir):
    fig.savefig(OUT/f"{name}.pdf",metadata={"CreationDate":None})
    if preview_dir is not None:
        fig.savefig(preview_dir/f"{name}.png",dpi=145)
    plt.close(fig)


def dispersion_plot(preview):
    data = read("common_sample_dispersion").pivot(index="team",columns="pairing",values="pearson_dispersion")
    data = data.reindex(TEAMS)
    fig,ax = plt.subplots(figsize=(6.9,3.4),layout="constrained")
    y = np.arange(len(data))
    for i,(_,row) in enumerate(data.iterrows()):
        ax.hlines(i,min(row),max(row),color="#c3c5ca",linewidth=1.3)
    for method,marker in zip(METHODS,("o","s","D"),strict=True):
        ax.scatter(data[method],y,s=43,facecolor=COLORS[method],marker=marker,edgecolor="white",
                   linewidth=.45,label=LABELS[method],zorder=3)
    ax.axvline(1,color="#6f737a",linestyle=":",linewidth=1)
    ax.set(yticks=y,yticklabels=list(TEAMS.values()),xlim=(.91,3.14),xlabel="Fitted Pearson dispersion")
    ax.invert_yaxis()
    style(ax)
    ax.legend(loc="lower center",bbox_to_anchor=(.48,1),ncol=3,frameon=False,fontsize=8,handletextpad=.3)
    save(fig,"pairing_dispersion_comparison",preview)


def availability_plot(preview):
    data = read("opponent_matched_pairs",["release_date"])
    fig,axes = plt.subplots(1,2,figsize=(7.5,3.15),sharey=True,layout="constrained")
    start,end = pd.Timestamp("2025-03-27"),pd.Timestamp("2025-09-28")
    for team,ax in zip(("COL","BOS"),axes,strict=True):
        for method in CORE:
            frame = data.query("team==@team and pairing==@method")
            dates = [start,*frame.release_date,end]
            available = np.r_[0,frame.season_pair,len(frame)]
            ax.step(dates,available,where="post",color=COLORS[method],label=LABELS[method],linewidth=1.7)
        ax.set(title=TEAMS[team],xlabel="2025 completion date",xlim=(start,end),ylim=(0,65))
        date_ticks(ax)
        style(ax)
    axes[0].set_ylabel("Pairs released")
    axes[1].legend(loc="upper left",frameon=False,fontsize=8)
    save(fig,"pairing_observation_availability",preview)


def add_paths(ax,data,team):
    for method in CORE:
        subset = data.query("team==@team and pairing==@method").copy()
        y = subset.log_lr/np.log(10)
        still_running = ~subset.retrospective_after_sprt_stop
        passed = np.flatnonzero(still_running)
        stop = passed[-1]
        color = COLORS[method]
        ax.plot(subset.release_date.iloc[:stop+1],y.iloc[:stop+1],color=color,lw=1.5)
        if not still_running.all():
            ax.plot(subset.release_date.iloc[stop:],y.iloc[stop:],color=color,linestyle="--",lw=1.05,alpha=.70)
            shape = "o" if y.iloc[stop]>=2 else "v"
            ax.scatter(subset.release_date.iloc[stop],y.iloc[stop],color=color,marker=shape,
                       s=24,edgecolor="white",linewidth=.35,zorder=4)
    ax.axhline(2,color="#555555",linewidth=.8,linestyle=":")
    ax.axhline(np.log10(.20),color="#555555",linewidth=.8,linestyle=":")
    style(ax)


def paths_plot(preview):
    data = read("opponent_matched_likelihood_paths",["release_date"]).query("design=='A'")
    fig,axes = plt.subplots(3,2,figsize=(7.5,6.4),layout="constrained")
    for (team,venue),ax in zip(TEAMS.items(),axes.ravel()[:5],strict=True):
        add_paths(ax,data,team)
        ax.set(title=venue,xlim=(pd.Timestamp("2025-03-29"),pd.Timestamp("2025-10-01")))
        date_ticks(ax)
    zoom=axes[-1,-1]
    add_paths(zoom,data,"COL")
    zoom.set(title="Coors Field | early crossings",
             xlim=(pd.Timestamp("2025-04-01"),pd.Timestamp("2025-05-22")),ylim=(-.98,4.65))
    zoom.set_xticks(pd.to_datetime(["2025-04-10","2025-04-25","2025-05-10"]),["Apr 10","Apr 25","May 10"])
    zoom.annotate("Apr 10", (pd.Timestamp("2025-04-10"),np.log10(141.7039)), xytext=(4, 9),
                  textcoords="offset points",fontsize=7.5)
    zoom.annotate("May 10", (pd.Timestamp("2025-05-10"),np.log10(134.9612)),xytext=(-6,-11),
                  textcoords="offset points",ha="right",fontsize=7.5)
    for ax in axes[:,0]:
        ax.set_ylabel(r"$\log_{10}$ likelihood ratio")
    handles = [Line2D([],[],color=COLORS[m],label=LABELS[m]) for m in CORE]
    handles.extend([Line2D([],[],color="#555555",ls="--",label="Continued after formal stop"),
                    Line2D([],[],color="#555555",ls=":",label="Cutoffs 100 and 0.20")])
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False,fontsize=7.6,columnspacing=1)
    save(fig,"opponent_matched_sprt_paths",preview)


def grouped_probabilities(ax, frame, metric, scenarios):
    y = np.arange(len(scenarios))
    for method,offset in zip(CORE,(-.13,.13),strict=True):
        group = frame.query("pairing==@method and metric==@metric").set_index("scenario").reindex(scenarios)
        ax.errorbar(group.rate,y+offset,xerr=[group.rate-group.wilson_low,group.wilson_high-group.rate],
                    fmt="o",markersize=4.5,color=COLORS[method],capsize=2,label=LABELS[method])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    style(ax)


def simulation_plot(preview):
    data = read("pairing_simulation_results")
    scenarios = ["none","opponent_only","game_only","both"]
    fig,axes = plt.subplots(1,2,figsize=(7.5,3.0),sharey=True,layout="constrained")
    grouped_probabilities(axes[0],data.query("team=='family'"),"family_any_rejection",scenarios)
    power = data.query("experiment=='focal_game_power' and team=='COL' and truth_factor==120 and deadline_date=='2025-06-01'")
    grouped_probabilities(axes[1],power,"reject_by_calendar",scenarios)
    axes[0].set(title="Five-park equal-mean replay",xlabel="Probability of any rejection",
                yticks=range(4),yticklabels=["Neither","Opponent only","Game only","Both"])
    axes[0].invert_yaxis()
    axes[1].set(title="Coors at true factor 120",xlabel="Detection by June 1")
    axes[0].axvline(.05,color="#777777",ls=":",lw=1)
    for ax in axes:
        ax.set_xlim(left=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    save(fig,"pairing_simulation_comparison",preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir",type=Path)
    args = parser.parse_args()
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.6,"axes.titlesize":9.6,"pdf.fonttype":42})
    for plot in (dispersion_plot,availability_plot,paths_plot,simulation_plot):
        plot(args.preview_dir)
