"""Replay completion-ordered opponent matching on the archived game records."""

from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analysis_open_air import ROOF_CLUBS
from project_report.analyze_sprt_model_checks import check_observed_splits


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
TOP = ROOT / "output_historical_park_targets_2024_2026_top_5"
FULL = ROOT / "output_historical_park_targets_2024_2026"
LONG = ROOT / "output_historical_park_targets_2017_2026_top_5_opponent_runs"
GAME_SOURCE = ROOT / "data_2021_present/open_air_team_games.csv"
LONG_SOURCE = ROOT / "data_2012_2026/open_air_team_games.csv"
REFERENCE_YEARS = (2021, 2022, 2023)
CALENDAR = pd.to_datetime(["2025-04-15", "2025-05-01", "2025-06-01", "2025-07-01",
                          "2025-08-01", "2025-09-01"])
PAIR_DEADLINES = (5, 10, 20, 30)
DIAGNOSTIC_SEED = 2026120605
UPPER = 100.
LOWER = .20
METHODS = ("chronological", "chronological_common_sample", "opponent_matched")


def load_games(path):
    games = pd.read_csv(path, parse_dates=["date", "original_game_date"])
    if (not games.roof_type.eq("Open").all() or games.is_neutral_site.any()
            or games.duplicated(["team", "mlb_game_pk"]).any()):
        raise ValueError("Game records must be unique, open-air and non-neutral.")
    return games.loc[~games.team.isin(ROOF_CLUBS)]


def cohort_games(games, team, venue_id):
    subset = games.loc[games.team.eq(team) & (games.home_away.eq("Away") | games.venue_id.eq(venue_id))]
    return subset.sort_values(["season", "date", "source_game_order", "mlb_game_pk"]).reset_index(drop=True)


def queue_pairs(games, match_opponent):
    """Require only the arrival, side and opponent of each eligible completed game."""
    waiting = defaultdict(lambda: {"Home": deque(), "Away": deque()})
    pairs = []
    for position, row in enumerate(games.itertuples(index=False)):
        key = (row.season, row.opponent if match_opponent else None)
        own = row.home_away
        other = "Away" if own == "Home" else "Home"
        if waiting[key][other]:
            prior = waiting[key][other].popleft()
            pairs.append((position, prior) if own == "Home" else (prior, position))
        else:
            waiting[key][own].append(position)
    return np.asarray(pairs, dtype=int).reshape((-1, 2))


def batch_pairs(games, match_opponent):
    """Compute the intended rank pairing independently of the arrival queues."""
    keys = ["season", "opponent"] if match_opponent else ["season"]
    pairs = []
    for _, group in games.groupby(keys, sort=False):
        home = group.index[group.home_away.eq("Home")]
        road = group.index[group.home_away.eq("Away")]
        pairs.extend(zip(home, road))
    return np.asarray(sorted(pairs, key=max), dtype=int).reshape((-1, 2))


def pair_frame(games, pairs, method, score="total_runs"):
    h, a = (games.iloc[pairs[:, i]].reset_index(drop=True) for i in (0, 1))
    release = games.iloc[pairs.max(axis=1)].reset_index(drop=True)
    result = pd.DataFrame({"team": h.team, "season": h.season, "pairing": method,
                           "release_date": release.date, "release_source_order": release.source_game_order,
                           "release_eligible_game": pairs.max(axis=1)+1,
                           "home_game_id": h.mlb_game_pk, "road_game_id": a.mlb_game_pk,
                           "home_opponent": h.opponent, "road_opponent": a.opponent,
                           "home_original_date": h.original_game_date, "road_original_date": a.original_game_date,
                           "home_completion": h.date, "road_completion": a.date,
                           "home_source_order": h.source_game_order, "road_source_order": a.source_game_order,
                           "home_runs": h[score], "road_runs": a[score],
                           "calendar_gap_days": (h.date-a.date).abs().dt.days})
    result["season_pair"] = result.groupby("season").cumcount()+1
    return result


def arrangements(games, score="total_runs"):
    original = queue_pairs(games, False)
    matched = queue_pairs(games, True)
    assert np.array_equal(original, batch_pairs(games, False))
    assert np.array_equal(matched, batch_pairs(games, True))
    retained = np.sort(matched.ravel())
    assert len(retained) == len(np.unique(retained))
    common = retained[queue_pairs(games.iloc[retained], False)]
    assert len(common) == len(matched)
    assert np.array_equal(np.sort(common,axis=0), np.sort(matched,axis=0))
    return {method: pair_frame(games, pairs, method, score)
            for method, pairs in zip(METHODS, (original, common, matched), strict=True)}


def paired_pf(pairs):
    return 100*pairs.home_runs.sum()/pairs.road_runs.sum()


def historical_selection(games, original_refs, base_refs):
    rows = []
    history = games.loc[games.season.isin(REFERENCE_YEARS)]
    for ref in base_refs.itertuples():
        subset = cohort_games(history, ref.team, ref.venue_id)
        pairs = arrangements(subset)
        matched = pairs["opponent_matched"]
        by_year = matched.groupby("season").size()
        eligible = set(by_year.index) == set(REFERENCE_YEARS) and matched.home_runs.sum() > 0 and matched.road_runs.sum() > 0
        rows.append({"team": ref.team, "venue_id": ref.venue_id, "venue": ref.venue,
                     "original_all_game_factor": ref.reference_home_road_factor,
                     "chronological_paired_factor": paired_pf(pairs["chronological"]),
                     "matched_factor": paired_pf(matched) if eligible else np.nan,
                     "original_paired_games_per_side": len(pairs["chronological"]),
                     "matched_pairs": len(matched), **{f"matched_pairs_{y}": by_year.get(y,0) for y in REFERENCE_YEARS},
                     "eligible": eligible})
    factors = pd.DataFrame(rows)
    factors["absolute_matched_deviation"] = (factors.matched_factor-100).abs()
    factors = factors.sort_values(["absolute_matched_deviation", "team", "venue_id"], ascending=[False,True,True])
    selected = factors.loc[factors.eligible].head(5)
    if len(selected) != 5:
        raise ValueError("Insufficient eligible historical parks for the five-park family.")
    factors["original_selected"] = factors.team.isin(original_refs.team)
    factors["matched_selected"] = factors.team.isin(selected.team)
    factors["original_direction"] = np.sign(factors.original_all_game_factor-100).map({1:"higher", -1:"lower", 0:"neutral"})
    factors["matched_direction"] = np.sign(factors.matched_factor-100).map({1:"higher", -1:"lower", 0:"neutral"})
    assert not factors.loc[factors.matched_selected, "matched_direction"].eq("neutral").any()
    return factors


def calendar_summary(games, pairs, venue):
    n_home = games.home_away.eq("Home").sum()
    n_away = len(games)-n_home
    n = len(pairs)
    method = pairs.pairing.iloc[0]
    fields = {"team": games.team.iloc[0], "venue": venue, "pairing": method}
    summary = fields | {
        "eligible_home": n_home, "eligible_road": n_away, "pairs": n, "unmatched_home": n_home-n,
        "unmatched_road": n_away-n, "fraction_games_in_pairs": 2*n/len(games),
        "distinct_opponents": len(set(pairs.home_opponent)|set(pairs.road_opponent)),
        "same_opponent_pairs": pairs.home_opponent.eq(pairs.road_opponent).sum(),
        "gap_days_median": pairs.calendar_gap_days.median(), "gap_days_mean": pairs.calendar_gap_days.mean(),
        "gap_days_max": pairs.calendar_gap_days.max(),
        **{f"pair_{k}_date": pairs.release_date.iloc[k-1] if k <= n else pd.NaT
           for k in (1,*PAIR_DEADLINES)},
        "final_pair_date": pairs.release_date.iloc[-1],
    }
    calendar = [fields | {"deadline": d, "pairs_available": pairs.release_date.le(d).sum(),
                          "eligible_games_complete": games.date.le(d).sum()} for d in CALENDAR]
    return summary, calendar


def compare_dispersion(pairs, seed):
    rows = []
    for (season, method), block in pairs.groupby(["season", "pairing"], sort=True):
        counts = block.rename(columns={"home_runs": "home_pair_runs", "road_runs":"away_pair_runs"})
        result = check_observed_splits(counts, np.random.default_rng(seed.spawn(1)[0]))
        result["season"], result["pairing"] = season, method
        baseline = block.groupby("team").size()
        result["completed_pairs"] = result.team.map(baseline)
        rows.append(result)
    result = pd.concat(rows, ignore_index=True)
    result["mc_allocations"] = 20_000
    result["mc_exceedances"] = np.rint(result.conditional_p*20_001-1).astype(int)
    result["reached_mc_floor"] = result.mc_exceedances.eq(0)
    base = result.loc[result.pairing.eq("chronological")].set_index(["team","season"]).pearson_dispersion
    common = result.loc[result.pairing.eq("chronological_common_sample")].set_index(["team","season"]).pearson_dispersion
    index = result.set_index(["team","season"]).index
    result["change_vs_original"] = result.pearson_dispersion-base.reindex(index).to_numpy()
    result["pct_change_vs_original"] = 100*result.change_vs_original/base.reindex(index).to_numpy()
    result["change_vs_common_sample"] = result.pearson_dispersion-common.reindex(index).to_numpy()
    result["pct_change_vs_common_sample"] = 100*result.change_vs_common_sample/common.reindex(index).to_numpy()
    return result


def replay(pairs, factor, design, upper=UPPER):
    n = len(pairs)
    q = factor/(100+factor)
    if not n or not 0 < q < 1 or q == .5:
        raise ValueError("Replay needs at least one pair and a directional alternative.")
    path = pairs.copy()
    path["cumulative_home_runs"] = path.home_runs.cumsum()
    path["cumulative_road_runs"] = path.road_runs.cumsum()
    path["log_lr"] = path.cumulative_home_runs*np.log(2*q)+path.cumulative_road_runs*np.log(2*(1-q))
    path["lr"] = np.exp(path.log_lr)
    path["paired_factor"] = (100*path.cumulative_home_runs/path.cumulative_road_runs.replace(0,np.nan))
    path["test_pair"] = np.arange(1,n+1)
    up = np.flatnonzero(path.log_lr.to_numpy() >= np.log(upper))
    low = np.flatnonzero(path.log_lr.to_numpy() <= np.log(LOWER))
    u, l = (x[0] if len(x) else n for x in (up,low))
    decision = "reject" if u<l else "futility" if l<u else "unresolved"
    first = min(u,l)
    endpoint = path.iloc[-1]
    formal = path.iloc[first] if first<n else None
    p = binomtest(int(endpoint.cumulative_home_runs), int(endpoint.cumulative_home_runs+endpoint.cumulative_road_runs),
                  alternative="greater" if q>.5 else "less").pvalue
    fields = {"team": endpoint.team, "pairing": endpoint.pairing, "design": design, "target_factor": factor,
              "target_share": q, "direction": "higher" if q>.5 else "lower", "upper": upper, "lower": LOWER}
    def hit_at(i, prefix):
        row = path.iloc[i] if i<n else None
        return {f"{prefix}_date": row.release_date if row is not None else pd.NaT,
                f"{prefix}_pair": i+1 if i<n else None}
    result = fields | {"total_pairs": n, "sprt_decision": decision, **hit_at(first,"sprt_stop"),
                       "sprt_pairs_consumed": min(first+1,n),
                       "formal_rejection_date": formal.release_date if decision == "reject" else pd.NaT,
                       "formal_futility_date": formal.release_date if decision == "futility" else pd.NaT,
                       **hit_at(u,"one_boundary_rejection"), **hit_at(l,"diagnostic_first_lower"),
                       "one_boundary_rejection_lr": path.lr.iloc[u] if u<n else None,
                       "one_boundary_rejection_factor": path.paired_factor.iloc[u] if u<n else None,
                       "sprt_stop_lr": formal.lr if formal is not None else None,
                       "sprt_stop_factor": formal.paired_factor if formal is not None else None,
                       "eligible_games_at_sprt_stop": formal.release_eligible_game if formal is not None else None,
                       "final_paired_factor": endpoint.paired_factor, "final_continued_lr": endpoint.lr,
                       "endpoint_p": p, "endpoint_bonferroni_p_five": min(1.,5*p),
                       "endpoint_reject_bonferroni_five": p <= .01}
    path = path.assign(**fields, retrospective_after_sprt_stop=path.test_pair.gt(first+1),
                       retrospective_after_one_boundary_stop=path.test_pair.gt(u+1))
    return result,path


def verify_archived_baseline(pairs, target):
    archived = pd.read_csv(TOP / "pair_paths.csv",parse_dates=["date","home_date","away_date"])
    archived = archived.loc[archived.team.eq(pairs.team.iloc[0]) & archived.season.eq(2025)].sort_values("season_pair")
    for old, new in [("date","release_date"),("home_date","home_completion"),("away_date","road_completion"),
                     ("home_pair_runs","home_runs"),("away_pair_runs","road_runs"),("season_eligible_game","release_eligible_game")]:
        np.testing.assert_array_equal(archived[old].to_numpy(),pairs[new].to_numpy())
    s,p = replay(pairs,target,"A")
    np.testing.assert_allclose(archived.season_log_e_value,p.log_lr,atol=1e-12)
    audit = json.loads((ROOT/"project_report/top_five_sprt_results.json").read_text())
    r = next(row for row in audit["top_five"] if row["team"]==s["team"])
    np.testing.assert_allclose(s["endpoint_bonferroni_p_five"],r["end_bonferroni_p"],atol=1e-14)
    np.testing.assert_allclose(s["final_paired_factor"],r["paired_pf"],atol=1e-12)
    assert {"reject":"signal","futility":"lower stop","unresolved":"unresolved"}[s["sprt_decision"]]==r["sprt_2025"]["status"]
    assert s["sprt_stop_pair"] == r["sprt_2025"]["pair"]


def long_replay(seed):
    refs = pd.read_csv(LONG/"historical_references.csv")
    archive = pd.read_csv(LONG/"pair_paths.csv",parse_dates=["date"])
    games = load_games(LONG_SOURCE).query("2017 <= season <= 2026")
    outcomes, frames = [],[]
    for ref in refs.itertuples():
        pairs = arrangements(cohort_games(games,ref.team,ref.venue_id),"runs_against")
        for method in ("chronological","opponent_matched"):
            info,path = replay(pairs[method],ref.reference_home_road_factor,"long",UPPER)
            if method=="chronological":
                old = archive.loc[archive.team.eq(ref.team)].sort_values("holdout_pair")
                np.testing.assert_allclose(old.holdout_log_e_value,path.log_lr,atol=1e-11)
                np.testing.assert_array_equal(old.date.to_numpy(),path.release_date.to_numpy())
            outcomes.append(info | {"venue":ref.venue})
            frames.append(path)
    paths = pd.concat(frames,ignore_index=True)
    diagnostic = compare_dispersion(paths.assign(season=0),seed).drop(columns="season")
    pd.DataFrame(outcomes).merge(diagnostic[["team","pairing","pearson_dispersion","nonempty_pairs",
                                           "conditional_p","conditional_bonferroni_p","reached_mc_floor"]],
                                on=["team","pairing"],validate="one_to_one").to_csv(OUT/"long_replay_opponent_matching.csv",index=False)
    paths.to_csv(OUT/"long_replay_likelihood_paths.csv",index=False)


def main():
    games = load_games(GAME_SOURCE)
    refs = pd.read_csv(TOP/"historical_references.csv")
    base = pd.read_csv(FULL/"historical_references.csv")
    factors = historical_selection(games,refs,base)
    factors.to_csv(OUT/"historical_matched_park_factors.csv",index=False)
    diag_seed = np.random.SeedSequence(DIAGNOSTIC_SEED)
    summary,dates,all_pairs,results,paths,historical = [],[],[],[],[],[]
    evaluation = games.loc[games.season.eq(2025)]
    originals = refs.set_index("team").reference_home_road_factor
    candidates = factors.loc[factors.original_selected | factors.matched_selected]
    for ref in candidates.itertuples():
        g = cohort_games(evaluation,ref.team,ref.venue_id)
        pairs = arrangements(g)
        all_pairs.extend(pairs.values())
        # Check online prefixes at each evaluation deadline by replaying only the available records.
        for day in CALENDAR:
            prefix = g.loc[g.date.le(day)].reset_index(drop=True)
            got = pair_frame(prefix,queue_pairs(prefix,True),"opponent_matched")
            expected = pairs["opponent_matched"].loc[pairs["opponent_matched"].release_date.le(day)]
            np.testing.assert_array_equal(got[["home_game_id","road_game_id"]].to_numpy(),expected[["home_game_id","road_game_id"]].to_numpy())
        if ref.original_selected:
            verify_archived_baseline(pairs["chronological"],originals[ref.team])
            for method,pair in pairs.items():
                row,calendar = calendar_summary(g,pair,ref.venue)
                summary.append(row)
                dates.extend(calendar)
            h = cohort_games(games.loc[games.season.isin(REFERENCE_YEARS)],ref.team,ref.venue_id)
            historical.extend(arrangements(h).values())
        designs = []
        if ref.original_selected:
            designs.extend([("A",method,originals[ref.team],UPPER) for method in METHODS])
            designs.append(("intermediate","opponent_matched",ref.matched_factor,UPPER))
            if ref.team=="COL":
                designs.extend(("A_coors_broad",method,originals[ref.team],440.)
                               for method in ("chronological","opponent_matched"))
        if ref.matched_selected:
            designs.append(("B","opponent_matched",ref.matched_factor,UPPER))
        for name,method,target,high in designs:
            r,p = replay(pairs[method],target,name,high)
            results.append(r | {"venue":ref.venue})
            paths.append(p)
    combined = pd.concat(all_pairs,ignore_index=True)
    combined.to_csv(OUT/"opponent_matched_pairs.csv",index=False)
    pd.DataFrame(summary).to_csv(OUT/"pairing_sample_summary.csv",index=False)
    pd.DataFrame(dates).to_csv(OUT/"pairing_calendar_availability.csv",index=False)
    dispersions = compare_dispersion(combined.loc[combined.team.isin(refs.team)],diag_seed)
    dispersions.loc[dispersions.pairing.ne(METHODS[1])].to_csv(OUT/"pairing_dispersion_comparison.csv",index=False)
    dispersions.to_csv(OUT/"common_sample_dispersion.csv",index=False)
    compare_dispersion(pd.concat(historical,ignore_index=True),diag_seed).to_csv(OUT/"historical_dispersion_comparison.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"opponent_matched_sprt_results.csv",index=False)
    pd.concat(paths,ignore_index=True).to_csv(OUT/"opponent_matched_likelihood_paths.csv",index=False)
    long_replay(diag_seed)
    print("Archived 2025 and long chronological paths verified. Queue prefixes agree with the completed-path construction.")


if __name__ == "__main__":
    main()
