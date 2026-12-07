"""Separate pair availability from opponent and game scoring heterogeneity."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from project_report.analyze_park_factor_sprt import first_true
from project_report.final_revision_support.opponent_matching.pairing_analysis import (
    CALENDAR, GAME_SOURCE, LOWER, OUT, PAIR_DEADLINES, TOP, UPPER,
    cohort_games, load_games, queue_pairs,
)
from simulation_adjusted_parks import gamma_multiplier, summarize_binary


SEED = 2026120606
TRIALS = 20_000
BATCH = 2_000
MEAN = 9.
METHODS = ("chronological", "opponent_matched")
GENERATORS = {
    "none": (0., 0.),
    "opponent_weak": (.0625, 0.),
    "opponent_only": (.125, 0.),
    "opponent_strong": (.25, 0.),
    "game_only": (0., .125),
    "both": (.125, .125),
}


def probability(events):
    rate, low, high = summarize_binary(events)
    return {"rate": rate, "wilson_low": low, "wilson_high": high, "trials": len(events),
            "events": int(events.sum())}


def paired_difference(a, b):
    difference = a.astype(float)-b
    half = norm.ppf(.975)*difference.std(ddof=1)/np.sqrt(len(difference))
    mean = difference.mean()
    return {"matched_minus_chronological": mean, "paired_mc_low": mean-half, "paired_mc_high": mean+half}


def crossing(home, road, q):
    n = home.shape[1]
    path = np.cumsum(home*np.log(2*q)+road*np.log(2*(1-q)),axis=1)
    u = first_true(path >= np.log(UPPER))
    l = first_true(path <= np.log(LOWER))
    stop = np.minimum(np.minimum(u,l)+1,n)
    # The sentinel n means no observed rejecting pair.
    return np.where(u<l,u,n),l<u,stop


def dispersion(home, road):
    totals = home+road
    q = home.sum(axis=1)/totals.sum(axis=1)
    expected = totals*q[:,None]
    variance = expected*(1-q[:,None])
    standardized_sq = np.divide((home-expected)**2,variance,
                                 out=np.zeros(variance.shape),where=variance>0)
    n = np.count_nonzero(totals,axis=1)
    return np.divide(standardized_sq.sum(axis=1),n-1,
                     out=np.full(len(home),np.nan),where=(n>1)&(q>0)&(q<1))


def design(references, evaluation):
    setups = {}
    for ref in references.itertuples():
        games = cohort_games(evaluation,ref.team,ref.venue_id)
        indices = [queue_pairs(games,match) for match in (False,True)]
        dates = [games.date.iloc[index.max(axis=1)].to_numpy() for index in indices]
        setups[ref.team] = {"games":games,"indices":indices,"dates":dates,
                           "q":ref.q_alternative,"factor":ref.reference_home_road_factor,
                           "venue":ref.venue}
    return setups


def evaluate(home, road, q):
    return (*crossing(home,road,q),dispersion(home,road))


def reporting(setup, outcomes, fields, curves, summaries):
    finals = [event[0] < len(dates) for event,dates in zip(outcomes,setup["dates"],strict=True)]
    summaries.append(fields | {"pairing":"comparison","metric":"paired_rejection_difference_final"} |
                     paired_difference(finals[1],finals[0]) | {"trials":TRIALS})
    for method, dates,event,final in zip(METHODS,setup["dates"],outcomes,finals,strict=True):
        hit,futile,stop,ds = event
        finite = ds[np.isfinite(ds)]
        n = len(dates)
        row = fields | {"pairing": method,"available_pairs":n}
        for label,value in [("reject_by_final",final),("futility",futile),("unresolved",~(final|futile))]:
            summaries.append(row | {"metric":label} | probability(value))
        for label,vector in [("pairs_consumed",stop),("fitted_pearson_dispersion",finite)]:
            summaries.append(row | {"metric":label,"mean":vector.mean(),"median":np.median(vector),
                                    "mean_mc_se":vector.std(ddof=1)/np.sqrt(len(vector)),"trials":len(vector)})
        for k in range(1,n+1):
            r = probability(final & (hit<k))
            curves.append(row | {"deadline_type":"pair","deadline_pair":k,"pairs_available_by_deadline":k} | r)
            if k in PAIR_DEADLINES:
                summaries.append(row | {"metric":f"reject_by_pair_{k}"} | r)
        for deadline in CALENDAR:
            available = np.searchsorted(dates,deadline.to_datetime64(),side="right")
            r = probability(final & (hit<available))
            curves.append(row | {"deadline_type":"calendar","deadline_date":deadline.date(),
                                 "pairs_available_by_deadline":available} | r)
            summaries.append(row | {"metric":"reject_by_calendar","deadline_date":deadline.date()} | r)


def ideal(setups, rng, curves, summaries):
    for team,setup in setups.items():
        effects = [100,setup["factor"]]+([120] if team=="COL" else [])
        max_n = max(len(d) for d in setup["dates"])
        for factor in effects:
            home = rng.poisson(MEAN*factor/100,(TRIALS,max_n))
            road = rng.poisson(MEAN,(TRIALS,max_n))
            outcomes = [evaluate(home[:,:len(d)],road[:,:len(d)],setup["q"]) for d in setup["dates"]]
            fields = {"experiment":"ideal_availability","scenario":"direct_iid_pairs","team":team,
                      "venue":setup["venue"],"truth_factor":factor,"design_factor":setup["factor"],
                      "opponent_gamma_variance":0.,"game_gamma_variance":0.}
            reporting(setup,outcomes,fields,curves,summaries)


def matchup_keys(games):
    return ["-".join(sorted((t,o))) for t,o in zip(games.team,games.opponent,strict=True)]


def simulated_games(base, matchup, groups, opponent_var, game_var, size, rng):
    opponent = gamma_multiplier(rng,opponent_var,(size,groups))
    game = gamma_multiplier(rng,game_var,(size,len(base)))
    return rng.poisson(base*opponent[:,matchup]*game)


def accumulate(batches):
    return [tuple(np.concatenate(data) for data in zip(*sequence,strict=True)) for sequence in batches]


def null_families(setups, unique, matchup, groups, scenario, variances, rng, curves, summaries):
    by_team = {team: [unique.get_indexer(setup["games"].mlb_game_pk)[i] for i in setup["indices"]]
               for team,setup in setups.items()}
    assert all((table>=0).all() for tables in by_team.values() for table in tables)
    recorded = {team:[[],[]] for team in setups}
    for start in range(0,TRIALS,BATCH):
        sizes = min(BATCH,TRIALS-start)
        counts = simulated_games(np.full(len(unique),MEAN),matchup,groups,*variances,sizes,rng)
        for team,setup in setups.items():
            for batch,pairs in zip(recorded[team],by_team[team],strict=True):
                batch.append(evaluate(counts[:,pairs[:,0]],counts[:,pairs[:,1]],setup["q"]))
    original, matched = np.zeros(TRIALS,dtype=bool),np.zeros(TRIALS,dtype=bool)
    fields = {"experiment":"shared_game_null","scenario":scenario,"truth_factor":100.,
              "opponent_gamma_variance":variances[0],"game_gamma_variance":variances[1]}
    for team,setup in setups.items():
        results = accumulate(recorded[team])
        original |= results[0][0] < len(setup["dates"][0])
        matched |= results[1][0] < len(setup["dates"][1])
        reporting(setup,results,fields | {"team":team,"venue":setup["venue"],"design_factor":setup["factor"]},
                  curves,summaries)
    for method,events in zip(METHODS,(original,matched),strict=True):
        summaries.append(fields | {"team":"family","venue":"Five-park family","pairing":method,
                                   "metric":"family_any_rejection"} | probability(events))
    summaries.append(fields | {"team":"family","venue":"Five-park family","pairing":"comparison",
                               "metric":"paired_family_rejection_difference","trials":TRIALS} |
                     paired_difference(matched,original))


def power_scenarios(setups, scenario, variances, rng, curves, summaries):
    for team, setup in setups.items():
        games = setup["games"]
        matchup, levels = pd.factorize(np.asarray(matchup_keys(games)))
        for factor in [setup["factor"]]+([120] if team=="COL" else []):
            base = MEAN*np.where(games.home_away.eq("Home"),factor/100,1.)
            batches = [[],[]]
            for start in range(0,TRIALS,BATCH):
                counts = simulated_games(base,matchup,len(levels),*variances,min(BATCH,TRIALS-start),rng)
                for batch,pairs in zip(batches,setup["indices"],strict=True):
                    batch.append(evaluate(counts[:,pairs[:,0]],counts[:,pairs[:,1]],setup["q"]))
            fields = {"experiment":"focal_game_power","scenario":scenario,"team":team,"venue":setup["venue"],
                      "truth_factor":factor,"design_factor":setup["factor"],
                      "opponent_gamma_variance":variances[0],"game_gamma_variance":variances[1]}
            reporting(setup,accumulate(batches),fields,curves,summaries)


def main():
    refs = pd.read_csv(TOP/"historical_references.csv")
    games = load_games(GAME_SOURCE).query("season == 2025")
    setups = design(refs,games)
    combined = pd.concat([s["games"] for s in setups.values()])
    combined["matchup"] = matchup_keys(combined)
    assert (combined.groupby("mlb_game_pk")[["matchup","total_runs"]].nunique()==1).all().all()
    unique_games = combined.drop_duplicates("mlb_game_pk").sort_values("mlb_game_pk")
    matchup, groups = pd.factorize(unique_games.matchup)
    curves,summaries = [],[]
    seeds = iter(np.random.SeedSequence(SEED).spawn(1+2*len(GENERATORS)))
    ideal(setups,np.random.default_rng(next(seeds)),curves,summaries)
    for scenario,variances in GENERATORS.items():
        null_families(setups,pd.Index(unique_games.mlb_game_pk),matchup,len(groups),scenario,variances,
                      np.random.default_rng(next(seeds)),curves,summaries)
        power_scenarios(setups,scenario,variances,np.random.default_rng(next(seeds)),curves,summaries)
        print(f"Completed {scenario}: same game draws for both methods; joint null uses {len(unique_games)} MLB game IDs.",flush=True)
    pd.DataFrame(summaries).to_csv(OUT/"pairing_simulation_results.csv",index=False)
    pd.DataFrame(curves).to_csv(OUT/"pairing_detection_curves.csv",index=False)


if __name__ == "__main__":
    main()
