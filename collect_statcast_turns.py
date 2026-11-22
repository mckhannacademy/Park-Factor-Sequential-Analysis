"""Cache compact batting-turn data from Baseball Savant and audit game scores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from threading import local

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


SAVANT_URL = "https://baseballsavant.mlb.com/statcast_search/csv"
YEARS = tuple(range(2021, 2027))
PITCH_COLUMNS = ["game_pk", "game_type", "at_bat_number", "pitch_number", "inning_topbot", "batter", "pitcher",
                 "stand", "p_throws", "post_bat_score", "events"]
MAX_RESPONSE_ROWS = 25_000
CONNECTION = local()


def get_csv(params):
    if not hasattr(CONNECTION, "session"):
        retry = Retry(total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504], respect_retry_after_header=True)
        CONNECTION.session = requests.Session()
        CONNECTION.session.mount("https://", HTTPAdapter(max_retries=retry))
    response = CONNECTION.session.get(SAVANT_URL, params=params, timeout=(20, 120))
    response.raise_for_status()
    return pd.read_csv(BytesIO(response.content), usecols=PITCH_COLUMNS, low_memory=False)


def last_pitch_per_turn(frame):
    return (frame.sort_values(["game_pk", "at_bat_number", "pitch_number"])
            .drop_duplicates(["game_pk", "at_bat_number"], keep="last"))


def fetch_span(start, end, export):
    params = {"all": "true", "hfGT": "R|", "hfSea": f"{start.year}|", "player_type": "batter", "type": "details",
              "game_date_gt": start.isoformat(), "game_date_lt": end.isoformat()}
    if export == "pa":
        params["hfFlag"] = r"is\.\.pa|"
    frame = get_csv(params)
    if len(frame) >= MAX_RESPONSE_ROWS:
        if start == end:
            raise ValueError(f"Statcast returned a potentially truncated day: {start}")
        middle = start + (end - start) // 2
        frame = pd.concat([fetch_span(start, middle, export), fetch_span(middle + timedelta(days=1), end, export)])
    if not frame.game_type.eq("R").all():
        raise ValueError(f"Non-regular-season Statcast rows between {start} and {end}")
    return last_pitch_per_turn(frame)


def span_cache(job):
    start, end, export, directory = job
    path = directory / f"{export}_{start}_{end}.parquet"
    if not path.is_file():
        frame = fetch_span(start, end, export)
        temp = path.with_suffix(".partial")
        frame.to_parquet(temp, index=False)
        temp.replace(path)
    return path


def audit_season(pitches, schedule):
    pitches = last_pitch_per_turn(pitches.loc[pitches.game_pk.isin(schedule.mlb_game_pk)]).copy()
    pitches["is_home_batter"] = pitches.inning_topbot.eq("Bot")
    previous = pitches.groupby(["game_pk", "is_home_batter"]).post_bat_score.shift().fillna(0)
    pitches["runs"] = pitches.post_bat_score - previous
    invalid = (~pitches.inning_topbot.isin(["Bot", "Top"]) | pitches.runs.isna() | pitches.runs.lt(0)
               | pitches.runs.gt(4) | pitches[["batter", "pitcher"]].isna().any(axis=1))
    sides = pitches.groupby(["game_pk", "is_home_batter"]).agg(turns=("runs", "size"), final_score=("runs", "sum"))
    observed = sides.unstack("is_home_batter").reindex(columns=pd.MultiIndex.from_product([["turns", "final_score"], [False, True]]))
    qa = schedule[["mlb_game_pk", "season", "date", "venue_id", "venue", "home_score", "away_score"]].set_index("mlb_game_pk")
    qa["home_turns"] = observed["turns", True]
    qa["away_turns"] = observed["turns", False]
    qa["statcast_home_score"] = observed["final_score", True]
    qa["statcast_away_score"] = observed["final_score", False]
    qa["status"] = np.select(
        [qa.home_turns.isna() | qa.away_turns.isna(),
         qa.index.isin(pitches.loc[invalid, "game_pk"]),
         qa.home_turns.lt(12) | qa.away_turns.lt(12),
         qa.home_score.ne(qa.statcast_home_score) | qa.away_score.ne(qa.statcast_away_score)],
        ["missing batting side", "invalid Statcast run or player", "fewer than 12 recorded turns on one side", "score mismatch"],
        default="verified",
    )
    turns = pitches.loc[pitches.game_pk.isin(qa.index[qa.status.eq("verified")])].copy()
    turns["runs"] = turns.runs.astype("int8")
    return turns, qa.reset_index()


def repair_games(source, cache, years, workers):
    """Fetch all pitches for games whose completed-PA export failed reconciliation."""
    schedule = pd.read_csv(source, parse_dates=["date", "original_game_date"])
    prepared = cache / "prepared"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for year in years:
            audit_path = prepared / f"game_audit_{year}.csv"
            turns_path = prepared / f"turns_{year}.parquet"
            audit = pd.read_csv(audit_path)
            missing = audit.loc[audit.status.ne("verified"), "mlb_game_pk"].tolist()
            if not missing:
                continue
            frames = pool.map(lambda pk: get_csv({"all": "true", "type": "details", "game_pk": pk}), missing)
            fixes, fixed_audit = audit_season(pd.concat(list(frames), ignore_index=True), schedule.loc[schedule.mlb_game_pk.isin(missing)])
            verified = fixed_audit.loc[fixed_audit.status.eq("verified")]
            if not verified.empty:
                combined = pd.concat([pd.read_parquet(turns_path), fixes], ignore_index=True)
                updated = pd.concat([audit.loc[~audit.mlb_game_pk.isin(verified.mlb_game_pk)], verified], ignore_index=True)
                combined.to_parquet(turns_path, index=False)
                updated.to_csv(audit_path, index=False)
            print(f"{year}: full-pitch export recovered {len(verified)}/{len(missing)} previously unreconciled games", flush=True)


def collect(source, cache, years, workers, export):
    schedule = pd.read_csv(source, parse_dates=["date", "original_game_date"])
    cache.mkdir(parents=True, exist_ok=True)
    prepared = cache / "prepared"
    prepared.mkdir(exist_ok=True)
    chunk_days = 13 if export == "pa" else 5
    jobs, season_schedules = {}, {}
    for year in years:
        games = schedule.loc[schedule.season.eq(year)]
        if games.empty or not games.roof_type.eq("Open").all() or not games.mlb_game_pk.is_unique:
            raise ValueError(f"Missing or invalid open-air schedule for {year}")
        season_schedules[year] = games
        start, end = games.original_game_date.min().date(), games.date.max().date()
        starts = pd.date_range(start, end, freq=f"{chunk_days}D").date
        jobs[year] = [(start, min(end, start + timedelta(days=chunk_days - 1)), export, cache) for start in starts]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for year, spans in jobs.items():
            files = list(pool.map(span_cache, spans))
            pitches = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
            turns, audit = audit_season(pitches, season_schedules[year])
            turns.to_parquet(prepared / f"turns_{year}.parquet", index=False)
            audit.to_csv(prepared / f"game_audit_{year}.csv", index=False)
            print(f"{year}: {len(turns):,} batting turns; {audit.status.eq('verified').sum():,}/{len(audit):,} games reconciled", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".venv/statcast_cache"))
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--export", choices=["pa", "pitches"], default="pa")
    parser.add_argument("--repair", action="store_true", help="Check unreconciled games against the full pitch export.")
    args = parser.parse_args()
    if args.repair:
        repair_games(args.schedule, args.cache, args.years, args.workers)
    else:
        collect(args.schedule, args.cache, args.years, args.workers, args.export)
