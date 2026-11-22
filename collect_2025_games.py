"""Collect 2025 MLB team-game score records using pybaseball.

Outputs one row per TEAM-game, not one row per MLB game. Each game appears in
both teams' logs when all 30 teams are downloaded. No Statcast pitch download
is needed for a score-only run park factor.

Usage:
  python collect_2025_games.py --teams COL,CIN,NYY
  python collect_2025_games.py --teams ALL
  python collect_2025_games.py --teams ALL --as-of 2025-07-01
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import re
import time

import pandas as pd

from sequential_run_pf import paired_poisson_eprocess, sequential_run_park_factors

YEAR = 2025
REGULAR_START = date(2025, 3, 18)
REGULAR_END = date(2025, 9, 28)
# 2025 Baseball-Reference abbreviations. 'ATH' is intentional, not 'OAK'.
TEAMS_2025 = (
    "ARI", "ATL", "BAL", "BOS", "CHC", "CHW", "CIN", "CLE", "COL", "DET",
    "HOU", "KCR", "LAA", "LAD", "MIA", "MIL", "MIN", "NYM", "NYY", "ATH",
    "PHI", "PIT", "SDP", "SEA", "SFG", "STL", "TBR", "TEX", "TOR", "WSN",
)
# Scheduled neutral-site events; exclude each game's records from BOTH clubs.
# The 2025 Bristol game was delayed from Aug 2 to Aug 3.
NEUTRAL_SERIES = (
    (frozenset(("CHC", "LAD")), {date(2025, 3, 18), date(2025, 3, 19)}),
    (frozenset(("ATL", "CIN")), {date(2025, 8, 2), date(2025, 8, 3)}),
    (frozenset(("NYM", "SEA")), {date(2025, 8, 17)}),
)
MONTH_DAY = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})\b",
    flags=re.IGNORECASE,
)


def parse_game_date(raw: object, year: int = YEAR) -> pd.Timestamp:
    match = MONTH_DAY.search(str(raw))
    if match is None:
        raise ValueError(f"Cannot parse game date from {raw!r}")
    return pd.to_datetime(f"{match.group(1).title()} {int(match.group(2))} {year}", format="%b %d %Y")


def home_away_label(value: object) -> str:
    s = str(value).strip().lower()
    if s in {"home", "", "nan", "none"}:
        return "Home"
    if s in {"@", "away", "road"}:
        return "Away"
    raise ValueError(f"Unexpected Home_Away value: {value!r}")


def is_neutral_site(team: str, opponent: str, game_date: date) -> bool:
    return any(frozenset((team, opponent)) == clubs and game_date in dates
               for clubs, dates in NEUTRAL_SERIES)


def normalize_schedule(raw: pd.DataFrame, team: str) -> pd.DataFrame:
    """Normalize pybaseball.schedule_and_record(2025, team) output.

    Unplayed rows are ignored. The source row order is preserved to distinguish
    same-day doubleheaders and order games within a date.
    """
    expected = {"Date", "Opp", "Home_Away", "R", "RA"}
    if not expected.issubset(raw.columns):
        raise ValueError(f"{team}: missing columns {sorted(expected - set(raw.columns))}; "
                         f"available={list(raw.columns)}")
    rows = []
    for i, (_, r) in enumerate(raw.iterrows(), start=1):
        run_for = pd.to_numeric(r["R"], errors="coerce")
        run_against = pd.to_numeric(r["RA"], errors="coerce")
        # Unplayed games sometimes appear with empty score cells.
        if pd.isna(run_for) and pd.isna(run_against):
            continue
        if pd.isna(run_for) or pd.isna(run_against):
            raise ValueError(f"{team} raw source row {i}: incomplete scores")
        if (run_for < 0 or run_against < 0 or
                run_for != int(run_for) or run_against != int(run_against)):
            raise ValueError(f"{team} raw source row {i}: invalid scores")
        d = parse_game_date(r["Date"])
        if not REGULAR_START <= d.date() <= REGULAR_END:
            continue
        opp = str(r["Opp"]).strip().upper()
        if not opp or opp == "NAN":
            raise ValueError(f"{team} row {i}: missing opponent")
        # Team codes from Baseball-Reference may use OAK in old team pages.
        if opp == "OAK":
            opp = "ATH"
        if opp not in TEAMS_2025:
            raise ValueError(f"{team} row {i}: unexpected opponent abbreviation {opp!r}")
        rows.append({
            "season": YEAR,
            "team": team,
            "date": d,
            "source_game_order": i,
            "opponent": opp,
            "home_away": home_away_label(r["Home_Away"]),
            "runs_for": int(run_for),
            "runs_against": int(run_against),
            "total_runs": int(run_for) + int(run_against),
            "is_neutral_site": is_neutral_site(team, opp, d.date()),
            "raw_date": str(r["Date"]),
        })
    if not rows:
        raise ValueError(f"{team}: zero completed 2025 regular-season games found")
    d = pd.DataFrame(rows).sort_values(["date", "source_game_order"], kind="stable")
    if d.duplicated(["team", "source_game_order"]).any():
        raise ValueError(f"{team}: duplicate team-game IDs")
    if len(d) > 165:
        raise ValueError(f"{team}: {len(d)} games is implausibly high")
    return d.reset_index(drop=True)


def fetch_schedule(team: str, cache_dir: Path, *, refresh: bool, retries: int,
                   pause: float) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"schedule_{YEAR}_{team}.csv"
    if target.exists() and not refresh:
        print(f"[cached] {team}")
        return pd.read_csv(target, dtype={"Date": "string"})

    # Delay and retry conservatively: Baseball-Reference can rate-limit traffic.
    from pybaseball import schedule_and_record
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if pause > 0:
                time.sleep(pause)
            print(f"[download] {team} (attempt {attempt}/{retries})")
            df = schedule_and_record(YEAR, team)
            if df is None or df.empty:
                raise ValueError("empty response")
            # Always check required columns BEFORE caching a potentially bad page.
            missing = {"Date", "Opp", "Home_Away", "R", "RA"} - set(df.columns)
            if missing:
                raise ValueError(f"Unexpected source table: missing {sorted(missing)}")
            df.to_csv(target, index=False)
            return df
        except Exception as ex:
            last_error = ex
            if attempt < retries:
                time.sleep(max(pause, 1) * 2 ** attempt)
    raise RuntimeError(f"Unable to fetch {team} after {retries} attempts: {last_error}")


def validate_cross_team_consistency(games: pd.DataFrame) -> None:
    """Check mirrored team-game logs when all 30 clubs are present.

    This uses a multiset rather than an invented MLB game ID; identical-score
    same-day doubleheaders are allowed when both team logs match.
    """
    from collections import Counter

    home_view = games.loc[games.home_away == "Home"]
    away_view = games.loc[games.home_away == "Away"]
    home_keys = Counter(
        (r.date, r.team, r.opponent, int(r.runs_for), int(r.runs_against))
        for r in home_view.itertuples(index=False)
    )
    away_keys = Counter(
        (r.date, r.opponent, r.team, int(r.runs_against), int(r.runs_for))
        for r in away_view.itertuples(index=False)
    )
    if home_keys != away_keys:
        only_home = list((home_keys - away_keys).items())[:5]
        only_away = list((away_keys - home_keys).items())[:5]
        raise ValueError(
            f"Team-game score mismatch; home-only examples={only_home}; "
            f"away-only examples={only_away}. Check source data before analysis."
        )


def validate_completed_2025_schedule(games: pd.DataFrame, team: str) -> None:
    """Catch losses that mirrored logs cannot detect, including the final day."""
    counts = games.home_away.value_counts().to_dict()
    if counts != {"Home": 81, "Away": 81} or games.date.max().date() != REGULAR_END:
        raise ValueError(f"{team}: incomplete 2025 schedule ({len(games)} games, {counts}, "
                         f"last date {games.date.max().date()}); expected 81 home and 81 away "
                         "games through September 28. Verify the source export before analyzing.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teams", default="COL", help="Comma-separated BRef teams or ALL")
    parser.add_argument("--output-dir", default="output_2025", type=Path)
    parser.add_argument("--as-of", default="2025-09-28", help="Use only games on/before YYYY-MM-DD")
    parser.add_argument("--refresh", action="store_true", help="Ignore CSV download cache")
    parser.add_argument("--include-neutral", action="store_true", help="Include neutral venue games (sensitivity only)")
    parser.add_argument("--allow-partial", action="store_true", help="Continue after a team fails, reporting failures")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--pause", type=float, default=3.0, help="Seconds before each HTTP request")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--q-high", type=float, default=0.525)
    args = parser.parse_args()

    if args.retries < 1 or args.pause < 0:
        parser.error("retries must be >= 1 and pause must be >= 0")
    as_of = pd.to_datetime(args.as_of, format="%Y-%m-%d", errors="raise")
    if as_of.year != YEAR:
        parser.error("as-of date must be in 2025")
    teams = list(TEAMS_2025) if args.teams.strip().upper() == "ALL" else [
        t.strip().upper() for t in args.teams.split(",") if t.strip()
    ]
    if len(set(teams)) != len(teams) or not teams or any(t not in TEAMS_2025 for t in teams):
        parser.error(f"invalid or repeated team code. Valid codes: {', '.join(TEAMS_2025)}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "raw_cache"
    parsed = []
    failures = {}
    for team in teams:
        try:
            raw = fetch_schedule(team, cache_dir, refresh=args.refresh,
                                 retries=args.retries, pause=args.pause)
            normalized = normalize_schedule(raw, team)
            if as_of.date() >= REGULAR_END:
                validate_completed_2025_schedule(normalized, team)
            parsed.append(normalized)
        except Exception as ex:
            failures[team] = str(ex)
            print(f"[error] {team}: {ex}")
            if not args.allow_partial:
                raise SystemExit("Aborting rather than silently using an incomplete set of teams. "
                                 "Use --allow-partial to intentionally analyze a subset.")
    if not parsed:
        raise SystemExit("No usable team results")

    all_games = pd.concat(parsed, ignore_index=True)
    all_games = all_games.loc[all_games.date <= as_of].copy()
    if set(all_games.team.unique()) == set(TEAMS_2025):
        validate_cross_team_consistency(all_games)
    if all_games.empty:
        raise SystemExit("No games on or before selected as-of date")
    games = all_games if args.include_neutral else all_games.loc[~all_games.is_neutral_site].copy()
    if games.empty:
        raise SystemExit("No games remain after venue exclusions")
    all_games.to_csv(output_dir / "team_games_2025_all_venues.csv", index=False)
    games.to_csv(output_dir / "team_games_2025_eligible.csv", index=False)

    sequential = sequential_run_park_factors(games)
    sequential.to_csv(output_dir / "sequential_run_park_factors_2025.csv", index=False)
    diagnostic = paired_poisson_eprocess(games, alpha=args.alpha, q_high=args.q_high)
    diagnostic.to_csv(output_dir / "paired_poisson_eprocess_diagnostic_2025.csv", index=False)
    metadata = {
        "season": YEAR, "teams_requested": teams, "teams_completed": sorted(all_games.team.unique().tolist()),
        "failures": failures, "as_of": as_of.strftime("%Y-%m-%d"),
        "neutral_sites_included": args.include_neutral,
        "neutral_site_records_excluded": int(len(all_games) - len(games)),
        "team_game_records": int(len(games)),
        "method": "100 * (combined runs/game in team home games) / (combined runs/game in team away games)",
        "warning": "This is not a player-adjusted Baseball Savant park factor. The Poisson e-process relies on a strong conditional equal-intensity model.",
        "source": "pybaseball.schedule_and_record(2025, team) / Baseball-Reference",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nSaved:")
    for filename in ("team_games_2025_all_venues.csv", "team_games_2025_eligible.csv",
                     "sequential_run_park_factors_2025.csv",
                     "paired_poisson_eprocess_diagnostic_2025.csv", "metadata.json"):
        print(" ", output_dir / filename)
    print("\nFinal descriptive factors:")
    print(sequential.groupby("team", sort=True).tail(1)[
        ["team", "date", "home_games", "away_games", "run_park_factor"]
    ].to_string(index=False))
    if failures:
        print("WARNING: some team downloads failed; see metadata.json")


if __name__ == "__main__":
    main()
