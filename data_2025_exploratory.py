"""Exploratory reference: independently reconcile 2025 MLB and Retrosheet scores."""

from collections import Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from collect_2025_games import REGULAR_END, REGULAR_START, TEAMS_2025, is_neutral_site


MLB_CODES = {
    108: "LAA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHC", 113: "CIN",
    114: "CLE", 115: "COL", 116: "DET", 117: "HOU", 118: "KCR", 119: "LAD",
    120: "WSN", 121: "NYM", 133: "ATH", 134: "PIT", 135: "SDP", 136: "SEA",
    137: "SFG", 138: "STL", 139: "TBR", 140: "TEX", 141: "TOR", 142: "MIN",
    143: "PHI", 144: "ATL", 145: "CHW", 146: "MIA", 147: "NYY", 158: "MIL",
}
RETRO_CODES = {
    "ANA": "LAA", "CHA": "CHW", "CHN": "CHC", "KCA": "KCR", "LAN": "LAD",
    "NYA": "NYY", "NYN": "NYM", "SDN": "SDP", "SFN": "SFG", "SLN": "STL",
    "TBA": "TBR", "WAS": "WSN",
}
NEUTRAL_VENUES = {2397, 6130, 2735}  # Tokyo Dome, Bristol, and Bowman Field.


def retrosheet_games(path: Path, season: int = 2025) -> list[dict]:
    records = []
    with ZipFile(path) as archive:
        for name in (f"{season}.EBA", f"{season}.EBN"):
            game = {}
            with archive.open(name) as data:
                for row in csv.reader(io.TextIOWrapper(data, encoding="latin-1")):
                    if not row:
                        continue
                    match row:
                        case ["id", game_id]:
                            if game:
                                records.append(game)
                            game = {"id": game_id}
                        case ["info", key, value]:
                            game[key] = value
                        case ["line", side, *inning_scores]:
                            scores = [int(score) for score in inning_scores if score.lower() != "x"]
                            game[f"runs_{side}"] = sum(scores)
                            game[f"innings_{side}"] = len(scores)
                            game[f"batting_runs_{side}"] = game.get(f"batting_runs_{side}", 0)
                        case ["stat", "bline", _, side, _, _, _, runs, *_]:
                            key = f"batting_runs_{side}"
                            game[key] = game.get(key, 0) + int(runs)
            if game:
                records.append(game)
    if len({g["id"] for g in records}) != len(records):
        raise ValueError("Duplicate Retrosheet game IDs")
    for g in records:
        if any(g[f"runs_{side}"] != g[f"batting_runs_{side}"] for side in (0, 1)):
            raise ValueError(f"Retrosheet batting/inning score mismatch for {g['id']}")
    return records


def reconcile_season(schedule_path: Path, retrosheet_path: Path) -> pd.DataFrame:
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    source = [g for day in schedule["dates"] for g in day["games"]]
    statuses = Counter(g["status"]["detailedState"] for g in source)
    if statuses.keys() - {"Final", "Completed Early", "Postponed"}:
        raise ValueError(f"Review unexpected schedule statuses: {statuses}")
    resumptions = {g["gamePk"]: g for g in source if "resumedFrom" in g}
    official = []
    for game in source:
        if game["status"]["detailedState"] == "Postponed" or "resumedFrom" in game:
            continue
        if game["gameType"] != "R" or game["season"] != "2025" or game.get("isTie"):
            raise ValueError(f"Unexpected 2025 regular-season game: {game['gamePk']}")
        home, away = game["teams"]["home"], game["teams"]["away"]
        original = pd.Timestamp(game["officialDate"])
        completion_date = pd.Timestamp(game.get("resumeGameDate", game["officialDate"]))
        if "resumeDate" in game and resumptions[game["gamePk"]]["gameDate"] != game["resumeDate"]:
            raise ValueError(f"Inconsistent MLB resumption: {game['gamePk']}")
        official.append({
            "mlb_game_pk": game["gamePk"], "original_game_date": original, "date": completion_date,
            "order_time_utc": game.get("resumeDate", game["gameDate"]),
            "doubleheader": game["doubleHeader"] != "N", "game_number_in_day": game["gameNumber"],
            "home_team": MLB_CODES[home["team"]["id"]], "away_team": MLB_CODES[away["team"]["id"]],
            "home_score": home["score"], "away_score": away["score"],
            "venue_id": game["venue"]["id"], "venue": game["venue"]["name"],
            "completed_early": game["status"]["detailedState"] == "Completed Early",
        })
    games = pd.DataFrame(official)
    dates = games.original_game_date.dt.date
    if len(games) != 2430 or not games.mlb_game_pk.is_unique or not dates.between(REGULAR_START, REGULAR_END).all():
        raise ValueError("2025 MLB game IDs, dates or count failed QA")
    if games[["home_score", "away_score"]].lt(0).any().any():
        raise ValueError("Negative MLB score")
    if any(type(game[key]) is not int for game in official for key in ("home_score", "away_score")):
        raise ValueError("Non-integer MLB score")
    for side in ("home_team", "away_team"):
        if games[side].value_counts().to_dict() != dict.fromkeys(TEAMS_2025, 81):
            raise ValueError(f"Unexpected designated team exposures for {side}")

    key = ["original_game_date", "home_team", "away_team", "home_score", "away_score"]
    retro = pd.DataFrame([
        (pd.to_datetime(g["date"], format="%Y/%m/%d"), RETRO_CODES.get(g["hometeam"], g["hometeam"]),
         RETRO_CODES.get(g["visteam"], g["visteam"]), g["runs_1"], g["runs_0"], g["id"], g["site"],
         int(g["number"]), g["innings_1"], g["innings_0"])
        for g in retrosheet_games(retrosheet_path) if g["gametype"] == "regular"
    ], columns=key + ["retrosheet_game_id", "retrosheet_venue", "retrosheet_game_number",
                     "home_batting_innings", "away_batting_innings"])
    official_keys = Counter(games[key].itertuples(index=False, name=None))
    retro_keys = Counter(retro[key].itertuples(index=False, name=None))
    if official_keys != retro_keys:
        raise ValueError(f"Score reconciliation failed. MLB only: {official_keys - retro_keys}. "
                         f"Retrosheet only: {retro_keys - official_keys}.")
    # Use doubleheader sequence only to break ties between identical scores.
    games = games.sort_values("game_number_in_day")
    retro = retro.sort_values("retrosheet_game_number")
    games["occurrence"] = games.groupby(key).cumcount()
    retro["occurrence"] = retro.groupby(key).cumcount()
    games = games.merge(retro, on=key + ["occurrence"], validate="one_to_one").drop(columns="occurrence")
    games["is_neutral_site"] = games.retrosheet_venue.isin({"TOK01", "BST01", "WIL02"})
    by_schedule = [is_neutral_site(g.home_team, g.away_team, g.original_game_date.date())
                   for g in games.itertuples(index=False)]
    if (games.is_neutral_site.tolist() != by_schedule or games.is_neutral_site.sum() != 4
            or not games.is_neutral_site.equals(games.venue_id.isin(NEUTRAL_VENUES))):
        raise ValueError("Venue and event-date exclusions disagree")
    venues = games[~games.is_neutral_site].groupby("home_team").venue.unique()
    if not venues.map(len).eq(1).all() or len({v[0] for v in venues}) != 30:
        raise ValueError("Unexpected 2025 home venue assignments")
    if "Steinbrenner" not in venues["TBR"][0] or "Sutter Health" not in venues["ATH"][0]:
        raise ValueError("2025 temporary home venues failed QA")
    return games.sort_values(["date", "order_time_utc", "mlb_game_pk"]).reset_index(drop=True)


def team_game_view(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for side, opposite in (("home", "away"), ("away", "home")):
        view = games.rename(columns={f"{side}_team": "team", f"{opposite}_team": "opponent",
                                     f"{side}_score": "runs_for", f"{opposite}_score": "runs_against"})
        rows.append(view.assign(home_away=side.capitalize()))
    team_games = pd.concat(rows, ignore_index=True)
    team_games = team_games.sort_values(["team", "date", "order_time_utc", "mlb_game_pk"])
    return team_games.assign(season=2025, total_runs=team_games.runs_for + team_games.runs_against,
                             source_game_order=team_games.groupby("team").cumcount() + 1)
