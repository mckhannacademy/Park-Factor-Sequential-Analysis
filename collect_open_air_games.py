"""Build an open-air MLB regular-season dataset from cached sources."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

import pandas as pd

from collect_2025_games import validate_cross_team_consistency
from data_2025_exploratory import MLB_CODES, RETRO_CODES, retrosheet_games, team_game_view


SEASON_COUNTS = {2012: 2430, 2013: 2431, 2014: 2430, 2015: 2429, 2016: 2428, 2017: 2430, 2018: 2431,
                 2019: 2429, 2020: 898, 2021: 2429, 2022: 2430, 2023: 2430, 2024: 2429, 2025: 2430, 2026: 2429}
NEUTRAL_VENUES = {2397, 2535, 2701, 2735, 3949, 4589, 5010, 5150, 5340, 5365, 5381, 5445, 6130}
RETRO_TEAM_CODES = {**RETRO_CODES, "OAK": "ATH"}
SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={season}&gameType=R&hydrate=venue"
VENUE_URL = "https://statsapi.mlb.com/api/v1/venues?venueIds={ids}&hydrate=fieldInfo,location"
RETRO_URL = "https://www.retrosheet.org/events/{season}box.zip"
LINESCORE_URL = "https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R&hydrate=linescore"
SPECIAL_SITES_URL = "https://www.mlb.com/news/major-league-games-at-non-mlb-ballparks"
ADMIN_FINAL_URL = "https://www.mlb.com/news/marlins-mets-suspended-game-will-not-be-played"


def read_json(path):
    return json.loads(path.read_bytes())


def entries(feed):
    return [game for day in feed["dates"] for game in day["games"]]


def schedule_records(season, feed):
    raw = entries(feed)
    if len(raw) != feed["totalGames"] or feed["totalGamesInProgress"]:
        raise ValueError(f"Incomplete MLB feed for {season}")
    resumes = {g["gamePk"]: g for g in raw if "resumedFrom" in g}
    cancelled = []
    records, seen_finals = [], {}
    for game in raw:
        status = game["status"]["detailedState"]
        if game["gameType"] != "R" or game["season"] != str(season):
            raise ValueError(f"Unexpected game type or season for {game['gamePk']}")
        if status == "Cancelled":
            cancelled.append(game["gamePk"])
        if status in {"Postponed", "Cancelled"} or "resumedFrom" in game:
            continue
        pk = game["gamePk"]
        home, away = game["teams"]["home"], game["teams"]["away"]
        if (status not in {"Final", "Completed Early"} or
                any(type(side.get("score")) is not int or side["score"] < 0 for side in (home, away)) or
                bool(game.get("isTie")) != (home["score"] == away["score"])):
            raise ValueError(f"Unexpected final score or game status for {pk}")
        canonical = {key: value for key, value in game.items() if key != "calendarEventID"}
        if pk in seen_finals:
            if canonical != seen_finals[pk]:
                raise ValueError(f"Conflicting final records for MLB game {pk}")
            continue
        seen_finals[pk] = canonical
        venue = game["venue"]
        resume_venue = venue["id"]
        completion = game.get("resumeGameDate", game["officialDate"])
        order_time = game.get("resumeDate", game["gameDate"])
        if "resumeDate" in game:
            resume = resumes[pk]
            if resume["gameDate"] != game["resumeDate"]:
                raise ValueError(f"Inconsistent MLB resumption for {pk}")
            resume_venue = resume["venue"]["id"]
        if pk == 716404:
            # The scheduled resumption never took place. MLB declared the 1–0 final on Oct 4.
            if (home["score"], away["score"]) != (1, 0):
                raise ValueError(f"Unexpected score for administratively completed game {pk}")
            completion, order_time = "2023-10-04", None
        records.append({
            "mlb_game_pk": pk, "season": season, "original_game_date": pd.Timestamp(game["officialDate"]),
            "date": pd.Timestamp(completion), "order_time_utc": order_time, "doubleheader": game["doubleHeader"] != "N",
            "game_number_in_day": game["gameNumber"], "home_team": MLB_CODES[home["team"]["id"]],
            "away_team": MLB_CODES[away["team"]["id"]], "home_score": home["score"], "away_score": away["score"],
            "venue_id": venue["id"], "venue": venue["name"], "resume_venue_id": resume_venue,
            "completed_early": status == "Completed Early" or pk == 716404,
        })
    if len(records) != SEASON_COUNTS[season] or len({g["mlb_game_pk"] for g in records}) != len(records):
        raise ValueError(f"Completed game count or MLB IDs failed validation for {season}")
    designated = defaultdict(Counter)
    for record in records:
        designated[record["venue_id"]][record["home_team"]] += 1
    primary = {venue: home.most_common(1)[0][0] for venue, home in designated.items() if venue not in NEUTRAL_VENUES}
    for record in records:
        host = primary.get(record["venue_id"])
        record["relocated_makeup"] = host is not None and host != record["home_team"]
    return records, cancelled


def attach_retrosheet(records, path, season):
    by_game = defaultdict(deque)
    retro = sorted(retrosheet_games(path, season), key=lambda g: int(g["number"]))
    for g in retro:
        home = RETRO_TEAM_CODES.get(g["hometeam"], g["hometeam"])
        away = RETRO_TEAM_CODES.get(g["visteam"], g["visteam"])
        day = pd.to_datetime(g["date"], format="%Y/%m/%d")
        by_game[(day, home, away, g["runs_1"], g["runs_0"])].append(g)
    for g in sorted(records, key=lambda game: game["game_number_in_day"]):
        home, away = g["home_team"], g["away_team"]
        hs, aws = g["home_score"], g["away_score"]
        day = g["original_game_date"]
        matches = by_game[(day, home, away, hs, aws)]
        swapped = not matches and g["relocated_makeup"]
        if swapped:
            matches = by_game[(day, away, home, aws, hs)]
        if not matches:
            raise ValueError(f"Retrosheet match missing for MLB game {g['mlb_game_pk']}")
        match = matches.popleft()
        home_side, away_side = (0, 1) if swapped else (1, 0)
        g.update(retrosheet_game_id=match["id"], retrosheet_venue=match["site"],
                 retrosheet_game_number=int(match["number"]), home_batting_innings=match[f"innings_{home_side}"],
                 away_batting_innings=match[f"innings_{away_side}"])
    if any(by_game.values()):
        raise ValueError(f"Unmatched Retrosheet game records for {season}")


def attach_mlb_linescores(records, feed):
    by_id = {g["gamePk"]: g["linescore"] for g in entries(feed) if "linescore" in g}
    for g in records:
        linescore = by_id[g["mlb_game_pk"]]
        for side in ("home", "away"):
            runs = [inning[side]["runs"] for inning in linescore["innings"] if "runs" in inning[side]]
            if not runs or sum(runs) != g[f"{side}_score"] or sum(runs) != linescore["teams"][side]["runs"]:
                raise ValueError(f"Inning scoring failed validation for {g['mlb_game_pk']} ({side})")
            g[f"{side}_batting_innings"] = len(runs)


def venue_metadata(feed, games):
    venues = pd.DataFrame([
        {"venue_id": v["id"], "venue_current_name": v["name"], "roof_type": v["fieldInfo"]["roofType"]}
        for v in feed["venues"]
    ])
    required = set(games.venue_id) | set(games.resume_venue_id)
    if (not venues.venue_id.is_unique or not required.issubset(venues.venue_id) or
            not venues.roof_type.isin({"Open", "Retractable", "Dome", "Indoor"}).all()):
        raise ValueError("Review missing, duplicate, or unrecognized MLB venue roof data")
    return venues.loc[venues.venue_id.isin(required)]


def build_dataset(source, output, first_season=2021):
    seasons = [season for season in SEASON_COUNTS if season >= first_season]
    records, cancelled = [], {}
    for season in seasons:
        games, cancelled[season] = schedule_records(season, read_json(source / f"mlb_schedule_{season}.json"))
        if season < 2026:
            attach_retrosheet(games, source / f"{season}box.zip", season)
        else:
            attach_mlb_linescores(games, read_json(source / "mlb_linescores_2026.json"))
        records.extend(games)

    games = pd.DataFrame(records)
    venue_file = "mlb_venue_fields_2012_2026.json" if first_season < 2021 else "mlb_venue_fields.json"
    venues = venue_metadata(read_json(source / venue_file), games)
    games = games.merge(venues, on="venue_id", validate="many_to_one")
    resume_roofs = games.resume_venue_id.map(venues.set_index("venue_id").roof_type)
    games["disposition"] = "included"
    games.loc[games.relocated_makeup, "disposition"] = "relocated_makeup"
    games.loc[games.resume_venue_id.ne(games.venue_id), "disposition"] = "multiple_venues"
    games.loc[games.venue_id.isin(NEUTRAL_VENUES), "disposition"] = "neutral_site"
    games.loc[games.roof_type.ne("Open") | resume_roofs.ne("Open"), "disposition"] = "roofed_venue"
    games = games.sort_values(["season", "date", "order_time_utc", "mlb_game_pk"])
    included = games.loc[games.disposition.eq("included")].drop(columns=["disposition", "venue_current_name", "resume_venue_id", "relocated_makeup"])
    included = included.assign(
        is_neutral_site=False,
        game_total_runs=included.home_score + included.away_score,
        retrosheet_game_number=included.retrosheet_game_number.astype("Int64"),
    )
    team_games = pd.concat([team_game_view(group).assign(season=season) for season, group in included.groupby("season")],
                           ignore_index=True).drop(columns="game_total_runs")
    validate_cross_team_consistency(team_games)
    if (not games.mlb_game_pk.is_unique or not included.roof_type.eq("Open").all() or
            not team_games.groupby("mlb_game_pk").size().eq(2).all() or
            set(team_games.mlb_game_pk) != set(included.mlb_game_pk)):
        raise ValueError("Final open-air exports failed validation")

    audit_columns = ["season", "venue_id", "venue_current_name", "roof_type", "disposition"]
    venue_audit = games.groupby(audit_columns, as_index=False).size().rename(columns={"size": "games"})
    counts = games.groupby(["season", "disposition"]).size().unstack(fill_value=0)
    counts["completed_regular_season_games"] = counts.sum(axis=1)
    counts["included_team_games"] = 2 * counts["included"]
    counts["last_included_game_date"] = included.groupby("season").date.max().dt.strftime("%Y-%m-%d")
    qa = {
        "season_counts": counts.reset_index().to_dict(orient="records"),
        "cancelled_mlb_game_ids_by_season": cancelled,
        "rules": {
            "roof": "Only venues with MLB fieldInfo.roofType Open qualify. Any retractable or fixed field roof excludes the game.",
            "neutral_sites": "Neutral showcases are excluded. Official club home dates at temporary or secondary home venues qualify when open-air.",
            "venue_moves": "Exclude home games assigned to a club other than the venue's principal home club for that season, and games played in two venues.",
            "date": "Date the final score became available. Use the resumption date for suspended games and the decision date for MLB game 716404. Within a date, use scheduled start or resumption time.",
            "team_game_order": "Source game order counts retained games within each club and season.",
            "retrosheet": f"All {first_season}–2025 dates, matchups and scores match Retrosheet, with batting roles reconciled for relocated games. The 2026 inning totals match MLB linescores.",
            "athletics_code": "ATH identifies the same franchise across seasons; venue_id separates the parks.",
        },
        "excluded_open_air_venue_move_game_ids": games.loc[
            games.disposition.isin({"relocated_makeup", "multiple_venues"}), "mlb_game_pk"].tolist(),
        "sources": {
            "mlb_schedules": [SCHEDULE_URL.format(season=season) for season in seasons],
            "mlb_roof_metadata": VENUE_URL.format(ids=",".join(map(str, sorted(venues.venue_id)))),
            "retrosheet_box_scores": [RETRO_URL.format(season=season) for season in seasons if season < 2026],
            "mlb_2026_linescores": LINESCORE_URL,
            "mlb_neutral_site_history": SPECIAL_SITES_URL,
            "mlb_administrative_final": ADMIN_FINAL_URL,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    included.to_csv(output / "open_air_games.csv", index=False)
    team_games.to_csv(output / "open_air_team_games.csv", index=False)
    venue_audit.to_csv(output / "venue_audit.csv", index=False)
    (output / "data_qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(".venv/park_factor_sources"))
    parser.add_argument("--first-season", type=int, choices=range(2012, 2022), default=2021)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("data_2021_present" if args.first_season == 2021 else f"data_{args.first_season}_2026")
    print(build_dataset(args.source_dir, output, args.first_season).to_string())
