# Sequential MLB run park factor — 2025 exploratory starter

This starter package downloads 2025 MLB regular-season **game scores** with `pybaseball`, computes a **simple game-level run park factor** as each team-game completes, and provides a model-dependent example of an anytime-valid Poisson likelihood-ratio mixture. It is not a reconstruction of the official Statcast park factor.

## Installation

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Collect and replay 2025

```bash
# Start with the Rockies to verify pybaseball connectivity and output:
python collect_2025_games.py --teams COL

# Compare a few parks:
python collect_2025_games.py --teams COL,CIN,NYY --pause 5

# Full season: fetch team schedules for all 30 clubs (caches each response):
python collect_2025_games.py --teams ALL --pause 5

# Freeze the replay at June 30, 2025:
python collect_2025_games.py --teams ALL --as-of 2025-06-30 --pause 5
```

`pybaseball.schedule_and_record(2025, team)` scrapes Baseball-Reference schedules, and the service may rate-limit or block requests. Downloaded schedules are cached in `output_2025/raw_cache`, so a retry does not refetch successful teams. `--refresh` forces requests. The script stops on errors rather than silently giving an incomplete 30-team analysis; `--allow-partial` allows an explicitly partial dataset. Only completed games are used, not future listed fixtures.

### Verified exploratory replay

The original collector was run for all 30 clubs. The installed `pybaseball` 2.2.7 parser skips the last body row and returned 161 games per club. Its 4,830 rows all matched the official records, and all 30 omitted rows were September 28 team-games. The collector now checks for 81 designated home and 81 designated road games per club before publishing a season-end export. `output_2025_pybaseball_incomplete/` preserves the original run for audit. `requirements.txt` keeps pandas below 3 because the upstream parser uses a chained in-place update on attendance values.

The verified replay uses cached MLB schedule data and the local Retrosheet `2025box.zip`. An independent comparison matched scores, opponents and official dates for all 2,430 games. Venue IDs agree on the four neutral games. The remaining 2,426 games give 4,852 team-game records. The replay assigns a suspended final to its MLB resumption date, so it enters a cutoff only after that date. Within a club-day, games are ordered by scheduled start or resumption time. [MLB 2025 schedule API](https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2025&gameType=R&hydrate=venue) · [Retrosheet 2025 release](https://www.retrosheet.org/fall2025release.html)

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe analysis_exploratory.py
.venv/Scripts/python.exe analysis_exploratory.py --as-of 2025-06-30
.venv/Scripts/python.exe simulation_exploratory.py
```

The season-end and June 30 results are in `output_2025_exploratory/` and `output_2025_exploratory_2025-06-30/`. Each folder has game and pair paths, club summaries, figures and the data QA record. The season-end folder also has the Statcast comparison and simulations. `data_qa.json` describes the unit and assumptions of each table. Simulation designs, null classifications, fixed seed, Wilson Monte Carlo intervals and censored counts are in `simulation_operating_characteristics.csv`. Dates in the simulation refer to an illustrative balanced 160-game calendar. `statcast_runs_comparison.csv` joins the one-year 2025 `R` column by venue ID. Statcast compares batter and pitcher performance across parks and controls for handedness. [2025 Statcast Runs leaderboard](https://baseballsavant.mlb.com/leaderboard/statcast-park-factors?type=year&year=2025&rolling=1&condition=All&parks=all&stat=index_runs)

The code audits three different hypotheses. The paired e-process assumes a binomial half-split conditional on earlier pairs and the current total. The clipped sensitivity replaces it with conditional mean zero for the difference of game totals capped at 20. The season-end comparator assumes the two aggregate counts are independent Poisson and uses the home exposure share as its conditional binomial probability under equal rates. The pair test can react to local shifts despite equal season-average expected rates. Its two-sided crossing leaves direction descriptive, and the 30-club Bonferroni threshold of 600 uses the union bound under valid individual tests. Overlapping games make the club results dependent.

For independent study, write down which games, partial scores and schedule information your filtration reveals before a test update. Check whether the binomial split still holds after one score in the pair is known. Verify the conditional expectation of each likelihood-ratio factor before considering the mixture and the crossing rule. Decide whether your question concerns equality in each pair, season-average scoring, or a venue effect adjusted for the schedule. The reference files are exploratory material under the course AI policy.

### Outputs in `output_2025/`

| File | Description |
|---|---|
| `raw_cache/schedule_2025_{TEAM}.csv` | Cached unnormalized pybaseball schedule responses |
| `team_games_2025_all_venues.csv` | One record per completed team-game, with a neutral-site flag |
| `team_games_2025_eligible.csv` | Same, excluding known neutral-site games unless `--include-neutral` |
| `sequential_run_park_factors_2025.csv` | One row per eligible team-game, with running totals, exposure counts and descriptive PF |
| `paired_poisson_eprocess_diagnostic_2025.csv` | One row per completed home/away pair: illustrative model-based e-value and anytime p-value |
| `metadata.json` | Coverage, missing clubs, date cutoff, source, warnings and venue filtering |

MLB games occur in two club logs when all 30 teams are included; *do not* interpret these as unique MLB game IDs. Same-day doubleheaders use the team schedule's original row order. No score data from past 2025 season-end dates is used in earlier snapshots; avoid using the full-season endpoints to select modeling parameters.

## Formula and updates

For one franchise, let `R_game = runs_for + runs_against` in each game. After game `t`:

```text
Run PF_t = 100 * (sum_home R_game / n_home) / (sum_away R_game / n_away)
```

This uses both teams' runs to reduce dependence on a franchise's lineup alone. Unequal home/away game counts are handled by dividing by the number of games in each group. When either game count is zero or no runs have yet been scored in the away sample, the ratio is undefined (NaN).

Example for a new game:

```python
from sequential_run_pf import ParkFactorState, update_park_factor

state = ParkFactorState()
state = update_park_factor(state, is_home=True, runs_for=6, runs_against=4)
state = update_park_factor(state, is_home=False, runs_for=2, runs_against=3)
print(state.run_park_factor)  # 200.0 in this invented two-game example
```

## Open-air club replay, 2021–2026

Run `python analysis_open_air.py` with `data_2021_present/open_air_team_games.csv` to replay the primary paired test for the 22 regularly open-air clubs. The analysis uses games at open-air venues and starts a fresh test for each club-season. Its e-value boundaries are 440 for 22 clubs in one season and 2,640 for all 132 club-season tests as one family. The results and reference settings go to `output_open_air_2021_2026/`.

## Historical alternatives for 2024–2026

Run `python analysis_historical_park_targets.py` to calculate the ordinary park factor from pooled 2021–2023 open-air home and road scoring rates for each club and venue. The paired Poisson test uses that factor as its fixed directional alternative against 100. Pairing starts fresh each season, and the e-value continues across seasons for the same venue. The 5% Bonferroni family contains the 22 historical tests, giving a boundary of 440. A park with no reference for the same club and venue has no test. The reference factors, annual summaries, first crossings, and pair paths go to `output_historical_park_targets_2024_2026/`.

Use `python analysis_historical_park_targets.py --top-parks 5` to select the five references farthest from 100 before the replay. The 5% Bonferroni boundary is 100, and results go to `output_historical_park_targets_2024_2026_top_5/`.

Add `--opponent-runs-only` to use runs scored by the focal club's opponents for the reference factors, the selection, and every holdout update. With both flags, results go to `output_historical_park_targets_2024_2026_top_5_opponent_runs/`. The resulting factor is the ratio of runs allowed per home game to runs allowed per road game, scaled by 100.

For the 15-season replay, build the expanded dataset with `python collect_open_air_games.py --first-season 2012`. Then run `python analysis_historical_park_targets.py --source data_2012_2026/open_air_team_games.csv --reference-years 5 --top-parks 5 --rank-by highest --opponent-runs-only`. The 2012–2016 factors set the alternatives and shortlist for 2017–2026. The five-park e-value boundary is 100. Results go to `output_historical_park_targets_2017_2026_top_5_highest_opponent_runs/`.

Run `python analysis_fixed_park_targets.py` to test those same five opponent-run references once at the end of the 2024–2026 holdout. It uses all eligible games, a separate baseline for each season, and series-clustered uncertainty. The results include a conditional Poisson sensitivity check and Bonferroni-adjusted p-values for both calculations.

## Player-adjusted Statcast replay

Run `python collect_statcast_turns.py` to cache verified 2021–2026 open-air batting turns, then `python collect_statcast_turns.py --repair` to check missing scoring events against the full-pitch downloads. The cached data live in `.venv/statcast_cache/`. The collector compares both teams' run totals with the verified schedule and records any games that cannot be reconciled.

Run `python analysis_statcast_park_targets.py` to fit the 2021–2023 batter and pitcher baseline, select the five most extreme adjusted references, and test those directions on opponent scoring from 2024–2026. The model adjusts for the batter, pitcher, handedness matchup, and home batting. It uses the recorded batting opportunities as exposures, with population effects for players absent from the reference period. The factor compares matchup-adjusted scoring at the focal club's home venue with its open-air road games. This is a Statcast-style estimate conditional on the observed matchups and opportunities.

The replay uses one-sided series-clustered tests on nine scheduled dates and adjusts across five parks and nine looks. The endpoint column gives the separate five-park fixed correction. Run `python simulation_statcast_park_targets.py` to check the error rate and power on the historical game schedules with simulated overdispersed, within-series-correlated scores. Results go to `output_statcast_park_targets_2024_2026/`.

Use `python analysis_statcast_park_targets.py --metric home_runs` to fit the player baseline and select the five reference parks using opponent home runs. One recorded `home_run` event counts as one, independent of the number of runs it drives in. Results go to `output_statcast_home_run_targets_2024_2026/`. Point the calibration script at that folder with `--output-dir output_statcast_home_run_targets_2024_2026` to evaluate the home-run design.

Add `--multiplicity bh` to apply Benjamini–Hochberg across the five parks. For monitoring, first multiply each park's smallest p-value so far by the nine planned looks and cap it at one. For the fixed endpoint, apply BH directly to the five endpoint p-values. This targets false discovery rate under suitable dependence assumptions. Home-run results using BH go to `output_statcast_home_run_targets_2024_2026_bh/`.

## Adjusted open-air park factors, 2025

Run `python adjusted_park_factors.py` on `data_2021_present/open_air_games.csv`. The model fits both teams' runs with venue, batting club, fielding club, home batting status, and month terms. The factor scales the fitted venue multiplier to 100 at the geometric mean of the 22 tested parks. Standard errors account for overdispersion and dependence within each series. The resulting intervals are model-based and approximate.

The season-end analysis adjusts across 22 parks. A separate monitoring analysis divides the 5% family error budget across five scheduled looks from May 31 through September 28, with half reserved for the final look. An interval wholly inside 97–103 supports practical neutrality. An interval wholly above 103 or below 97 supports a practically meaningful difference. `detection_timing.csv` records the first scheduled look for each conclusion, plus the first exclusion of 100. The CSVs and season-end plot go to `output_adjusted_open_air_2025/`.

Run `python simulation_adjusted_parks.py` to assess both designs on the 2024 schedule with the model refit at each look. The simulation uses fitted opponent and time effects and estimates scoring variability at the series, game, and score levels from 2024 data. Use `--shared-shock-stress` to check the sensitivity to positive dependence within games and series. The operating-characteristics tables include Monte Carlo intervals.

## Critical inferential caveat

The separate `paired_poisson_eprocess()` is a **conditional Poisson null-model diagnostic**. It matches the kth home-game total with the kth away-game total and releases a pair only when both games are observed. Under a *strong* model of independent Poisson counts with equal pre-pair rates, a fixed alternative share `q` creates a likelihood-ratio martingale. The default two-sided 50/50 mixture targets park factors 105 and approximately 95.24. The test compares the e-value with `1/alpha`, and the running maximum yields an anytime p-value.

Real games can have overdispersion, varying opponents and pitching, home batting advantage, schedule imbalance, different inning lengths, and venue changes. Under those violations, calling the e-process 'anytime valid' without qualification would be incorrect. Neither the estimate nor its diagnostic is an actual causal test of stadium effects. Consult `CODEX_INSTRUCTIONS.md` for auditing, simulation calibration, and sensitivity tasks.

## 2025 venue details

Known neutral venues are excluded for **both** teams: Tokyo Series (Cubs vs Dodgers, March 18-19), Speedway Classic (Reds vs Braves, August 2-3 window), and Little League Classic (Mets vs Mariners, August 17). Review whether other park changes occurred. The 2025 Rays home venue was **George M. Steinbrenner Field**, not Tropicana Field, and 2025 Athletics played at **Sutter Health Park**. The Athletics Baseball-Reference code is `ATH`.

## Course and provenance

The uploaded course syllabus permits AI brainstorming but says submitted work must be student-authored. Use this package for independent study, validation and experimentation; independently implement, check and write whatever is ultimately submitted. Primary sources and links are documented in `CODEX_INSTRUCTIONS.md`.
