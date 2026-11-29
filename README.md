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

## Stadium changes with e-detectors, 2025–2026

Run `python analysis_stadium_changes.py` using the prepared Statcast cache described above. Reading the cached Parquet files requires `pyarrow`. The replay uses the verified open-air schedule and tracks runs and home runs scored by both clubs in each completed home series. It fits the existing batter, pitcher, handedness, home batting, venue, and season model on 2022–2024. For each metric it freezes the player fit, each park's historical scoring multiplier, and the pooled series overdispersion. The venue multiplier is the historical observed count divided by the historical matchup-adjusted expected count. It sets the scoring baseline for that same club and venue. A new home venue needs its own reference. Oakland has no replay updates, and the Athletics' games at other venues do not enter its stream.

For each completed series, the working null is a Gamma–Poisson count with the frozen baseline mean and dispersion. The detector compares that model with six fixed higher and lower rate alternatives. For each rate ratio, multiply the previous statistic plus one by the current likelihood ratio. The extra one starts a fresh path each series, allowing the e-Shiryaev–Roberts (e-SR) detector to pick up a later shift. Average the six statistics for a two-sided alarm. The fixed-start comparison averages the same six likelihood ratios accumulated from the first 2025 series. [Shin, Ramdas and Rinaldo, *E-detectors*](https://nejsds.nestat.org/journal/NEJSDS/article/59/text)

The raw e-SR boundary controls mean time to a false alarm under valid conditional likelihood ratios. For the planned 64-series replay per stream, the probability of crossing a boundary `b` by series 64 is at most `64 / b` under that working null. The analysis uses `b = 64K / 0.05`, with `K` counting the reference venue streams for both metrics. The fixed-start comparison has its own family budget at `K / 0.05`. Each claim requires the conditional count model to hold given information available before the update. The replay estimates its baseline and dispersion from historical data and conditions on realized lineups, pitchers, and batting opportunities. Weather, run-environment drift, and aging player estimates can all move the statistic. Treat an alarm as grounds to investigate a scoring shift. The first crossing date records when evidence accumulated, and the direction or cause needs independent evidence.

Camden Yards pulled in and lowered its left-field wall before 2025. The 2022–2024 reference covers the previous wall configuration. Kauffman Stadium moved its fences inward before 2026, giving the detector a season of replay before the documented change. Both are retrospective checks using dates supplied by the clubs. [Orioles ballpark ground rules](https://www.mlb.com/orioles/ballpark/ground-rules) · [Royals dimensions announcement](https://www.mlb.com/royals/press-release/royals-announce-new-dimensions-for-kauffman-stadium)

The files in `output_stadium_changes_2025_2026/` include series paths, first alarms, reference multipliers, seasonal observed-to-reference ratios, and a plot of the two documented changes. `simulation.csv` reports false-alarm rates across venues separately for each metric under the working model, extra series variation, and a baseline that underpredicts by a factor of 1.15. It also reports power for persistent −20%, +20%, and +40% shifts starting with each park's first series of the documented change season, with early alarms and median delay among detections. These simulations hold fitted exposures fixed, use independent venue streams within each metric, and include Wilson Monte Carlo intervals.

### Replay findings

| Venue and change | Home runs after the change | First e-SR alarm |
|---|---:|---|
| Camden Yards, 2025 | 228 observed vs. 169.7 expected, +34% | July 30, 2025, after 18 home series |
| Kauffman Stadium, 2026 | 196 observed vs. 154.6 expected, +27% | No crossing |

Total runs triggered no e-SR alarm at either venue. Kauffman's fixed-start runs comparison crossed in June 2025, during a low-scoring stretch before the fences moved. Wrigley Field, Comerica Park, and Angel Stadium also crossed the home-run e-SR threshold during the replay. The venue alarms file records the dates for follow-up.

In 2,000 simulated replays on Kauffman's schedule, e-SR detected a 20% increase beginning in 2026 in 44.0% of runs trials and 3.3% of home-run trials. The fixed-start comparison detected 12.0% and 1.2%, respectively. More frequent scoring events gave the runs detector greater power for the same proportional shift in these simulations. Under the working null, the e-SR runs analysis signaled at some venue in 0.7% of trials. Adding mean-one series shocks with variance 0.05 raised that rate to 57.4%. Calibrate scoring variability and baseline drift before relying on the nominal alarm cutoff in live use.

## Chronological replay and matched comparisons

Run `python analysis_chronological_replay.py` with the verified open-air schedule and prepared Statcast cache. Before each series, a historical Poisson model predicts each club's score per scheduled game using batting and pitching clubs, venue, opener month, home batting status, and the latest training season. Training uses 2022–2023 for the 2024 forecast check and 2022–2024 for the 2025–2026 replay. The prior-league forecast updates the scoring level with other historical home venues' finals from the previous 28 calendar days, with a 20-game weight on the historical level. Same-day and focal-venue scores are excluded. The monitor updates when the last game in the reconstructed series is final. Home-run updates use verified Statcast games.

The 2024 forecast check covers 1,773 games. Observed totals were 94.6% of the frozen forecast for runs and 92.6% for home runs. The prior-league adjustment brought those figures to 98.1% and 98.3%. All four monitors stayed below their cutoffs under both forecasts. The check covers one historical season and includes parks that may have changed.

The pooled-start e-process begins at the first 2025 series. The season restart splits the error budget between the two openers. The e-SR detector starts a new path at each series and uses a 64-series horizon. The end-only scan evaluates the same statistic at the last series of 2026. Each method and forecast combination has a separate 5% family budget across 44 club/metric streams under the working conditional Gamma–Poisson model, with dispersion estimated from earlier out-of-time forecasts. The timing audit records the latest final used by each forecast. Series composition is reconstructed from the schedule as played. Predictions use no realized lineups or batting opportunities. A live false-alarm bound requires the conditional count model, including its dispersion, to hold.

### Comparison to feature

**Camden Yards and the Athletics' move show two patterns in the same home-run monitor.** Camden exceeded its prior-league forecast by 30% in 2025 and 8% in 2026. The pooled monitor crossed after seven home series on May 15, 2025, and e-SR crossed after 18 on July 30. The end-only scan stayed below cutoff. Sutter Health Park exceeded the transported Oakland forecast by 44% in 2025 and 67% in 2026. Its e-SR home-run stream crossed on September 14, 2025 under the prior-league forecast and April 19, 2026 under the frozen forecast. Both end-only scans crossed for Sutter.

The Kauffman runs simulations show how onset timing affects the comparison. For a 20% increase starting in the first 2025 series, pooled start detected 73.0% and e-SR detected 59.6%. Moving the same increase to the 13th home series lowered pooled start to 29.9% and e-SR to 42.4%. For a larger 40% increase starting in the 13th home series of 2026, pooled start detected 4.7%, season restart 22.9%, e-SR 51.2%, and the end-only scan 46.7%. Within each comparison, methods share the simulated scores, forecasts, and onset. They have the same nominal error budget, and realized false-alarm rates can differ. [Royals dimensions announcement](https://www.mlb.com/royals/press-release/royals-announce-new-dimensions-for-kauffman-stadium)

### Camden Yards batting-side checks

Camden pulled in and lowered its left-field wall before 2025. Visiting right-handed hitters went from 24.8 home runs per 1,000 batting turns in 2022–2024 to 32.8 in 2025 at Camden. Their rate in Baltimore road games fell from 35.5 to 29.4. The ratio of home change to road change was 1.60, with a series-bootstrap interval of 0.99–2.65. Using 2024 alone gives 1.38 with a wider interval. Among the six right-handed batting profiles in the returning Orioles cohort, the Camden rate was 31.4 in 2024 and 31.5 in 2025, while the road rate fell from 32.8 to 16.9. The cohort requires at least 20 total batting turns in each season/location combination. Batting side is measured per turn. The cached fields do not capture where the ball was hit. [Orioles ballpark ground rules](https://www.mlb.com/orioles/ballpark/ground-rules)

### Athletics location checks

The transported Oakland forecast applies the old venue coefficient to Sutter games with the scheduled clubs. In the descriptive comparison, combined home runs per game were 1.93 in Oakland in 2022–2024, 2.84 at Sutter in 2025, and 3.17 there in 2026. The Athletics' open-air road games averaged 2.63, 2.67, and 1.83. The 2025 Sutter-vs-Oakland rate increase relative to the road change was 1.45 overall (series-bootstrap interval 1.09–1.91) and 1.73 for opponents (1.20–2.55). Both sides contributed to the 2026 home/road divergence. The six Las Vegas Ballpark games averaged 5.83 combined home runs and are tabulated separately. Rosters, opponents, road venues, and weather can differ across periods, so the relocation result is an observed scoring change with several possible contributors. [Athletics' Sacramento opener](https://www.mlb.com/athletics/news/a-s-ready-for-home-opener-at-sutter-health-park) · [Athletics' six-game Las Vegas homestand](https://www.mlb.com/news/athletics-las-vegas-series-june-2026)

The `output_chronological_park_replay/` directory contains the timing audit, 2024 validation, alarms, matched simulations, case plot, Camden rates, and Athletics location and home/road splits. Camden rates are per 1,000 recorded batting turns. Athletics rates are per game. The descriptive bootstrap intervals resample completed series within each period and location and are marginal across comparisons.

## Report sensitivity analyses

Run `python analysis_monitor_calibration.py` after the chronological replay. The report's rules share a nominal error budget and can have different realized false-alarm rates. This check estimates a separate cutoff for each rule from its simulated maximum over the 44 streams and its permitted looks. It uses 5,000 working-null draws to choose cutoffs and independent draws to evaluate them. A fifth rule evaluates the same e-SR statistic at both season endpoints. `paired_power_differences.csv` accounts for the use of the same simulated scores in comparisons against pooled start.

Under the working null the report cutoffs gave family alarm rates between 0.04% and 1.40%. The simulation-matched cutoffs gave 4.70%–5.50%. For a persistent 20% runs increase on Kauffman's schedule starting at the 2025 opener, pooled start detected 78.3% and every-series restart detected 74.2%. Moving the same shift to the 13th home series gave 39.8% and 60.8%, respectively. The annual and two-season endpoint rules detected 65.7% and 68.4% of those midseason shifts by the end of the replay. They trade earlier decisions for a lower simulation-matched cutoff.

The simulation holds the replay forecasts fixed. The working null uses independent count draws, including across outcomes for a given series. At the matched cutoffs, increasing dispersion by 50% at fixed means raised family alarm rates to 16.9%–24.2%. Shared 14-day rate shocks that preserve the marginal count law raised them to 12.8%–16.6%. The simulation-matched cutoffs are a comparison under the fitted design. Their performance depends on the assumed joint model.

Under both sets of cutoffs, the every-series home-run detector flagged Camden in 2025, while the annual endpoint scan stayed below cutoff. Sutter crossed the simulation-matched annual cutoff at the end of 2025 and the report's more conservative annual cutoff in 2026. Treat the simulation-matched historical alarm dates as sensitivity checks.

The timing audit found complete coverage of all 3,551 games in the monitored two-season sample. Each opener was after the preceding series had finished at that club, and every league input final preceded the opener. The audit uses the schedule as played. In 2024, six of 22 clubs' runs totals and eight home-run totals differed from their forecasts by more than 10%, despite close aggregate totals. Runs and home-run forecast errors from the same series had a correlation of 0.58.

Run `python analysis_camden_placebos.py` with the same verified schedule and Statcast cache. It compares adjacent seasons for visiting hitters and repeats each comparison for batters with at least five or ten turns in each season-location cell. The visiting right-handed home-versus-road ratio was 1.47 from 2023 to 2024 under the same documented wall configuration, compared with 1.38 from 2024 to 2025. The 2024-to-2025 comparison with at least five turns per cell gave 1.73 (21 batters, exploratory series-bootstrap interval 0.63–5.03). These comparisons put the wall-change estimate in the context of year-to-year variation. Small-cohort intervals condition on bootstraps with a defined ratio. [Orioles ballpark ground rules](https://www.mlb.com/orioles/ballpark/ground-rules)

The results are in `output_monitor_calibration/`. Use `historical_forecast_check.csv` for forecast calibration by year and outcome, `family_false_alarms.csv` and `matched_power.csv` for simulation results, `replay_cutoff_sensitivity.csv` for retrospective crossing dates, and `camden_placebos.csv` for rates by season, batting side, and hitter cohort.

## Critical inferential caveat

The separate `paired_poisson_eprocess()` is a **conditional Poisson null-model diagnostic**. It matches the kth home-game total with the kth away-game total and releases a pair only when both games are observed. Under a *strong* model of independent Poisson counts with equal pre-pair rates, a fixed alternative share `q` creates a likelihood-ratio martingale. The default two-sided 50/50 mixture targets park factors 105 and approximately 95.24. The test compares the e-value with `1/alpha`, and the running maximum yields an anytime p-value.

Real games can have overdispersion, varying opponents and pitching, home batting advantage, schedule imbalance, different inning lengths, and venue changes. Under those violations, calling the e-process 'anytime valid' without qualification would be incorrect. Neither the estimate nor its diagnostic is an actual causal test of stadium effects. Consult `CODEX_INSTRUCTIONS.md` for auditing, simulation calibration, and sensitivity tasks.

## 2025 venue details

Known neutral venues are excluded for **both** teams: Tokyo Series (Cubs vs Dodgers, March 18-19), Speedway Classic (Reds vs Braves, August 2-3 window), and Little League Classic (Mets vs Mariners, August 17). Review whether other park changes occurred. The 2025 Rays home venue was **George M. Steinbrenner Field**, not Tropicana Field, and 2025 Athletics played at **Sutter Health Park**. The Athletics Baseball-Reference code is `ATH`.

## Course and provenance

The uploaded course syllabus permits AI brainstorming but says submitted work must be student-authored. Use this package for independent study, validation and experimentation; independently implement, check and write whatever is ultimately submitted. Primary sources and links are documented in `CODEX_INSTRUCTIONS.md`.
