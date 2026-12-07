# Reproducing the opponent-matching analysis

Run from the repository root. The checked environment was Python 3.14.0 with NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1 and Matplotlib 3.11.2. The existing repository package modules must be importable. Python reads the archived files locally and writes new outputs inside this directory. An optional preview directory holds PNGs for visual checks.

~~~powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (New-Item -ItemType Directory -Force tmp/opponent-matching).FullName
.\.venv\Scripts\python.exe -m project_report.final_revision_support.opponent_matching.pairing_analysis
.\.venv\Scripts\python.exe -m project_report.final_revision_support.opponent_matching.pairing_simulation
.\.venv\Scripts\python.exe -m project_report.final_revision_support.opponent_matching.plot_pairing
~~~

For preview PNGs add `--preview-dir tmp/opponent-matching/preview` to the plotting command. Both statistical drivers reuse the existing open-air and venue eligibility rules. The queue and historical data check work independently of the simulation. The largest computation is the six shared-game null families and focal-club power alternatives. Simulation proceeds in batches of 2,000, retaining only the stopping/dispersion summaries from each batch. Regenerating all files does not require downloading Statcast, rebuilding the underlying game exports, or rerunning the prior manuscript’s experiments.

## Inputs and random streams

| Input | Use |
|---|---|
| `data_2021_present/open_air_team_games.csv` | 2021–2023 reference construction, all 2025 comparisons and game schedules |
| `output_historical_park_targets_2024_2026_top_5/historical_references.csv` | Original design factors, venue IDs and shortlist |
| `output_historical_park_targets_2024_2026_top_5/pair_paths.csv` and `project_report/top_five_sprt_results.json` | Assertion targets for chronological dates, scores, evidence and decisions |
| `output_historical_park_targets_2024_2026/historical_references.csv` | All 22 candidates for matched historical selection |
| `data_2012_2026/open_air_team_games.csv` and `output_historical_park_targets_2017_2026_top_5_opponent_runs/` | Secondary replay with the old opponent-runs targets, plus assertion checks against the original long paths |

`pairing_analysis.py` uses diagnostic seed 2026120605, spawning a separate random stream per season/pairing group and then for the long-replay comparison. Each park/group uses the existing conditional hypergeometric helper with 20,000 allocations. `pairing_simulation.py` uses seed 2026120606 and independent child streams for the direct-pair experiment, then a null child and a power child for each of the six heterogeneity generators in script order. Each generator uses 20,000 neutral families and 20,000 focal-club trials per listed true factor. All strategies compared within a trial share the relevant counts. Shared-game neutrality generates each distinct MLB game once for the whole family. Power changes only one focal club at a time. These are finite schedules and sensitivity generators. The analysis does not model the mechanisms that lead to postponements or the actual timing of same-day finals.

## Data dictionary

Dates are MLB calendar dates in the supplied archive. Rates and Wilson bounds are fractions. `chronological_common_sample` is the retrospective control that takes the matched game IDs and re-pairs them by separate overall home and road ranks. `A` uses original directions and factors. `intermediate` uses original clubs and matched historical targets. `B` uses the separate matched historical top five. `A_coors_broad` changes only the sequential upper cutoff. No result pools the Type I budgets of these separately reported families.

| File | Row and columns |
|---|---|
| `opponent_matched_pairs.csv` | One recorded pair for each method, park and 2025 season. Home and road game IDs/opponents, original dates, completion dates and source order identify the inputs. `release_date` comes from the later game, `release_eligible_game` is the later position in the method’s input list and `season_pair` indexes updates. The common-sample release position counts only its retained list. The count columns refer to all runs scored in each game. |
| `historical_matched_park_factors.csv` | One historical candidate. Includes the original all-eligible factor, the pooled chronological-pair factor and the pooled opponent-matched factor, with their candidate/selection flags and matched counts by year. Directions compare the factor with 100. |
| `pairing_sample_summary.csv` | Park and pairing. Eligible counts refer to the full pool of available games. Unmatched counts exclude paired games. `fraction_games_in_pairs` is twice the number of pairs divided by eligible games. `distinct_opponents` is the union of home and road opponents represented. Gaps use the two completion dates. Deadline date columns correspond to the named ordinal pair. |
| `pairing_calendar_availability.csv` | Park, pairing and common calendar deadline. Counts are inclusive of the deadline. `eligible_games_complete` uses the full pool, regardless of pairing. |
| `pairing_dispersion_comparison.csv` | Park and either original or matched pairing in 2025. `conditional_p` is the plus-one MC tail probability, `conditional_bonferroni_p` is adjusted within five parks, and `reached_mc_floor` records zero exceedances. Percentage changes use the named baseline as denominator. |
| `common_sample_dispersion.csv` | Same metrics with all three pairing policies in 2025. `nonempty_pairs` excludes zero-run pairs and can differ from all `completed_pairs`. |
| `historical_dispersion_comparison.csv` | Same diagnostics and separately adjusted p-values within each of the 2021–2023 park-season and pairing groups. |
| `opponent_matched_sprt_results.csv` | One observed policy and park. `sprt_stop_*` is the first realized boundary crossing in the formal two-boundary run. `one_boundary_rejection_*` ignores futility. `diagnostic_first_lower_*` can be after rejection. Unresolved tests consume all pairs. Endpoint p-values use all pairs. `endpoint_reject_bonferroni_five` always uses five endpoints, including on the 440 sequential sensitivity rows. |
| `opponent_matched_likelihood_paths.csv` | All observed updates for each test. `log_lr` is the natural log likelihood ratio; `lr` is its exponential. The final factor and total LR use the full path. Flags distinguish after-SPRT and after-one-boundary continuations. |
| `pairing_simulation_results.csv` | Experiment, scenario, team/family, true factor, policy and metric. Probabilities use all trials. `pairs_consumed` is the mean/median of the earlier boundary time or season horizon. `fitted_pearson_dispersion` summarizes full-path sample dispersion. `comparison` rows report matched minus chronological rejection from paired draws. `family_any_rejection` is the union of the five formal decisions. |
| `pairing_detection_curves.csv` | Each common calendar deadline and every available integer pair deadline per scenario, effect and pairing. `pairs_available_by_deadline` counts releases; `rate` is first formal rejection by that deadline. |
| `long_replay_opponent_matching.csv` | Controlled long opponent-runs comparison, one row per park/policy with its cumulative ten-season tests and full-period dispersion. The original long policy is the one-boundary column. |
| `long_replay_likelihood_paths.csv` | Long paths by season and game IDs, with evidence carried across seasons but no pair crossing a season. `test_pair` counts the entire replay and `season_pair` restarts each season. The score columns here refer to runs allowed, and the release game index is cumulative across seasons. |

Figures and proposed manuscript language are listed in [opponent_matching_findings.md](opponent_matching_findings.md). For source definitions, see `cohort_games`, `queue_pairs`, `historical_selection`, `compare_dispersion` and `replay` in [pairing_analysis.py](pairing_analysis.py), and `ideal`, `null_families` and `power_scenarios` in [pairing_simulation.py](pairing_simulation.py).
