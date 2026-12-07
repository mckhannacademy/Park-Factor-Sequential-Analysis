# Reproducing the final-revision support

Run from the repository root in PowerShell. The project’s `.venv` used Python 3.14.0, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1 and Matplotlib 3.11.2. The forecast-feedback extension also reads prepared Statcast Parquet and uses PyArrow 26.0.1. All analysis operates on the saved snapshots and uses no network. Every listed driver writes only in this support directory, unless the figure driver is explicitly given a directory for PNG previews.

~~~powershell
$env:PYTHONDONTWRITEBYTECODE = `1`
$env:MPLCONFIGDIR = (New-Item -ItemType Directory -Force tmp/final-support).FullName
.\.venv\Scripts\python.exe -m project_report.final_revision_support.forecast_tolerance
.\.venv\Scripts\python.exe -m project_report.final_revision_support.forecast_diagnostics
.\.venv\Scripts\python.exe -m project_report.final_revision_support.sprt_diagnostics
.\.venv\Scripts\python.exe -m project_report.final_revision_support.forecast_feedback
.\.venv\Scripts\python.exe -m project_report.final_revision_support.make_figures
~~~

The model-check and SPRT drivers can run concurrently with tolerance sensitivity. Feedback reads the new tolerance cutoffs; plots read the numerical outputs. The two family simulations take most of the compute time. The tolerance driver took about 15 minutes on the verification machine while other analyses ran concurrently. The tolerance sweep calibrates four profiles and validates ten, each with 5,000 families. It uses 10,000 Kauffman trials for each sustained shift. The original SPRT code regenerates the matched cutoff trial and the historical power sample, with 20,000 trials each. The remaining SPRT simulations use 20,000 paths for each specified effect. The negative-binomial information check uses 10,000 count paths per shift. The feedback check uses 5,000 families in batches of 250 and compares the 0% and 5% detectors.

## Inputs and seeds

| Driver | Seed and replication | Inputs |
|---|---|---|
| `forecast_tolerance.py` | 2026120601, child streams for calibration, validation, and power | `output_chronological_park_replay/forecast_audit.csv` and `settings.json` through `analysis_monitor_calibration.load_replay`. The dispersion and forecast variant are those in the report. |
| `forecast_diagnostics.py` | 2026120603, independent children for PIT jitter and information check | Same chronological inputs. Held-out dispersion is recomputed from the 2023 errors only and used for 2024. |
| `sprt_diagnostics.py` | Original 2026120229 children 1 and 3 for calibration and archived power. 2026120602 for moderate alternatives. 2026120603 for 20,000 opponent-runs conditional allocations. The last two uses of 2026120603 are in separate analyses, with the forecast-diagnostic script spawning child seeds. | `../top_five_sprt_results.json`, five- and 22-venue historical archives, and ten-season `historical_references.csv` and `pair_paths.csv`. |
| `forecast_feedback.py` | 2026120604, three children per outcome for shocks and the two Poisson draws | Chronological inputs, `data_2021_present/open_air_games.csv`, `.venv/statcast_cache/prepared/*.parquet`, and new calibrated cutoffs. Uses the exact earlier-date windows reconstructed and cross-checked by `replay_windows`. |
| `make_figures.py` | Deterministic | Numerical outputs below. Add `--preview-dir tmp/final-support/preview` for review PNGs. |

## Data dictionary

Probabilities are fractions in CSV. Intervals with `wilson_` prefixes are marginal 95% Monte Carlo intervals for simulation probabilities. They measure simulation error and are not uncertainty about MLB scoring rates. Differences marked `paired` use the common simulated draws and a normal approximation to the paired difference. No inference is based on those intervals when all trials give identical paired outcomes.

| File | One row per | Key columns and interpretation |
|---|---|---|
| `forecast_tolerance_sensitivity.csv` | Forecast-error profile, tolerance and policy | Deviations and `delta` are fractions, `formal_null` checks the entire mean profile against the corresponding band. `rate` is the probability of any signal across the 44 streams. `analytic` means 56,320, `calibrated` means the profile-maximum operational cutoff. `difference_vs_delta_0` uses the same policy and paired families. |
| `forecast_tolerance_calibration.csv` | Shared calibration profile and tolerance | `profile_specific_cutoff` is determined by the training families. `alarm_threshold` is the maximum of the four estimates. All reported rates in this file are held out. The maximum held-out rate is a descriptive maximum; its profile’s Wilson interval is marginal. |
| `forecast_tolerance_power_curves.csv` | Sustained shift, tolerance, policy and affected-series deadline | An alarm counts only if the first crossing is at or after the onset and no later than the deadline. Pre-change alarms stay in the denominator. |
| `forecast_tolerance_power.csv` | Shift, tolerance, policy and event | `pre_change_alarm` precedes onset, `no_alarm_by_final` is no crossing anywhere, and `no_post_change_detection` includes both no alarm and pre-change alarm. The mean and median delay use successful post-change detections only and count the onset series as 1. |
| `forecast_tolerance_case_replays.csv` | Case, tolerance and policy | Alarm date and series index are empty if censored. `maximum_detector_statistic` and `maximum_over_threshold` use the full diagnostic path, including post-alarm values where present. |
| `sprt_detection_curves.csv` | Park, generating factor scenario, cutoff regime, rule and pair deadline | Unconditional cumulative rejection. The fixed test is zero before its last pair. `matched` uses the archived simulation-calibrated cutoffs. `raw_endpoint_p_cutoff` applies only to the fixed test. |
| `sprt_stopping_summary.csv` | Park, scenario, regime, rule and event | `mean_pairs` and `median_pairs` repeat the rule’s unconditional observation cost. A season with neither boundary consumes all pairs. `unresolved` denotes no rejecting or futility boundary; for the fixed test it denotes terminal nonrejection. A conditional later-upper row uses only futility trials and records the size of that subset in `trials`. The `same_cutoff` events keep the two-boundary upper cutoff for the diagnostic continuation, even in the matched regime. |
| `historical_forecast_diagnostics.csv` | Outcome, season, model and grouping | Use `held_out` for 2024 and `dispersion_estimation` for 2023. `observed_over_expected` is a ratio of sums. The `expected_abs_z` and `discrete_reference_coverage` columns average the corresponding model probabilities at actual forecast means. `within_club_lag_one` pools adjacent observations after centering within club for the overall rows. |
| `historical_forecast_residuals.csv` | Completed historical series, outcome and model | Inputs to grouped diagnostics with standardized residual, PIT and coverage flags. Forecast magnitude quartiles are defined separately by year and outcome. |
| `negative_binomial_information.csv` | True multiplier, tolerance and design multiplier | Expected and simulated log growth averaged over the actual affected forecasts. `mean_empirical_mc_se` is based on per-trial averages. The heuristic series index is blank if the cumulative expected log growth never reaches log(6B). |
| `negative_binomial_information_by_series.csv` | Same configurations by affected series | Per-series expected and simulated increments plus cumulative expected log evidence from the designated onset. |
| `park_dispersion_diagnostics.csv` | Park per analysis | Pairs with total zero remain part of the path but are excluded from Pearson dispersion. MC p-values add one to exceedances and to the number of allocations. Bonferroni is separate within each analysis. |
| `gamma_split_variance_reference.csv` | Analysis | Summary of beta-binomial variance multipliers at observed nonzero pair totals. |
| `sprt_zero_drift_factors.csv` | Ten-season park | Share and park factor where the log likelihood increment against the historical design has zero expectation for positive pair totals. |
| `coors_shortlist_sensitivity.csv` | Candidate family size | Same Coors factor-120 score paths and design target, with the upper cutoff changed. `tested_clubs_in_rank_order` lists the hypotheses included by the historical ranking. |
| `forecast_feedback.csv` | Generating mean, forecast rule, tolerance and policy | Alarm incidence under fixed truth with fixed or rolling forecasts, or predictable rolling truth with the same rolling forecast. The outside-band columns describe the actual conditional means within the simulation. The paired comparison is between fixed and rolling forecasts under fixed truth. The reused calibrated thresholds come from the fixed-forecast tolerance experiment. |

The existing LaTeX report, baseline simulation results and figures were inputs. The new documents explain which results and figures to incorporate in a later revision.
