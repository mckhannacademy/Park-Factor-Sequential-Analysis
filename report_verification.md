# Verification of the sole-author ballpark report

**Manuscript audited:** [project_report/park_factor_sprt_sole_author_report.tex](project_report/park_factor_sprt_sole_author_report.tex), SHA-256 `F9FC8B802260D5B7C788E66B2D0C41A2098C07FCC468DBAE371BEB79D2734CAC`. Section and table numbers below refer to that source. The manuscript and original figures were preserved.

## Executive summary

- **The primary selection period is 2021–2023.** The first holdout season is 2024, the main SPRT uses 2025 alone, and the auxiliary replays use 2024–2026. I regenerated the five historical references from the game records and independently recalculated the five endpoint p-values. The values in Table 1 agree with the saved results. The 2022–2024 period belongs to the separate change-detector forecast.
- **Both Coors dates are correct.** At the boundary of 100, 12 games had been completed and all entered six pairs. At the boundary of 440, seven pairs used 14 games out of 19 eligible games completed. The other five were road games awaiting home partners. The likelihood ratios were 141.70 and 1,189.31.
- **Table 2’s formula is correct for this single season.** It is the closed form of an exposure-offset Poisson fit with a 2025 intercept and a home indicator. The first-stage run model uses ridge-penalized categorical coefficients. The intervals use series-clustered sandwich variance and a t critical value, conditional on the fitted first-stage model and the observed batting opportunities.
- **The SPRT simulation keeps futility fixed.** Calibration uses the largest log likelihood ratio strictly before futility, maximized across the five parks. The endpoint test calibrates the smallest exact one-sided p-value across parks. All five one-boundary power results already exist under both cutoffs.
- **The e-detector has a fixed cap in code and a retrospective schedule in the data.** The 44 streams used only 50–53 updates each. The code declares 64 and checks it against the realized lengths. The repository does not establish prospective registration of the cap or an opener-time schedule snapshot. The documented timing audit excludes same-day and later scores from the rolling adjustment, but the games assigned to a series come from finalized records.
- **Table 6 needs a label change.** Under the scenario with scoring 5% above forecast, a threshold crossing is a false alarm for the tolerance null. That same scenario is outside the exact-forecast null. Use “family alarm rate under +5% forecast error” for the comparison. Both analytic guarantees remain conditional on their respective nulls and an enforceable information structure.
- **The data citation needs to cover more than 2025.** The primary game data are MLB Stats API records. Retrosheet boxes verify matchups and scores through 2025. The 2026 checks use MLB linescores. The local archive and code identify the sources. Exact retrieval dates remain uncertain. Both optional figures were generated from stored paths.

## Comment inventory

| LaTeX line | Marked issue | Classification | Resolution |
|---:|---|---|---|
| 26 | Historical reference years | VERIFIED | 2021–2023 for the primary shortlist. See §1.1. |
| 87 | 19 games at Coors’ second crossing | VERIFIED | 19 eligible finals, 14 included, five unpaired road games. See §1.2. |
| 92 | Endpoint adjustment and cutoff | VERIFIED | Bonferroni across five, compare displayed p-values with 0.05. See §1.3. |
| 114 | Extend the Coors path | OPTIONAL COMPLETED | New two-panel figure with an April zoom. See §6.1. |
| 131 | Batting-turn model and interval | VERIFIED | Formula matches the single-season estimate. See §2 for the model, sample, and variance formula. |
| 164 | Null calibration and ties | VERIFIED | Order-statistic rule on family maxima, with the SPRT futility boundary fixed. See §3.2. |
| 176 | Meaning of 30 | VERIFIED | Thirty completed home–road pairs. See §3.3. |
| 252 | Plot the ten-season paths | OPTIONAL COMPLETED | New panel figure with a Petco zoom. See §6.2. |
| 272 | Forecast model, adjustment, and dispersion | VERIFIED | Equations and estimates in §4. The separate prospective schedule caveat is PARTIALLY VERIFIED. |
| 316 | Where 64 came from | PARTIALLY VERIFIED | A declared constant enforced against the replay, with no verified record of registration before evaluation began. See §5.1. |
| 387 | Data citations and retrieval dates | CORRECTION REQUIRED | Add source-specific entries. Exact retrieval dates remain UNRESOLVED where no record exists. See §7. |

The line 3 search instruction is a comment index. The line 229–230 reproduction comment already specifies the correct 2012–2016 absolute-deviation design.

## 1. Historical selection and 2025 SPRT

### 1.1 Reference period and shortlist

**VERIFIED.** [analysis_historical_park_targets.py](analysis_historical_park_targets.py#L130), `run_analysis` (130–157), splits the input into the first three seasons and later seasons, checks that the last reference score predates the first holdout score, and calls `historical_references` (28–45) on the reference rows. Eligible club/venue combinations need home and road data in all reference seasons. `scoring_summary` (21–25) uses both teams’ runs on eligible games and calculates

$$F=100\frac{\sum_{g\in H}Y_g/n_H}{\sum_{g\in A}Y_g/n_A},\qquad q_*=\frac{F}{100+F}.$$

The direction is the sign of $F-100$. Selection sorts by descending $|F-100|$, then club code and venue ID ascending. Holdout records are merged with the already selected club/venue IDs for home games. Road records may come from games against clubs outside the shortlist. The saved [top-five settings](output_historical_park_targets_2024_2026_top_5/test_settings.json) list 2021–2023 and 2024–2026. [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L41), `read_design` (30–53), checks the top five against the archived ranking of all 22 candidate venues and verifies that every replay row uses its historical $q_*$. `observed_table` (92–109) uses a fresh likelihood ratio on the 2025 block for the main test. The same function produces the pooled and annual-reset comparisons.

Direct regeneration from [open_air_team_games.csv](data_2021_present/open_air_team_games.csv) agreed with the full-precision [historical references](output_historical_park_targets_2024_2026_top_5/historical_references.csv). The last eligibility-filtered reference date was October 4, 2023. The first holdout date was March 28, 2024. The remaining design choices can have been made retrospectively, but the selection calculation itself has no holdout-score inputs.

| Park | 2021–2023 home / road games | Historical factor | $q_*$ | Direction |
|---|---:|---:|---:|---|
| Coors Field | 243 / 176 | 141.165369 | 0.585347 | Higher |
| Petco Park | 241 / 179 | 83.607157 | 0.455359 | Lower |
| Fenway Park | 243 / 159 | 114.735920 | 0.534312 | Higher |
| Citi Field | 243 / 191 | 85.795100 | 0.461773 | Lower |
| Kauffman Stadium | 243 / 180 | 112.573415 | 0.529574 | Higher |

**Suggested LaTeX for lines 26–27**

~~~latex
I ranked the 22 eligible venues by the absolute deviation of their
2021--2023 combined-runs factors from 100 and used the five most extreme
factors to fix the directions and alternatives. The holdout covers
2024--2026. The primary SPRT starts anew in 2025.
~~~

### 1.2 Coors crossing counts

**VERIFIED.** These are first 2025 crossings, with fresh evidence starting at zero on the log scale. I matched [the archived pair rows](output_historical_park_targets_2024_2026_top_5/pair_paths.csv) to the club’s eligible game records through each date. [sequential_run_pf.py](sequential_run_pf.py#L174), `paired_poisson_eprocess` (174–219), pairs the two lists in order and uses the later date and source order for the update. `add_pair_game_numbers` (230–238) attaches the larger of the two games’ positions in the overall eligible game order. [analysis_historical_park_targets.py](analysis_historical_park_targets.py#L60), `replay_holdout` (60–75), renames that position to `season_eligible_game`. [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L75), `observed_stops` (75–89), applies the upper and lower boundaries to the season path.

| 2025 crossing | Completed pairs | Games incorporated | Eligible finals, home / road | Unmatched, home / road | Paired runs, home / road | Paired PF | Likelihood ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| April 10, cutoff 100 | 6 | 12 | 6 / 6 (12) | 0 / 0 | 73 / 35 | 208.5714 | 141.7039 |
| April 19, cutoff 440 | 7 | 14 | 7 / 12 (19) | 0 / 5 | 96 / 43 | 223.2558 | 1,189.3134 |

The April 19 update paired that day’s home game against Washington with the April 11 eligible road game. Five additional eligible road finals were already available. They are included in the count of 19 and excluded from the likelihood ratio. Coors had only one eligible game on each crossing date, so the count “through that day” agrees with the ordered position at the crossing. The factor is $100\sum H/\sum A$. The likelihood ratio uses these same totals, $(2q_*)^{\sum H}[2(1-q_*)]^{\sum A}$. The 440 result is a sensitivity analysis on the same preselected Coors path.

**Suggested LaTeX for line 87**

~~~latex
At the boundary of 100, Coors reached a likelihood ratio of 141.70 on
April 10 using six pairs (12 of 12 eligible games). With the boundary of
440, the same scores would first cross on April 19, at 1,189.31. That
update used seven pairs (14 of 19 eligible games). Five road games
awaited a home match. The paired factors were 208.6 and 223.3.
~~~

### 1.3 Fixed-sample p-values

**VERIFIED.** For each park, let $h=\sum_k H_k$, $a=\sum_k A_k$, using all completed pairs through the last 2025 update even when the SPRT stops early. The code takes $x=h$ for a historically higher park and $x=a$ for a historically lower park. At the least favorable null, $X\sim\operatorname{Binomial}(h+a,1/2)$. The one-sided exact p-value is $p=\Pr(X\ge x)$, including the observed count. On the lower side this is equivalently $\Pr(H\le h)$ at the null. `terminal_evidence` implements $-\log p$ with `binom.logsf(x-1,h+a,0.5)`. `observed_table` exponentiates and reports $p_{\rm adj}=\min(1,5p)$. Compare displayed values with 0.05, or compare raw values with 0.01. This is a separate fixed-sample calculation, distinct from the anytime p-values in `pair_paths.csv`. The exact reference law for the pooled count assumes independent constant-share splits conditional on pair totals.

| Park | Pairs | $h$ | $a$ | Final paired PF | Unadjusted exact p | Bonferroni p | Table 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coors Field | 60 | 710 | 486 | 146.0905 | $5.00910173\times10^{-11}$ | $2.50455087\times10^{-10}$ | $2.50\times10^{-10}$ |
| Petco Park | 60 | 466 | 515 | 90.4854 | 0.06267519 | 0.31337594 | 0.313 |
| Fenway Park | 59 | 548 | 558 | 98.2079 | 0.62957933 | 1 | 1.000 |
| Citi Field | 66 | 578 | 629 | 91.8919 | 0.07503411 | 0.37517053 | 0.375 |
| Kauffman Stadium | 59 | 429 | 504 | 85.1190 | 0.99359997 | 1 | 1.000 |

**Evidence.** [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L61), `terminal_evidence` (61–64) and `observed_table` (98–128). Independently checked with SciPy’s `binomtest(h, h+a, alternative="greater" or "less")` on the archived 2025 pairs and against [top_five_sprt_results.json](project_report/top_five_sprt_results.json). Only Coors rejects by either rule under the working model. The archives also confirm the pooled Citi first crossing on June 5, 2024 (22 pairs), the pooled Coors futility stop on May 18, 2024 (14 pairs), the pooled Coors one-boundary crossing on April 25, 2025, and the annual-reset Coors crossing on April 19 using 300.

**Suggested LaTeX for the Table 1 caption**

~~~latex
The last column gives exact one-sided conditional binomial $p$-values
in the historical directions, Bonferroni-adjusted across the five
parks. Compare the displayed values with 0.05.
~~~

## 2. Matchup-adjusted benchmark

**VERIFIED, with methodological detail to add.** Table 2 uses a separate two-stage analysis. [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L186), `player_adjustment` (186–209), fits on verified 2021–2023 Statcast turns and predicts the observed 2025 turns. The stored fit used 403,412 turn records, 48,464 runs, 1,302 batters and 1,327 pitchers. It inherits the primary shortlist and does not reselect parks from adjusted results.

**Unit and response.** The exact unit is a retained Statcast record keyed by `(game_pk, at_bat_number)`. The collector takes the last available pitch in that batting sequence, using a completed-plate-appearance export by default and a full-pitch game fallback for unreconciled games. A “turn” means one retained record per indexed plate appearance. For each batting side in the game, the response is the last-pitch cumulative batting-side score minus that side’s previous retained score, starting at zero. Score increases between retained observations can therefore be attributed to the next retained turn. Both sides’ final sums must reconcile with game scores. The collector rejects games with missing sides, invalid player/turn records, fewer than 12 retained turns on either side or any score mismatch. The saved 2022 and 2023 audits contain one and two remaining score-mismatch games, respectively. The 2025 cache verifies all 1,859 open-air games before further club/venue filters. [collect_statcast_turns.py](collect_statcast_turns.py#L17), `last_pitch_per_turn`, `fetch_span`, `audit_season`, `repair_games` (17–114). [Statcast CSV field documentation](https://baseballsavant.mlb.com/csv-docs).

**Model and neutral prediction.** Fit a Poisson log-link model to the turn run increments. Its linear predictor is

$$\eta_i=\beta_0+\beta_H I(\text{home batting side})+\beta^{B}_{b(i)}
+\beta^{P}_{p(i)}+\beta^{M}_{m(i)}+\beta^{V}_{v(i)}+\beta^{S}_{s(i)}.$$

Each factor has one coefficient per observed level, encoded as a sparse indicator. The handedness term is a single batter-side/pitcher-throwing-hand interaction category (`stand` and `p_throws`, with unknown values encoded as `U`). Batter and pitcher IDs are distinct factors. The coefficients are penalized fixed-effect estimates, with no random-effect integration. The negative Poisson log likelihood is minimized with an added $\tfrac12\sum_j\lambda_j\beta_j^2$. Penalty weights are 0 for the intercept, 25 each for batter and pitcher coefficients, and 1 each for the home batting indicator, the handedness categories, venue and season. The fit uses scaled L-BFGS-B. Unseen factor levels yield all zeros in that factor block, so a new batter or pitcher gets a zero contribution for that role. “Neutral venue” sets the venue **and season** blocks to zero and retains the intercept, home batting indicator, batter, pitcher and handedness. It defines a zero-coefficient reference for both factor blocks. [analysis_statcast_park_targets.py](analysis_statcast_park_targets.py#L27), `RIDGE`, `NEUTRAL_FEATURES`, `PlayerModel.design`, `fit_players`, `load_turns`, `game_expectations` (27–109).

**Exposure, estimand and uncertainty.** Sum predicted means by game and batting side. For each club’s home game, use the visiting batting side. For each road game, use the home batting side. This gives $e_g$, predicted runs allowed in game $g$. The observed outcome $y_g$ is `runs_against` from that same team-game and is checked against Statcast scoring. Both columns use the identical inner-joined 2025 games, with home games further restricted to the selected park. The benchmark uses eligible games whether or not they appear in a matched pair. Raw PF uses observed runs per game at home divided by observed runs per game away. Adjusted PF uses $100\exp(\widehat\beta)$ from $\operatorname{E}(y_g)=e_g\exp(a_{s(g)}+\beta h_g)$, with $h_g=1$ at home. For this one-season table the model fits the observed totals on both sides, so the manuscript formula $100(O_H/E_H)/(O_A/E_A)$ is exact up to numerical optimization. $O_H,O_A$ are sums of the observed opponent runs and $E_H,E_A$ are sums of $e_g$, by side. For several seasons the same function profiles out one intercept per season and solves a common-ratio score equation, so the pooled formula need not apply.

The code uses a game-level sandwich score for $\beta$ after accounting for the season intercept. Let $T_s=O_{Hs}+O_{As}$, $p_s=E_{Hs}e^{\widehat\beta}/(E_{As}+E_{Hs}e^{\widehat\beta})$ and $\widehat\mu_g=e_g T_s e^{\widehat\beta h_g}/(E_{As}+E_{Hs}e^{\widehat\beta})$. Define $u_g=(h_g-p_s)(y_g-\widehat\mu_g)$, $U_c=\sum_{g\in c}u_g$ for each `(season, series_id)` cluster and $I=\sum_sT_sp_s(1-p_s)$. With $G$ series, $n$ games and $d$ fitted second-stage parameters, it uses

$$\operatorname{SE}(\widehat\beta)=\frac{\sqrt{\frac{G}{G-1}\frac{n-1}{n-d}\sum_cU_c^2}}{I}.$$

Here $d=2$. The degrees of freedom are $\min(G_H,G_A)-1$, where $G_H,G_A$ count unique home and away series. The interval is $100\exp[\widehat\beta\pm t_{1-0.05/(2\cdot5),\,df}\operatorname{SE}(\widehat\beta)]$. Each marginal interval is 99% under the reference approximation, giving nominal simultaneous coverage of 95% by Bonferroni across five. This variance calculation holds first-stage coefficients, expected runs and realized batting opportunities fixed. It includes no first-stage estimation error. [analysis_statcast_park_targets.py](analysis_statcast_park_targets.py#L112), `club_games` (112–124), and [analysis_fixed_park_targets.py](analysis_fixed_park_targets.py#L18), `season_rate_model` (18–57), [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L195), `player_adjustment` (195–209).

| Park | Home / road games | Raw opponent PF | Adjusted PF | Simultaneous interval |
|---|---:|---:|---:|---:|
| Coors | 81 / 60 | 131.3852 | 122.1763 | 93.3490–159.9059 |
| Petco | 81 / 60 | 80.8348 | 84.7192 | 63.2218–113.5263 |
| Fenway | 81 / 59 | 95.1198 | 96.6446 | 67.4115–138.5548 |
| Citi | 80 / 66 | 85.5745 | 88.3151 | 63.7539–122.3384 |
| Kauffman | 81 / 59 | 88.3251 | 88.3578 | 68.3067–114.2947 |

All displayed values agree with [the saved benchmark estimates](project_report/top_five_sprt_results.json). A fresh fit to the existing cache reproduced the intervals and confirmed the closed-form ratio. For Coors, $(O_H,O_A)=(580,327)$ and $(E_H,E_A)\approx(413.6443,284.9272)$. There were 26 home and 19 road series, so $df=18$ and the log-factor SE was 0.093495. All parks had $df=18$ except Citi, with 26 home and 21 road series and $df=20$. The README’s player-adjusted design explicitly uses the opposing offense and its observed opportunities, which supports describing this as the scoring comparison for visiting lineups at the focal park versus opponents on that club’s road schedule. No stronger motivation for choosing opponent scoring or rationale that this isolates the venue was found. The raw and adjusted benchmarks concern a different outcome and sample from the paired combined-runs SPRT. [README.md](README.md#L99), lines 99–106.

**Suggested LaTeX for lines 126–131**

~~~latex
I fitted a ridge-penalized Poisson log-mean model to 2021--2023
Statcast turns, retaining the last pitch by game and plate-appearance
index and measuring the change in the batting side`s score. The
predictors were batter, pitcher, the handedness matchup, venue, season,
and home batting. Venue and season coefficients were set to zero for
prediction, and unseen player coefficients contributed zero.
Predictions for opponents` actual 2025 turns were summed within games.
The adjusted factor is the home multiplier in a game-level Poisson
model with the log predicted runs as an offset. In one season it
equals $100(O_H/E_H)/(O_A/E_A)$. I used series-clustered sandwich
standard errors and Bonferroni-adjusted $t$ intervals across the five
parks, holding the historical fit and batting opportunities fixed.
~~~

## 3. SPRT simulations

### 3.1 Counts, replication and dependence

**VERIFIED.** Under the independent Poisson generator, $A_k\sim\operatorname{Poisson}(9)$ and $H_k\sim\operatorname{Poisson}(9F/100)$, independently within and between pairs. For Poisson or gamma null families the generating rate ratio is 1, while the test still uses the historical $q_*$. The moderate-effect sensitivity sets the Coors generating ratio to 1.10 or 1.20 and retains its historical alternative. For each park the generation length is its actual number of completed 2025 pairs (in shortlist order 60, 60, 59, 66, 59). The same simulated outcomes are passed to all three methods within a trial. Parks are independently drawn when forming a synthetic null family. Unlike this simulation, actual park streams can share games.

For each pair in the gamma scenarios, the home and road Poisson means are $9F G_H/100$ and $9G_A$, respectively, with $G$ having shape 8 and scale 0.125 (mean 1, variance 0.125). In the shared case $G_H=G_A$ within a pair. The independent case uses separate draws for the two games. Counts are independent conditional on the multipliers. At $F=100$ the marginal variance per game is $9+9^2/8=19.125$ in either gamma case. Only the shared multiplier preserves the conditional binomial split. The independent multiplier case is a stress test under equal mean scoring, with misspecification of the stronger conditional null.

The seed is `2026120229`. `SeedSequence.spawn(4)` assigns separate streams to the observed-split diagnostic, calibration, null validation and power, in that order. There are 20,000 calibration Poisson families, 20,000 fresh null families in each of the three null generators, and 20,000 power seasons for each park’s reference alternative and each extra Coors effect. [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L132), `family_maxima`, `model_checks`, `main` (35–38, 132–183, 237–250). [analyze_park_factor_sprt.py](project_report/analyze_park_factor_sprt.py#L178), `draw_counts` (31–33, 178–183). [simulation_adjusted_parks.py](simulation_adjusted_parks.py#L34), `gamma_multiplier` (34–37).

### 3.2 Matched error calibration

**VERIFIED.** For a park at horizon $K$ let $S_k=\log\Lambda_k$, and let $\ell=\inf\{k:S_k\le\log(0.20)\}$, with $\ell=K+1$ if no lower crossing occurs. The three park statistics are

$$Z_{\rm SPRT}=\max_{1\le k<\ell} S_k,\qquad
Z_{\rm one}=\max_{1\le k\le K}S_k,\qquad Z_{\rm fixed}=-\log p_{\rm final}.$$

The SPRT’s empty maximum is $-\infty$. The futility observation and all later observations are excluded from its rejection maximum. For a given upper cutoff, exceeding it somewhere before futility is equivalent to an actual first upper crossing before futility, so calibration includes the stopping rule. The fixed test uses the **raw** final p-value in §1.3. For each method the simulation takes the maximum of its $Z$ over five parks on each null trial. If $N$ calibration trials were used, select order statistic $r=\lceil(N+1)(1-0.05)\rceil$, with ascending order. Here $N=20{,}000$ and $r=19{,}001$. The cutoff is the next representable floating-point value **above** that log-scale order statistic, via `np.nextafter`. A test using `>=` at that cutoff excludes exact ties with the chosen quantile deterministically. This also handles discrete endpoint p-values. Convert from log evidence to the scale shown below only for reporting.

| Method | Analytic rejection cutoff | Matched rejection cutoff | Held-out Poisson family alarm rate, analytic | Held-out Poisson family alarm rate, matched |
|---|---:|---:|---:|---:|
| SPRT | LR ≥ 100 | LR ≈ 41.37031 | 1.695% | 4.850% |
| One-boundary | LR ≥ 100 | LR ≈ 43.28534 | 1.770% | 4.825% |
| Fixed | raw p ≤ 0.01 | raw p ≈ 0.01073637 | 4.630% | 4.900% |

The manuscript’s rounded 4.85%, 4.83% and 4.90% are supported. Both SPRT versions retain the 0.20 futility cutoff. Analytic thresholds derive from the stated conditional model and Bonferroni. Matched thresholds were fitted and evaluated under an independent simulated Poisson null. The order-statistic rule has a calibration-rank interpretation for an exchangeable new synthetic family. It supplies no claim that a fixed fitted threshold controls error for observed baseball scores or other generators. The archived independent-gamma family rates at the matched cutoffs are 32.635%, 37.325%, and 25.06%, respectively.

**Evidence.** [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L67), `log_evidence`, `family_maxima`, `model_checks` (67–72, 132–183). [analysis_monitor_calibration.py](analysis_monitor_calibration.py#L80), `matched_log_cutoffs` (80–88). [top_five_sprt_results.json](project_report/top_five_sprt_results.json), `operating_characteristics`.

**Suggested LaTeX for line 164**

~~~latex
For each method I calibrated the maximum over the five parks. A park
contributes its largest log likelihood ratio before the fixed 0.20
futility stop for the SPRT, its full-path maximum for the one-boundary
test, or $-\log p_{\rm final}$ for the endpoint test. The cutoff is
the smallest floating-point value above the 19,001st of 20,000
ascending calibration maxima, so a tie at that order statistic does
not reject. Independent Poisson trials evaluate the resulting cutoffs.
~~~

### 3.3 Deadline and additional power results

**VERIFIED.** The reported early deadline is the first 30 **completed pairs**. The simulation operates on the first 30 columns of the arrays and has no calendar-day scale. The early result below uses the analytic upper boundary. All other columns use the last available pair. Values are percentages, rounded to two decimals. Rounding follows the manuscript where already displayed.

| Park | Analytic SPRT by pair 30 | Analytic SPRT final | Analytic one-boundary final | Analytic fixed | Matched SPRT final | Matched one-boundary final | Matched fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coors | 83.97 | 87.70 | 99.57 | 99.99 | 87.89 | 99.76 | 99.99 |
| Petco | 12.11 | 48.00 | 49.19 | 67.36 | 61.25 | 62.74 | 68.42 |
| Fenway | 3.12 | 25.60 | 25.80 | 48.38 | 40.88 | 40.56 | 49.33 |
| Citi | 4.33 | 36.00 | 36.59 | 56.92 | 50.88 | 51.28 | 58.00 |
| Kauffman | 0.70 | 12.65 | 12.67 | 35.67 | 25.29 | 24.56 | 36.69 |

At analytic cutoffs the two sequential rules share the same upper boundary, so they isolate the effect of futility. At separately matched cutoffs that ordering need not hold because the SPRT has a slightly smaller upper cutoff. No simulation rerun is needed for this expanded table. [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L153), `model_checks` (153–183) and the archived `power` entries.

**Suggested LaTeX for line 176**

~~~latex
The early column gives detection by the 30th completed home--road pair.
All other columns use the last available pair for each park.
~~~

## 4. Historical forecasts and series monitoring

### 4.1 Model and predictions

**VERIFIED.** Section 7 uses [analysis_chronological_replay.py](analysis_chronological_replay.py). The earlier player-adjusted replay in `output_stadium_changes_2025_2026/` calls the same low-level detector with different forecasts, input covariates and dispersion estimates.

The training row is one **batting side of one game**. `load_games` (30–53) makes two rows per eligible game. The run response is official home or away runs from the schedule. Statcast runs, if present, must agree. The home-run response is the count of the retained Statcast events equal to `home_run` for that side. A game has either both home-run sides available or neither. Each fit uses the rows with the corresponding outcome available. Separate Poisson log-link regressions fit runs and home runs. Write $Y_{gi}^{(m)}$ for the count for side $i$ of game $g$ and outcome $m$. The fitted model is

$$Y_{gi}^{(m)}\sim{\rm Poisson}(\lambda_{gi}^{(m)}),\quad
\log\lambda_{gi}^{(m)}
=\beta_0^{(m)}+\beta_H^{(m)}I(i\text{ is home})
+\alpha^{(m)}_{\text{batting club}}
+\gamma^{(m)}_{\text{pitching club}}
+\nu^{(m)}_{\text{venue}}
+\xi^{(m)}_{\text{opener month}}
+\zeta^{(m)}_{\text{season}}.$$

The pitching club is the other team. Categorical levels are sorted within the training data and represented by treatment indicators with the first level dropped. The fit is ordinary Poisson maximum likelihood with an intercept and home batting indicator, with no ridge penalty. `fit_poisson_mean` uses Newton iteration with likelihood backtracking. No player identities, lineups or realized plate-appearance exposures enter this forecast. The game sample is open-air games involving at least one of the 22 eligible clubs. Training for both evaluation years is 2022–2024. For the 2024 forecast check the training period is 2022–2023. Training a 2023 forecast for dispersion calibration uses 2022 alone.

During prediction set the season indicator to 2024 in both 2025 and 2026. Use the actual stadium ID except that ATH games at Sutter (2529) are evaluated with Oakland’s ID (10). The categorical design produces an all-zero block for an unseen level, the same coding as the omitted reference. For a venue which remains unseen after the Oakland mapping, the code instead explicitly replaces the entire prediction with missing. The Las Vegas homestand does not enter the monitored ATH stream. The two predicted side means are summed into an unadjusted game mean. Both observed side counts and predicted side means must be present for a game to contribute to the series total.

**Evidence.** [analysis_chronological_replay.py](analysis_chronological_replay.py#L30), `load_games`, `design`, `forecast_year`, `run_replay` (20–59, 87–116, 222–253). [adjusted_park_factors.py](adjusted_park_factors.py#L30), `load_open_air_season`, `fit_poisson_mean` (30–46, 99–122). [output_chronological_park_replay/settings.json](output_chronological_park_replay/settings.json).

### 4.2 Rolling league adjustment

**VERIFIED for calendar-date timing.** Within each evaluation year and outcome, for focal actual venue $v$ and opener date $d_t$, set $\mathcal W(v,d_t)$ to games with recorded final dates in $[d_t-28\text{ days},d_t)$ at other venues designated as the host club’s usual venue. “Usual” is the host’s venue with the most available game IDs in the last training season, computed using eligible host clubs and outcome-available rows. The exclusion uses the focal **actual venue ID**. Eligible games involving the focal club at other venues can enter the window. The adjustment therefore excludes Sutter games as past league inputs because Sutter is not a usual reference venue. The filter requires the observed outcome. Usual-game predictions use historical venue levels. Both sums use the same qualifying game set and the window never borrows across calendar seasons.

$$O_t=\sum_{g\in\mathcal W}Y_g,\quad
E_t=\sum_{g\in\mathcal W}(\widehat\lambda_{g,H}+\widehat\lambda_{g,A}),\quad
C=20\cdot 2\overline{Y^{(m)}_{\text{training side}}},\quad
c_t=\frac{O_t+C}{E_t+C}.$$

The denominator uses the earlier games’ **unadjusted** predictions. $C$ is 20 times the training average per two batting sides, so it differs by outcome and by training window. Where the window has no usable prior observations the multiplier is 1. The multiplier is evaluated at the series opener date, applied first to each game’s already combined forecast, and then the adjusted forecasts are summed over the series. At a fixed opener and venue it is algebraically equivalent to applying the same scalar after summation. I regenerated one full window for the July 28, 2025 Camden opener. With 219 qualifying games finalized by July 27, the runs calculation gave $(O_t,E_t,C)\approx(1981,1984.8971,178.4162)$ and $c_t=0.998199$. The home-run calculation gave $(531,537.4220,45.1296)$ and $c_t=0.988976$.

The earliest window date is inclusive and the opener date is excluded. In the saved audit every nonempty window ends before the opener date, and previous completed series in the same club stream end strictly before the next opener. The stored prediction’s covariates do not use subsequent game scores, but the game set and inclusion are reconstructed retrospectively. Opener-time availability of every eventual game, revision and Statcast verification flag remains uncertain. There is no evidence of same-day/future-score leakage into the league adjustment in the audited replay.

**Evidence.** [analysis_chronological_replay.py](analysis_chronological_replay.py#L62), `prior_league_adjustment`, `forecast_year`, `run_replay` (62–84, 87–116, 239–248). [analysis_monitor_calibration.py](analysis_monitor_calibration.py#L159), `historical_and_timing_checks` (159–186). [forecast_audit.csv](output_chronological_park_replay/forecast_audit.csv) and [chronology_check.csv](output_monitor_calibration/chronology_check.csv).

### 4.3 Dispersion

**VERIFIED.** The dispersion is a truncated method-of-moments estimate on error residuals from completed series at usual historical venues, pooled across clubs. For a chosen forecast version, with observed count $Y_i$ and corresponding combined series forecast $\mu_i$, it is

$$\widehat\phi=\max\left(0,\frac{\sum_i[(Y_i-\mu_i)^2-\mu_i]}{\sum_i\mu_i^2}\right).$$

For the 2025–2026 replay, the errors come from 573 series in 2023 (forecasts trained through 2022) and 576 in 2024 (trained through 2023), for each outcome. The separate 2024 historical check estimates dispersion from 2023 alone. The four replay estimates are fitted separately by outcome and forecast version, not by park or stream. They are kept fixed throughout 2025–2026 and evaluation scores do not enter the estimate. This is not a maximum-likelihood estimate. The rolling-forecast results in the report use the bold column.

| Outcome | 2024 check, unadjusted | 2024 check, rolling | 2025–26, unadjusted | 2025–26, rolling |
|---|---:|---:|---:|---:|
| Runs | 0.0693662190 | 0.0558424707 | 0.0578352560 | **0.0525644495** |
| Home runs | 0.1004231406 | 0.0486661679 | 0.0556065903 | **0.0373801852** |

**Evidence.** [analysis_chronological_replay.py](analysis_chronological_replay.py#L132), `estimate_dispersion` (132–134) and `run_replay` (239–253). The results above reproduce from `forecast_audit.csv` and match the recorded `dispersion` block in `settings.json`. [analysis_monitor_calibration.py](analysis_monitor_calibration.py#L25), `load_replay` (25–41), selects the rolling-forecast dispersion for the report simulations.

### 4.4 Series construction and prospective information

**PARTIALLY VERIFIED.** For each season `load_open_air_season` orders retained open-air games by venue, official original game date, doubleheader number and MLB ID. It starts a new series when venue, home team or away team changes, or the gap between adjacent original dates is greater than two calendar days. The grouping reconstructs series from the retained game records. `load_games` sets the opener to the minimum original date and the update to the maximum recorded completion date within each group. The aggregation allows shortened series and one-game remnants. The replay has 4 one-game, 25 two-game, 975 three-game, 138 four-game and 4 five-game series per outcome.

- Postponed and cancelled records do not themselves count. A makeup enters through its retained completed record and is grouped by the `officialDate` represented on that record. The code does not link postponed games back to an intended original series with a separate postponement map. Doubleheaders enter as separate IDs where present.
- Suspended games have one canonical final. The code uses the scheduled resumption or completion date for series release and the original official date for grouping. Four included 2025–2026 open-air games have a later recorded completion date than original date. The 2023 administrative final (MLB ID 716404) uses the decision date. This is date-level timing, and within-day ordering uses listed start or resumption time rather than exact end timestamps.
- The base dataset excludes neutral-site, disallowed relocated-makeup and multiple-venue games, and any venue whose documented field roof is not open. Genuine temporary or secondary official home parks can qualify in this dataset. The Section 7 replay subsequently keeps usual historical venues and Sutter only. Six Las Vegas games are outside the stream. Tampa Bay does not get a monitoring stream despite some open-air home games.
- Simulations and tests are retrospective and use game sets reconstructed from the completed schedule. `scheduled_games` in the audit counts rows in each retrospective eligible group. All 3,551 monitored games have data for both outcomes. A prospective guarantee needs a predictable forecast and a precommitted rule for how schedule changes, cancellations, unavailable outcomes and incomplete series enter updates. For the manuscript’s opener-time filtration, inputs used in the forecast must already be known then. No pre-series schedule snapshot or prospective change-handling protocol is in the repository.

I found a description of the series-level update in the README and the algorithm, but no explicit rationale for favoring series over game monitoring. Watching at series completion is the implemented choice. [adjusted_park_factors.py](adjusted_park_factors.py#L30), `load_open_air_season` (30–46). [collect_open_air_games.py](collect_open_air_games.py#L34), `schedule_records`, `build_dataset` (34–92, 145–175). [analysis_chronological_replay.py](analysis_chronological_replay.py#L34), `load_games`, `completed_series`, `run_replay` (34–53, 119–129, 244–253). [README.md](README.md#L144), lines 144–148 and 176.

**Suggested LaTeX for lines 267–274**

~~~latex
I fitted separate Poisson log-link regressions for runs and home runs,
with one response per batting side per game and indicators for batting
club, pitching club, venue, opener month, season, and home batting.
The 2025--2026 predictions use the 2024 season coefficient. I sum the
two side means within each game and multiply by $c_t=(O_t+C)/(E_t+C)$.
The sums use completed games at other usual venues in the calendar
interval from 28 days before the opener through the day before it.
Here $C$ is 20 times the historical mean combined game count for the
outcome. I then sum the adjusted game forecasts within each series.
For rolling forecasts the series-level moment estimates of $\phi$ from
out-of-time 2023--2024 errors were 0.05256 for runs and 0.03738 for home
runs, held fixed in the replay.

Series were reconstructed from the games ultimately played. The timing
audit confirms that all league adjustment inputs precede the opener.
A prospective implementation would also need a predetermined rule for
which games enter the forecast and when a postponed or suspended
series releases its observed count.
~~~

## 5. Detector error control and numerical results

### 5.1 Horizon and stream membership

**PARTIALLY VERIFIED.** `HORIZON = 64` is a literal in [analysis_stadium_changes.py](analysis_stadium_changes.py#L20), lines 20–26. Its comment describes a fixed two-season budget with room for makeups. The chronological replay imports it and rejects any group with more updates than the declared horizon. It does not compute 64 from the longest realized stream or from a separately saved pre-season schedule. The settings also declare a separate 32-update horizon for the 2024 check. The first tracked version found for the source is commit `b8eead6` dated 2026-11-28, after the games in the replay. The date of the decision to use 64 remains unverified. The archived data do not prove prospective prespecification.

The audit contains exactly 44 streams, 22 clubs times two outcomes, with the same club set in both replay seasons. The range is 50–53 updates per club per metric. ATH has 50, and the maximum is 53. There are 572 series in 2025 and 574 in 2026 per outcome, using 1,778 and 1,773 games, respectively. The replay rule includes ATH at Sutter with the Oakland baseline and excludes the six Las Vegas games. No club or metric stream is added or removed between replay years. The cohort’s inclusion rule is retrospective, and the unchanged identities do not prove prospective registration. Every exact-forecast every-series stream uses 56,320. The tolerance variant applies the same analytic cutoff, as confirmed in `forecast_tolerance_results.json`. The two procedures are compared separately. A joint decision that takes either detector’s result would need its own error accounting.

**Evidence.** [analysis_chronological_replay.py](analysis_chronological_replay.py#L137), `monitor_paths`, `summarize_replay`, `run_replay` (137–168, 222–253). [analysis_monitor_calibration.py](analysis_monitor_calibration.py#L25), `load_replay` (25–41). [forecast_audit.csv](output_chronological_park_replay/forecast_audit.csv), [alarms_2025_2026.csv](output_chronological_park_replay/alarms_2025_2026.csv), [forecast_tolerance_results.json](project_report/forecast_tolerance_results.json).

**Suggested LaTeX for line 316**

~~~latex
The code declares a cap of 64 updates per stream and checks it against
the replay. The 44 streams had 50--53 updates each. The repository does
not establish that the cap or the series construction was specified
before the games. The 5\% bound applies to a prospective deployment
under the conditional model with the family, horizon and update rule
fixed in advance.
~~~

### 5.2 Likelihood ratio, mixture and guarantee

**VERIFIED under the stated model.** [analysis_stadium_changes.py](analysis_stadium_changes.py#L76), `log_factors` (76–90), uses the six fixed ratios $1/1.50,1/1.25,1/1.10,1.10,1.25,1.50$. The component uses $b_r=1+\delta$ if $r>1$, $b_r=1-\delta$ otherwise. For $\phi>0$, the log likelihood ratio implemented is

$$Y_t\log(r/b_r)-(Y_t+1/\phi)
 \log\{(1+\phi r\mu_t)/(1+\phi b_r\mu_t)\}.$$

It is exactly the ratio in the report for a fixed-dispersion Gamma–Poisson count. The $\phi=0$ branch is its Poisson limit. The code rejects any $\delta$ that places an alternative on or inside the tolerance band. The declared $\delta=0.05$ is valid. `detector_paths` (93–103) starts at zero, updates $R_t(r)=[R_{t-1}(r)+1]L_t(r)$ on the log scale, and uses a weight of $1/6$ for each component. The same function returns the equally weighted fixed-start product, which always starts at the first series. `first_alarm` (106–109) uses a greater-than-or-equal crossing. These choices and the recorded cutoff match the report.

For predictable $\mu_t$, known/frozen $\phi$, and the assumed conditional negative-binomial law, the likelihood ratio is increasing in the count for upward alternatives and decreasing for downward alternatives. The count is stochastically increasing in its mean at fixed dispersion. The chosen edge maximizes the conditional expected increment and gives expectation one. Then $E[M_t^\delta\mid\mathcal G_{t-1}]\le M_{t-1}^\delta+1$ and bounded stopping gives $P(\tau\le J)\le J/B$. The union bound yields $B=44\cdot64/0.05=56{,}320$. For the exact-forecast comparison the common analytic cutoff uses the same derivation with $\delta=0$. Analytically the fixed-start product uses Ville’s inequality and cutoff $44/0.05=880$. The fixed endpoint checks the e-SR value at its last update and uses 56,320, a subset of the every-series crossing event. Neither valid union bound needs independent streams.

The proof in the report is consistent with the computation as a **conditional model result**. It does not establish that the fitted negative-binomial distribution holds, that the true mean stays within the forecast band, or that the input set can be determined prospectively from the information described in §4.4. If a horizon were selected after observing the evaluation outcomes, the fixed-$J$ argument would not justify a nominal error assertion conditional on that selection. Use a fixed schedule rule and cap for a live test. Exceeding the cap without a new error allocation is outside this proof. The real score processes also share league and venue information, and the marginal negative-binomial specification does not establish their sequential conditional laws.

### 5.3 Simulations and replay

**VERIFIED numerically.** There are three separate saved experiments. Mixing their cutoffs or seeds would produce different values.

1. **Choice of start and look schedule.** [analysis_monitor_calibration.py](analysis_monitor_calibration.py#L108), `compare_power` (108–141) and `run_analysis` (189–217), uses seed `20261128` and 5,000 trials each for fitting the working-null cutoffs, validating them on independent families, and comparing power for each shift. The three report comparators are the fixed-first-series likelihood ratio checked after each series, an e-SR statistic allowing starts at every series and checked each series, and that same e-SR statistic checked once at the end. A season-reset and a rule that checks at both season ends are also in the outputs. Cutoffs are calibrated separately on each method’s maximum over all 44 streams and permitted looks. The simulator holds rolling forecasts and dispersion fixed and draws independent series Gamma–Poisson counts under the specified means. The within-scenario simulated outcomes are shared by all methods. Independence across streams in the working simulator includes runs and home runs, even though they are dependent in real games.
2. **Detection deadline.** [simulate_statistical_checks.py](project_report/simulate_statistical_checks.py#L112), `power_experiment` (112–138) and `main` (191–205), independently simulates 5,000 paired runs per scenario using power child 1 of seed `20261202` and the **existing** fitted cutoffs. The Kauffman change starts with the 13th home series in 2025, against Tampa Bay on June 24–26, and multiplies its run mean by 1.20 through the last update. This leaves 40 affected updates. The 20th includes the onset series as #1, so the deadline in the replay schedule is May 7, 2026, at the end of the Cleveland series. The numerator counts a first alarm at or after onset and by the deadline in the changed Kauffman run stream. The denominator includes all trials, including pre-change alarms and non-detections. Saved rates at that deadline are 8.12% for fixed start, 17.14% for every-series e-SR, and 0% for the final-only scan.
3. **Forecast tolerance.** [simulate_forecast_tolerance.py](project_report/simulate_forecast_tolerance.py#L18), `mean_multiplier`, `family_maxima`, `evaluate_null`, `evaluate_power`, `main` (18–59, 74–114, 135–161), uses seed `2026120207` with separate calibration, validation and power children. For each profile it simulates 5,000 independent working families to calibrate and 5,000 fresh families to validate. For each power scenario it simulates 5,000 series paths with both detectors evaluated on the same counts. The Kauffman onset is the same as in item 2. Empirical calibration takes each profile’s 4,751st ascending family maximum ($\lceil5001(0.95)\rceil$), moves strictly above ties on the log scale, then chooses **the maximum of the four calibrated cutoffs for each detector**. This targets the most demanding of the four simulated profiles. It does not optimize or guarantee a bound over all processes within the band.

| Exact-forecast start/look comparison | Analytic cutoff | Simulation-matched cutoff | Held-out family alarm at matched cutoff | Detection by last update at matched cutoff |
|---|---:|---:|---:|---:|
| Start only at first series, check each series | 880 | 267.7970 | 5.50% | 39.84% |
| Start and check at every series | 56,320 | 8,510.0791 | 5.00% | 60.76% |
| All candidate starts, check only at the end | 56,320 | 1,630.9298 | 4.76% | 68.42% |

The rounded 39.8%, 60.8%, and 68.4% are from [matched_power.csv](output_monitor_calibration/matched_power.csv), with cutoffs and null rates in [cutoffs.csv](output_monitor_calibration/cutoffs.csv) and [family_false_alarms.csv](output_monitor_calibration/family_false_alarms.csv). The early 17.1% instead comes from [review_simulation_results.json](project_report/review_simulation_results.json), `detection_by_deadline.persistent_runs.series_restart[20]`.

| Forecast-error calibration profile | Mean multiplier pattern | Exact-forecast profile cutoff | Band profile cutoff |
|---|---|---:|---:|
| Center | 1 at every update | 9,704.4984 | 1,115.6079 |
| Lower edge | 0.95 at every update | 74,015.0989 | **3,981.2660** |
| Upper edge | 1.05 at every update | **80,138.9358** | 3,971.1714 |
| Gradual drift | Linear from 0.95 to 1.05 over each stream | 14,835.2271 | 1,558.5734 |

| Held-out profile | Alarm %, exact at 56,320 | Alarm %, band at 56,320 | Alarm %, exact tuned | Alarm %, band tuned |
|---|---:|---:|---:|---:|
| Center | 0.88 | 0.02 | 0.60 | 1.10 |
| Lower edge | 5.90 | 0.24 | 4.48 | 4.94 |
| Upper edge | 7.56 | 0.28 | 5.60 | 5.74 |
| Gradual drift | 1.10 | 0.04 | 0.80 | 1.14 |

For the Kauffman increase, end detection is 42.50% exact and 9.92% band at 56,320, and 39.58% and 29.74% at the separately tuned cutoffs. Early detection by 20 affected series is 8.14% and 1.38% at 56,320, and 6.82% and 6.46% at the tuned cutoffs in this **different** experiment. The tuned upper-edge alarm estimates of 5.60% and 5.74% are Monte Carlo results, with Wilson intervals of 5.00%–6.27% and 5.13%–6.42%, respectively, to two decimals. The archive reports two other shifted scenarios, a Kauffman run decrease and a Camden home-run increase, that the manuscript does not use. [forecast_tolerance_results.json](project_report/forecast_tolerance_results.json), `calibration_cutoffs_by_profile`, `null`, `power`.

**CORRECTION REQUIRED.** Lines 322–341 and Table 6 call the rates at a 1.05 generating mean “false alarms” for both detectors. That is a false-alarm comparison under the tolerance objective. It is a deliberate alternative to the exact-forecast null, so the exact detector’s 7.56% at the common cutoff is not a violation of its Type I guarantee. Likewise 5.60% is a tuned signal rate in that shifted scenario. The band’s tuned 5.74% is an estimated false-alarm rate within its null, with no formal guarantee at that tuned cutoff. Neither 5.60% nor 5.74% is a Kauffman-only alarm rate.

**Suggested LaTeX for Table 6 and the accompanying paragraph**

~~~latex
The false-alarm comparison uses expected counts 5\% above forecast
at all 44 streams. The table reports the probability of at least one
alarm in that family. Such an alarm is false under the tolerance null.
The same scenario departs from the exact-forecast null. Power is the
probability of a post-change alarm in the shifted Kauffman runs stream.
The tuned cutoffs target the largest simulated alarm rate among four
forecast-error profiles. The model-based guarantee uses 56,320 and
the corresponding null.
~~~

**Replay results verified.** I independently reconstructed the detector paths from the archived series using negative-binomial log PMFs. Table 7’s 2025/2026 home-run excesses are 29.79% and 7.83% for Camden, and 43.72% and 66.77% for Sutter. At 56,320, Camden’s exact detector crosses July 30, 2025 (stream update 18) and the band never crosses. Sutter crosses September 14, 2025 (update 24) and May 17, 2026 (update 33), nine updates later with the band. Raising all Camden forecast means by 1% with the scores and dispersion fixed removes its only crossing. Its peak moves from 1.372 to 0.908 times the cutoff. [case_season_forecasts.csv](output_chronological_park_replay/case_season_forecasts.csv), [forecast_tolerance_results.json](project_report/forecast_tolerance_results.json), `case_replays`, and [simulate_statistical_checks.py](project_report/simulate_statistical_checks.py#L141), `camden_forecast_sensitivity` (141–154).

The saved auxiliary rolling-forecast experiment also found that regenerating the league adjustment from simulated scores changed the original detector’s family alarm rate from 5.08% with fixed forecasts to 6.56% with regenerated forecasts at its simulation-tuned cutoff, under its unchanged generator. This provides a separate sensitivity check. It does not calibrate the tolerance detector under feedback. [simulate_statistical_checks.py](project_report/simulate_statistical_checks.py#L32), `replay_windows`, `rolling_experiment` (32–109), and `rolling.all_unchanged` in the saved review results.

## 6. Optional figures

### 6.1 2025 Coors threshold comparison

**OPTIONAL COMPLETED.** [Figure PDF](project_report/top_five_sprt_paths_verified.pdf). It retains all five stopped 2025 paths and labels the three boundaries. The Coors April zoom marks April 10 (formal rejection at 100) and April 19 (a counterfactual crossing at 440). The dashed Coors segment uses the seventh archived pair even though the primary test stopped at the sixth. The input is the full season log likelihood ratio in the recorded `pair_paths.csv`. The original [figure](project_report/top_five_sprt_paths.pdf) is preserved. [analyze_top_five_sprt.py](project_report/analyze_top_five_sprt.py#L212), `draw_paths` (212–234), and [plot_verification_paths.py](project_report/plot_verification_paths.py#L53), `plot_short`.

**Suggested LaTeX for lines 112–114**

~~~latex
\includegraphics[width=\linewidth]{top_five_sprt_paths_verified.pdf}
\caption{The five stopped 2025 likelihood ratio paths and a Coors
Field detail. Coors's formal test rejected on April 10 at the
five-park threshold of 100. The dashed Coors segment is retrospective
and shows the first crossing of 440 on April 19.}
~~~

### 6.2 Ten-season opponent-runs analysis

**OPTIONAL COMPLETED.** [Figure PDF](project_report/opponent_runs_ten_season_paths.pdf). It uses all matches from [the archived opponent-runs paths](output_historical_park_targets_2017_2026_top_5_opponent_runs/pair_paths.csv) and the cumulative `holdout_log_e_value`, which carries evidence forward after season boundaries. I regenerated the 2012–2016 shortlist by absolute departure from 100 and matched it to the stored references. The CLI variant `highest` selects a different shortlist. The evaluation period is 2017–2026 through September 27, 2026. A dashed park segment after its first crossing is diagnostic. Downward triangles mark where adding the separate 0.20 boundary would have terminated an otherwise still-active path.

| Park | Reference PF | First rejection | Pair | LR at first rejection | Final LR |
|---|---:|---|---:|---:|---:|
| Coors Field | 129.0431 | Apr 13, 2018 | 68 | 112.0264 | $4.7455\times10^9$ |
| Oracle Park | 82.0020 | May 28, 2017 | 24 | 110.2614 | 0.42274 |
| Dodger Stadium | 84.9208 | Apr 11, 2021 | 206 | 119.6999 | 0.00257215 |
| Petco Park | 85.6550 | Apr 9, 2018 | 66 | 123.8478 | 22,863.33 |
| Angel Stadium | 87.0102 | No crossing | — | — | 0.00042121 |

Petco hit 0.19734 at pair 18 on May 16, 2017, and then rejected as above. Angel first hit 0.19745 at pair 60 on April 19, 2018, and its maximum over the full path was 1.79747. Coors, Oracle and Dodger Stadium rejected before any futility crossing. Oracle and Dodger’s lower final values do not undo the first crossing. They show weak support at the end of the replay for a persistent effect at the historical target. [analysis_historical_park_targets.py](analysis_historical_park_targets.py#L48), `replay_holdout`, `result_tables` (48–128). [holdout_park_results.csv](output_historical_park_targets_2017_2026_top_5_opponent_runs/holdout_park_results.csv). [plot_verification_paths.py](project_report/plot_verification_paths.py#L109), `plot_long`.

**Suggested LaTeX for line 252**

~~~latex
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{opponent_runs_ten_season_paths.pdf}
\caption{Cumulative opponent-runs likelihood ratios in 2017--2026.
Solid paths run to formal rejection at 100 or the end of the replay.
Dashed park paths show evidence after rejection for diagnosis only.
The 0.20 boundary is used only in the two-boundary comparison. The
Petco detail shows how that rule would stop before the 2018 crossing.}
\label{fig:opponent-run-paths}
\end{figure}
~~~

Both figures can be generated from the archived tables without rerunning any statistical analysis.

~~~powershell
.\.venv\Scripts\python.exe -m project_report.plot_verification_paths --output-dir project_report
~~~

## 7. Data sources, citations and reproduction

**CORRECTION REQUIRED for lines 35 and 385–392.** A citation covering just the 2025 regular-season feed and a generic Fall 2025 release does not describe the entire analyzed data chain. The raw archives are present under `.venv/park_factor_sources` and the cleaned game keys and QA outputs are in the repository. Retrosheet checks apply through 2025. The 2026 scores and innings totals use MLB records, with agreement between the MLB schedule and linescore endpoints checked. The README links to the Fall 2025 release for an earlier exploratory replay, but this link does not establish the version of the annual archives used throughout the final data set. For example, members of the cached 2012 and 2025 archives carry August 8, 2026 ZIP timestamps. Such metadata do not establish publication or retrieval dates.

| Analysis or data | Actual periods and data | Cached or derived evidence |
|---|---|---|
| Primary selection and 2025 test | MLB Stats API regular-season schedule with venue hydration, 2021–2026. Retrosheet match checks through 2025, MLB linescores for 2026. Table 1 uses 2021–2023 for selection and 2025 for evaluation. | `.venv/park_factor_sources/mlb_schedule_<year>.json`, `2021box.zip` through `2025box.zip`, `mlb_linescores_2026.json`. [2021–2026 data QA](data_2021_present/data_qa.json) and `open_air_team_games.csv`. |
| Auxiliary pooled and annual-reset evaluation | Same base records for 2024–2026, through September 27, 2026. | [Top-five settings](output_historical_park_targets_2024_2026_top_5/test_settings.json) and archived paths. |
| Opponent-runs selection and replay | Same MLB/Retrosheet pipeline extended to 2012. Historical 2012–2016 and holdout 2017–2026. Through 2025, match MLB date, teams and scores to Retrosheet seasonal box files. | `.venv/park_factor_sources/mlb_schedule_2012.json` through `mlb_schedule_2026.json`, `2012box.zip` through `2025box.zip`, and `mlb_venue_fields_2012_2026.json`. [2012–2026 data QA](data_2012_2026/data_qa.json) and `open_air_team_games.csv`. |
| Statcast player data for Table 2 | Baseball Savant Statcast Search CSV, 2021–2023 player model and 2025 opponent-turn predictions. The game outcomes use the reconciled schedule. | `.venv/statcast_cache/pa_*.parquet` and `.venv/statcast_cache/prepared/turns_<year>.parquet` and `game_audit_<year>.csv`. [collect_statcast_turns.py](collect_statcast_turns.py#L17). |
| Official Coors benchmark of 132 | One-year 2025 Statcast runs index, joined by venue as a separate descriptive comparator. | [statcast_runs_comparison.csv](output_2025_exploratory/statcast_runs_comparison.csv) and [Baseball Savant 2025 runs leaderboard](https://baseballsavant.mlb.com/leaderboard/statcast-park-factors?type=year&year=2025&rolling=1&condition=All&parks=all&stat=index_runs). |
| Section 7 forecasts, adjustments and counts | Schedule runs and verified Statcast home runs, 2022–2026. Forecast fits through 2024 and out-of-time errors from 2023–2024. Evaluation from the first 2025 opener (March 27) to the last 2026 included update (September 27). | `data_2021_present/open_air_games.csv`; `.venv/statcast_cache/prepared/`. [forecast_audit.csv](output_chronological_park_replay/forecast_audit.csv) and [settings.json](output_chronological_park_replay/settings.json). |
| Open-air classification | MLB venue API hydration `fieldInfo,location` requires field roof `Open`. Hard-coded neutral venue IDs, administrative-final exception, and venue-move screening. The five-park analyses also exclude eight clubs with regularly roofed home venues. | `.venv/park_factor_sources/mlb_venue_fields.json` and `mlb_venue_fields_2012_2026.json`; both `venue_audit.csv` files. [collect_open_air_games.py](collect_open_air_games.py#L14), lines 14–23, 133–175, 181–208. [analysis_open_air.py](analysis_open_air.py#L15), line 15. |
| 2026 schedule and scoring | MLB regular-season schedule and completed-game linescores, including score-by-inning consistency checks. There are 2,429 completed regular-season games and 1,779 open-air included games before monitoring filters. | [2026 schedule API endpoint](https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R&hydrate=venue), [2026 linescores endpoint](https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R&hydrate=linescore), [collect_open_air_games.py](collect_open_air_games.py#L122), `attach_mlb_linescores` and `build_dataset` (122–130, 145–154), [data_qa.json](data_2021_present/data_qa.json). |

**Retrieval dates: UNRESOLVED.** The QA JSON files enumerate endpoint URLs and the last included game dates. The cached Statcast span names give date ranges requested, not download dates. No retrieval manifest, verifiable HTTP retrieval timestamp or raw-file hash manifest was found. File modification times, ZIP member dates, Git commit dates and game dates cannot establish retrieval dates. Cite the archived inputs and seasons. A future refreshed download would need a separate record with its timestamp and hashes.

**Suggested LaTeX for the data paragraph and bibliography**

~~~latex
I used MLB Stats API regular-season schedules, final scores and venue
metadata for 2012--2026. I checked dates, matchups and scores against
Retrosheet regular-season box-score files through 2025. For 2026 I
checked the schedules against MLB linescores. Runs for the matchup
benchmark and home runs for the series forecasts were verified using
cached Baseball Savant Statcast Search exports \cite{statcastcsv}.

\bibitem{schedule}
Major League Baseball. MLB Stats API regular-season schedules,
2012--2026, venue field metadata, and 2026 linescores.
Cached inputs and endpoint URLs are listed in the project data audit.

\bibitem{retrosheet}
Retrosheet. Regular-season box-score event files, 2012--2025.
\href{https://www.retrosheet.org/game.htm}{Seasonal box-score files}.

\bibitem{statcastcsv}
Major League Baseball. Baseball Savant Statcast Search CSV, 2021--2026.
\href{https://baseballsavant.mlb.com/csv-docs}{CSV documentation}.
~~~

Keep the official Statcast park-factor leaderboard as its own citation for the number 132. Retrosheet provides attribution instructions on its box-score catalog. [Retrosheet box-score event files](https://www.retrosheet.org/game.htm).

### Reproduction commands

Run from the repository root with the project virtual environment activated, or substitute `.\.venv\Scripts\python.exe` for `python`. Use the existing cached files to reproduce the raw-data snapshots. The commands with a `tmp/repro` destination preserve archived outputs. Later commands with fixed input paths use the existing repository snapshots. The saved JSON and CSV outputs are sufficient to recover the numbers above without rerunning any large simulation.

~~~powershell
# Rebuild the verified open-air datasets from the cached MLB and Retrosheet files.
python collect_open_air_games.py --source-dir .venv/park_factor_sources --first-season 2021 --output-dir tmp/repro/data_2021_present
python collect_open_air_games.py --source-dir .venv/park_factor_sources --first-season 2012 --output-dir tmp/repro/data_2012_2026

# Reproduce the full 22-venue reference and the five-park primary shortlist.
python analysis_historical_park_targets.py --source data_2021_present/open_air_team_games.csv --reference-years 3 --output-dir tmp/repro/combined_all
python analysis_historical_park_targets.py --source data_2021_present/open_air_team_games.csv --reference-years 3 --rank-by extreme --top-parks 5 --output-dir tmp/repro/combined_top_five

# Ten-season opponent-runs paths and archive summary.
python analysis_historical_park_targets.py --source data_2012_2026/open_air_team_games.csv --reference-years 5 --rank-by extreme --top-parks 5 --opponent-runs-only --output-dir tmp/repro/opponent_top_five

# Regenerate the optional figures from the saved outputs.
python -m project_report.plot_verification_paths --output-dir project_report
~~~

To repeat computational analyses, the following commands are the drivers. The report-specific modules write to fixed filenames in `project_report` and may overwrite their archived outputs. Run them in a disposable workspace copy if preserving exact archive bytes matters. For the main Table 1–4 driver the existing caches, `sprt_extension_results.json` and `statcast_runs_comparison.csv` are inputs. The earlier `analyze_park_factor_sprt` module produces `sprt_extension_results.json`. The monitored forecasts use the existing prepared Statcast cache. Reconstructing absent raw spans may fetch current data from Baseball Savant, which would be a different snapshot.

~~~powershell
# Tables 1–4, model diagnostics, and the original Figure 1.
python -m project_report.analyze_top_five_sprt

# Chronological forecasts, archived series totals and alarm cases.
python analysis_chronological_replay.py --source data_2021_present/open_air_games.csv --cache .venv/statcast_cache --output-dir tmp/repro/chronological --replicates 2000
python analysis_monitor_calibration.py --source-dir tmp/repro/chronological --output-dir tmp/repro/calibration --replicates 5000

# Report follow-ups consuming output_chronological_park_replay
# and output_monitor_calibration at their standard archive paths.
python -m project_report.simulate_statistical_checks
python -m project_report.simulate_forecast_tolerance
~~~

The alternate snapshots can be put at the standard paths in a disposable copy before running the fixed-path modules. Relevant CLIs are [collect_open_air_games.py](collect_open_air_games.py#L218), [analysis_historical_park_targets.py](analysis_historical_park_targets.py#L200), [analysis_chronological_replay.py](analysis_chronological_replay.py#L279), [analysis_monitor_calibration.py](analysis_monitor_calibration.py#L219), and [collect_statcast_turns.py](collect_statcast_turns.py#L142). For a fresh Statcast capture the collector defaults to the PA export and offers `--repair` for unreconciled games. Use the prepared cache for verifying this report.

## 8. Interpretation, discrepancies and remaining uncertainties

| Issue | Classification | Finding |
|---|---|---|
| Data leakage in primary shortlists | VERIFIED | The reference calculations precede and do not use holdout scores. The code does not establish prospective registration of which retrospective designs to present. |
| SPRT Type I and Type II | VERIFIED under the model | Upper bounds follow from the directional supermartingale and Bonferroni across the five chosen directions. The 20% bound uses the reciprocal ratio at the specified design alternative and concerns hitting futility. It is neither uniform over all departures nor a minimum finite-season power. |
| Futility and neutrality | VERIFIED | The lower stop ends testing against the design target. It does not establish equivalence to 100 or a change in the opposite direction. Petco’s two decisions use the same scores. |
| Pairing, fixed-sample conditioning and overdispersion | VERIFIED as model statements | The observations are chronological complete pairs, without matchup or weather balance. The pooled endpoint requires the joint constant-share binomial reference law. The 2025 model check fixes pair totals and aggregate home runs, allocates by a multivariate hypergeometric draw, and Bonferroni-adjusts five diagnostic p-values. The observed median Pearson dispersion is 2.02 and all five flags fire. The opponent-runs diagnostic ranges 1.82–1.96. Dependence, nonconstant share and extra-binomial variation are possible explanations. Neither the diagnostic nor the 19.66% simulated false-alarm rate estimates the MLB familywise rate. [analyze_sprt_model_checks.py](project_report/analyze_sprt_model_checks.py#L29), `check_observed_splits` (29–54). |
| Information available before an update | PARTIALLY VERIFIED | The pair analysis models a filtration based on completed pairs. The first score in an incomplete pair can already be public. The series audit checks previous final dates and uses retrospective game inclusion. Neither establishes validity under arbitrary scoreboard monitoring or retrospective choices of update times. |
| Error budgets across designs | VERIFIED | The primary five parks, the 15 annual-reset hypotheses, the other five-park replays and the Section 7 family of 44 have separate scopes. Taking a union of results across designs requires additional accounting. Adjusted intervals have a separate conditional estimation target. |
| Table 6 alarm terminology | CORRECTION REQUIRED | Relabel the exact-null detector’s +5% scenario as a family alarm comparison. The 5% bound applies under the corresponding null. See §5.3 for replacement copy. |
| Causal wording | VERIFIED where qualified | A home/road contrast includes pitching, defense, opponent and schedule composition. The forecast comparisons describe departures from expectations based on past scoring. The design does not identify how much of those departures the wall change or relocation caused. |

The checked numerical results are consistent with the statistical analysis code. The corrections concern reporting, provenance and the scope of the error claims. An estimate of the actual MLB false-alarm rate would require a different validation design. Demonstrating prospective control would require precommitted cohorts and update rules, opener-time schedule/forecast records, and a defensible sequential conditional model. Running the tolerance simulations with rolling forecasts recomputed from the simulated scores would be a new experiment. The archived forecast-feedback analysis only tests the original exact-forecast detector.

**Remaining uncertainties**

- Exact retrieval dates or release versions of the cached MLB, Retrosheet and Statcast inputs, and download time of the 2025 leaderboard snapshot.
- Whether the 64-update cap, 22-club cohort, game classification and schedule-change rules were fixed before the games or before any inspection of evaluation results.
- Whether every makeup, verified game count and included input would have been available under a live policy. The audit establishes dates but does not retain historical opener-time schedules or exact final timestamps.
- A documented rationale for the opponent-only outcome beyond the comparison described in the repository, or for the choice of monitoring series instead of games.
- Empirical validity of the conditional binomial and negative-binomial models in real time. The analytic cutoff and the four simulated forecast-error profiles address defined models and scenarios.
