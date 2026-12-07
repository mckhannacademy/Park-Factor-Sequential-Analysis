# Opponent-matched sequential park factors

This analysis supplements [park_factor_final.tex](../../park_factor_final.tex). The question is whether using the same opponent in both games improves the fit of the conditional binomial model while preserving timely decisions. The conclusions below use the original five-park 2025 design, a separate historically reselected design, and paired simulation comparisons.

## Executive summary

- **Matching worsened conditional split variation in the 2025 evaluation.** Median fitted Pearson dispersion rose from **2.019 to 2.377**. Holding the exact matched games fixed gave a median of **2.294** under chronological re-pairing. Same-opponent pairing raised dispersion at all five parks relative to that common sample. All five matched tests for excess variation still rejected after Bonferroni correction. The historical comparison was mixed: matching reduced dispersion relative to common-sample chronology in 11 of 15 park-seasons in 2021–2023.
- **Coors still rejected, a month later.** The original rule crossed on April 10 after six pairs. Matching crossed on May 10 after two pairs, when 39 eligible games had already finished. It retained 42 pairs instead of 60. At the historical design effect, ideal-model detection by June 1 was **79.48% with chronology and 9.06% with matching**, even though final detection was 87.88% and 87.12%.
- **Matching removes the variation it was designed to remove in the simulator.** With shared opponent variation only (gamma variance 0.125), mean fitted split dispersion fell from **1.961 to 1.002**, and family rejection from **37.445% to 1.125%** under equal mean rates. With game-specific variation only, both dispersion estimates were about 2.00 and matched family rejection was still **15.22%**. This establishes a mechanism under the chosen generators. The observed data lack the 2025 improvement predicted under opponent effects alone.
- **Historical reselection mainly changed the last slot.** Busch Stadium replaced Kauffman Stadium. The four parks retained their directions, and Coors was still the sole rejection, now on May 11 using the fitted matched alternative. Keep the original analysis as the primary design and present matching as an unsuccessful 2025 robustness check.

## 1. Methods and the information available to the test

The game universe is the archived open-air regular-season data. It excludes neutral sites, non-open roofs, and the repository's designated venue-move exclusions. For a given club and historical park, the home games must be at that park and the road games can be at any eligible opponent venue. Games played in different seasons cannot be paired. The per-game response is **runs scored by both clubs**. The optional long replay instead uses the focal club's runs allowed in both games.

The original chronological rule pairs the \(k\)th eligible home game with the \(k\)th eligible road game within the club-season. The new rule does the same separately within every opposing club. It then orders pairs by the date of the later completion, the archive's within-club source order and finally MLB game ID. Each eligible game ID is used at most once per focal club. Original game dates are kept for provenance. The sorter uses recorded completion dates for suspended and administratively completed games, as does the original archive. A postponed game contributes when its retained completed record becomes eligible. The archive uses scheduled start or resumption information to order some same-day records. The replay resolves dates and source order. Exact final timestamps were unavailable. Matching uses game metadata, with no scores as inputs.

The implementation uses first-in-first-out queues keyed by season and, for matching, opponent. When a game completes, it pairs with the oldest waiting game from the opposite side for that key, or waits if there is none. Unmatched games are dropped when the season ends. This uses no future scores or future schedule changes. For the archived arrival order, I verified that batch rank-pairing gives the same game IDs and release ordering and that each selected deadline's results can be reproduced by passing only the prefix available on that date. Scheduled-slot pairing before the season is a different design: it can preserve preassigned opponents and dates but needs a protocol for cancellations and makeups. The queue can be run prospectively on actual eligible finals if venues, eligibility and tie rules are fixed or determinable at arrival. This study replays the realized archive; it did not audit a live feed. In particular, the **chronological common-sample** diagnostic uses an end-of-season retained set and is retrospective.

### Conditional model and estimand

At update \(k\) for focal park \(i\), let \(H_{ik},A_{ik}\) be the combined runs in the paired home and road games and \(N_{ik}=H_{ik}+A_{ik}\). For inference, take the past information to be the historical selection and design targets, the earlier released pairs and the score-blind schedule/eligibility information used to release the current pair. This describes what the statistic is allowed to use before it receives the new pair scores. It conditions on the release information and excludes scores of games still waiting in the queue. The condition may fail under full public scoreboard information. Completion can also depend on gameplay, and pairing without looking at scores does not by itself make the law correct given the information used.

The sufficient model specifies, conditional on that information and a common baseline \(\lambda_{ik}\), independent Poisson counts with means \(\rho_i\lambda_{ik}\) and \(\lambda_{ik}\). The baseline can vary by pair and opponent. Then

$$H_{ik}\mid N_{ik},\mathcal F_{\mathrm{past}}\sim\operatorname{Binomial}(N_{ik},q_i),
\qquad q_i=\frac{\rho_i}{1+\rho_i},\qquad F_i=100\rho_i.$$

The likelihood ratio increment \((2q_*)^{H_{ik}}[2(1-q_*)]^{A_{ik}}\) still applies. Use the one-sided null and the original bounds of 100 (rejection) and 0.20 (futility) with one direction per park. Under the stated conditional null, the 100 boundary comes from \(0.05/5\) and the union bound. The fixed-sample test uses the exact one-sided binomial tail at 1/2 for the pooled scores, which additionally assumes the joint conditional split law that makes pooling valid. Raw \(p\le .01\) is equivalent to five-way Bonferroni \(p\le .05\). Futility concerns the specified target and does not demonstrate neutrality.

The paired estimate \(100\sum H_{ik}/\sum A_{ik}\) describes the retained matchups, with higher-scoring matchups contributing more runs to the pooled ratio. The original historical design factor uses all eligible home and road games with separate denominators. Even the final original paired ratio can change when games are discarded. If the rate ratio varies by opponent, the matched and original pooled summaries can target different mixtures. Same-opponent matching leaves the venue contrast, pitchers, lineups, weather, injuries and within-series dependence. It does not estimate the causal effect of moving the same game between venues.

## 2. Historical selection and 2025 schedules

Design A fixes the original five clubs, the 2021–2023 all-game design factors and directions. Design B recomputes pooled matched factors from pairs made **within** each of 2021, 2022 and 2023. It requires at least one match in each year and positive pooled home and road totals. All 22 archived historical candidates passed. Ranking is by absolute departure from 100, using club code and then venue ID for ties. The selection code sees historical rows only. Both final designs test five parks. The intermediate design substitutes matched historical factors for the original five targets.

| Park | Original all-game factor | Chronological paired factor | Matched factor | Historical matches | Original → matched direction | Shortlist membership |
|---|---:|---:|---:|---:|---|---|
| Coors | 141.165 | 137.438 | 134.779 | 145 | Higher → higher | Both |
| Petco | 83.607 | 82.795 | 84.504 | 147 | Lower → lower | Both |
| Citi | 85.795 | 83.741 | 87.129 | 155 | Lower → lower | Both |
| Fenway | 114.736 | 112.360 | 112.814 | 128 | Higher → higher | Both |
| Busch | 91.225 | 91.229 | 87.903 | 153 | Lower → lower | Matched only |
| Kauffman | 112.573 | 108.220 | 112.069 | 150 | Higher → higher | Original only |

The nearest park left out was Great American Ball Park (112.0894). Busch's absolute deviation of 12.0968 beat Cincinnati's 12.0894 by 0.0073 factor points before rounding. The fifth slot is sensitive to the historical weighting. The directions at the four overlapping parks, and at all five in the intermediate design, agree with their original directions. All 22 factors and candidate flags are in [historical_matched_park_factors.csv](historical_matched_park_factors.csv).

### How many games and when?

The two rules see the same eligible games. Unmatched counts below are home/road. Opponents are the union of the club codes present among games used. Gaps are between the two completion dates. C denotes the original chronological rule and M denotes opponent matching.

| Park | Eligible H/R | C → M pairs | C → M unmatched H/R | C → M games used | C → M distinct opponents | C gap median / mean / max (days) | M gap median / mean / max |
|---|---|---|---|---|---|---|---|
| Coors | 81/60 | 60 → 42 | 21/0 → 39/18 | 85.1% → 59.6% | 25 → 11 | 19 / 20.70 / 51 | 40 / 42.55 / 120 |
| Petco | 81/60 | 60 → 42 | 21/0 → 39/18 | 85.1% → 59.6% | 25 → 11 | 19 / 22.23 / 47 | 25 / 29.14 / 75 |
| Fenway | 81/59 | 59 → 42 | 22/0 → 39/17 | 84.3% → 60.0% | 25 → 11 | 31 / 26.76 / 48 | 51.5 / 52.40 / 137 |
| Citi | 80/66 | 66 → 45 | 14/0 → 35/21 | 90.4% → 61.6% | 27 → 12 | 20 / 19.89 / 38 | 46 / 39.47 / 144 |
| Kauffman | 81/59 | 59 → 45 | 22/0 → 36/14 | 84.3% → 64.3% | 23 → 11 | 23 / 31.80 / 61 | 43 / 46.87 / 131 |

Only 0, 2, 1, 1 and 5 chronological pairs involved the same opponent at Coors, Petco, Fenway, Citi and Kauffman respectively. Matching fixes this by construction but typically increases the lag between the two games.

| Park and rule | First pair | Pair 5 | Pair 10 | Pair 20 | Pair 30 | Final availability |
|---|---|---|---|---|---|---|
| Coors C | Apr 4 | Apr 9 | Apr 25 | May 26 | Jun 17 | Sep 28 |
| Coors M | May 9 | May 20 | Jun 10 | Jun 25 | Aug 24 | Sep 27 |
| Petco C | Apr 4 | Apr 8 | May 2 | May 24 | Jun 27 | Sep 21 |
| Petco M | Apr 14 | May 10 | May 30 | Jul 13 | Aug 21 | Sep 18 |
| Fenway C | Apr 4 | Apr 12 | Apr 26 | May 31 | Jun 25 | Sep 21 |
| Fenway M | Apr 18 | May 24 | Jun 9 | Jul 29 | Sep 3 | Sep 28 |
| Citi C | Apr 11 | Apr 15 | Apr 28 | Jun 2 | Jun 20 | Sep 25 |
| Citi M | May 2 | Jun 3 | Jun 10 | Jun 28 | Aug 24 | Sep 25 |
| Kauffman C | Apr 11 | Apr 15 | Apr 20 | May 23 | Jun 21 | Sep 28 |
| Kauffman M | Apr 11 | May 3 | May 30 | Jun 11 | Aug 26 | Sep 28 |

| Park (C/M) | Apr 15 | May 1 | Jun 1 | Jul 1 | Aug 1 | Sep 1 |
|---|---:|---:|---:|---:|---:|---:|
| Coors | 6/0 | 15/0 | 25/6 | 32/21 | 44/24 | 50/34 |
| Petco | 6/2 | 9/3 | 21/12 | 33/17 | 42/24 | 51/33 |
| Fenway | 7/0 | 12/3 | 21/9 | 30/18 | 42/21 | 53/28 |
| Citi | 5/0 | 10/0 | 19/3 | 35/21 | 47/25 | 54/30 |
| Kauffman | 5/3 | 13/3 | 22/12 | 31/24 | 34/24 | 46/34 |

## 3. Conditional split diagnostics

For each club and design, fit \(\widehat q=\sum H/\sum N\) and compute

$$\widehat D=\frac{1}{K-1}\sum_{k=1}^K
 \frac{(H_k-N_k\widehat q)^2}{N_k\widehat q(1-\widehat q)}.$$

Here \(K\) excludes zero-total pairs. In 2025 all pairs in the comparison were nonempty. Under independent binomial splits with a common share, condition on the pair totals and the pooled home total and draw the allocation from the multivariate hypergeometric law. The one-sided Monte Carlo p-value is \((1+\#\{\widehat D^*\ge\widehat D\})/20{,}001\), with Bonferroni adjustment within the five parks for each design. For the continuous displayed scale the helper compares Pearson sums rather than Pearson means, which yields exactly the same tail ordering. The diagnostic does not directly test the sequential conditional law.

Chronological common sample (CC) takes exactly the matched home and road game sets and re-pairs them by side rank without opponent labels. This is the contrast that holds the observed game totals fixed. Mark † for zero of 20,000 draws at least as extreme. Rounded raw/adjusted p-values at the floor are 0.000050/0.000250. A single exceedance gives 0.000100/0.000500. The chronological dispersion and shares reproduce the archive. Fenway had one exceedance with this seed versus zero in the earlier run, with the same significance conclusion.

| Park | \(K_C/K_M\) | Share C | Share CC = M | Dispersion C | CC | M | M−C (percent) | M−CC (percent) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Coors | 60/42 | 0.5936 | 0.6200 | 2.019 | 2.348 | 2.377 | +0.358 (+17.7%) | +0.030 (+1.3%) |
| Petco | 60/42 | 0.4750 | 0.4739 | 2.095 | 2.294 | 2.530 | +0.435 (+20.8%) | +0.236 (+10.3%) |
| Fenway | 59/42 | 0.4955 | 0.4813 | 1.880 | 2.640 | 2.951 | +1.070 (+56.9%) | +0.311 (+11.8%) |
| Citi | 66/45 | 0.4789 | 0.4790 | 1.978 | 2.009 | 2.143 | +0.164 (+8.3%) | +0.134 (+6.7%) |
| Kauffman | 59/45 | 0.4598 | 0.4345 | 2.319 | 1.877 | 1.996 | −0.323 (−13.9%) | +0.119 (+6.4%) |

| Park | Raw / adjusted p, C | Raw / adjusted p, CC | Raw / adjusted p, M |
|---|---|---|---|
| Coors | 0.000050 / 0.000250 † | 0.000050 / 0.000250 † | 0.000100 / 0.000500 |
| Petco | 0.000050 / 0.000250 † | 0.000050 / 0.000250 † | 0.000050 / 0.000250 † |
| Fenway | 0.000100 / 0.000500 | 0.000050 / 0.000250 † | 0.000050 / 0.000250 † |
| Citi | 0.000050 / 0.000250 † | 0.000050 / 0.000250 † | 0.000050 / 0.000250 † |
| Kauffman | 0.000050 / 0.000250 † | 0.000100 / 0.000500 | 0.000050 / 0.000250 † |

Median dispersion was 2.019, 2.294 and 2.377 for C, CC and M, respectively. Fenway illustrates both effects: the retained game set raised dispersion even under chronology, and requiring the same opponent raised it further. Kauffman looks better in the unmatched-sample contrast because the retained game set has lower dispersion. Matching makes the same-sample result worse. Neither conclusion estimates the true MLB false-alarm rate.

### Historical robustness

The following values give C / CC / M for the same five clubs, by season. The fitted shares and p-values are recomputed within each park-season, with 20,000 allocations and five-way adjustment separately by season and method. In particular, the diagnostic allows the overall share to differ between years. Lower dispersion with matching relative to the common sample occurred in 11 of 15 historical park-seasons (4, 3 and 4 by year), compared with zero of five in 2025. Even in years with improvement, the median matched dispersion was above one.

| Park | 2021 | 2022 | 2023 |
|---|---|---|---|
| Coors | 2.460 / 2.374 / 1.579 | 1.586 / 2.067 / 1.602 | 2.484 / 2.780 / 2.735 |
| Petco | 2.125 / 2.202 / 1.961 | 2.001 / 2.202 / 1.312 | 1.991 / 1.423 / 1.314 |
| Fenway | 1.910 / 2.006 / 2.048 | 1.886 / 2.058 / 2.796 | 1.923 / 1.846 / 2.577 |
| Citi | 1.873 / 2.502 / 2.401 | 1.813 / 2.107 / 1.548 | 2.668 / 2.392 / 1.991 |
| Kauffman | 1.677 / 1.639 / 1.561 | 2.412 / 2.079 / 2.702 | 2.558 / 2.545 / 2.170 |
| Median | 1.910 / 2.202 / 1.961 | 1.886 / 2.079 / 1.602 | 2.484 / 2.392 / 2.170 |

These are repeated descriptive comparisons, not an independent test across 15 exchangeable parks. The same clubs recur, and the historical sample supplies the design factors for the two selection strategies.

## 4. Observed 2025 stopping and endpoint results

Under Design A the decisions are unchanged by matching. The upper boundary is reached only at Coors, Fenway and Kauffman stop for futility, and Petco and Citi finish unresolved. The one-boundary rule also rejects only Coors with either pairing. The final LR column uses the full path, even after formal stopping. PF at stop can be unstable with two pairs, as at Coors (430). It describes the early retained counts.

| Park / pairing | Target and direction | Available pairs | Formal decision, 2025 date (pair) | Stop LR | PF at stop | Final PF | Continued final LR |
|---|---|---:|---|---:|---:|---:|---:|
| Coors C | 141.165 ↑ | 60 | Reject Apr 10 (6) | 141.704 | 208.57 | 146.09 | \(1.231\times10^9\) |
| Coors M | 141.165 ↑ | 42 | Reject May 10 (2) | 134.961 | 430.00 | 163.14 | \(2.997\times10^9\) |
| Petco C | 83.607 ↓ | 60 | Unresolved | — | — | 90.49 | 1.586 |
| Petco M | 83.607 ↓ | 42 | Unresolved | — | — | 90.08 | 1.565 |
| Fenway C | 114.736 ↑ | 59 | Futility Jun 8 (24) | 0.164 | 95.87 | 98.21 | 0.0370 |
| Fenway M | 114.736 ↑ | 42 | Futility Sep 21 (39) | 0.185 | 100.00 | 92.80 | 0.0218 |
| Citi C | 85.795 ↓ | 66 | Unresolved | — | — | 91.89 | 1.446 |
| Citi M | 85.795 ↓ | 45 | Unresolved | — | — | 91.95 | 1.275 |
| Kauffman C | 112.573 ↑ | 59 | Futility Jun 5 (25) | 0.139 | 87.63 | 85.12 | 0.00230 |
| Kauffman M | 112.573 ↑ | 45 | Futility Jun 5 (15) | 0.123 | 76.42 | 76.84 | 0.00209 |

| Park | C endpoint raw / adjusted | M endpoint raw / adjusted |
|---|---|---|
| Coors | \(5.0091\times10^{-11}\) / \(2.5046\times10^{-10}\) | \(3.1452\times10^{-12}\) / \(1.5726\times10^{-11}\) |
| Petco | 0.06268 / 0.31338 | 0.09465 / 0.47323 |
| Fenway | 0.62958 / 1.00000 | 0.85910 / 1.00000 |
| Citi | 0.07503 / 0.37517 | 0.11606 / 0.58029 |
| Kauffman | 0.99360 / 1.00000 | 0.99964 / 1.00000 |

The common-sample chronological replay reaches the same Coors rejection date as matching, May 10, while using 11 pairs instead of two. Its Fenway futility date is July 11 and Kauffman's is June 5. Endpoint values and full-path LR values agree exactly up to roundoff between the two common-sample policies, since the sufficient totals agree. They are timing diagnostics, with prospective conclusions based only on the actual pairing policy used.

At Coors, the original 100 and 440 crossings were April 10 (6 pairs, 12 eligible completed games) and April 19 (7 pairs, 19 eligible completed games). The matched crossings were May 10 (2 pairs, 39 eligible completed games, LR 134.961) and May 19 (4 pairs, 41 eligible completed games, LR 520.166). The nine-day gap between boundaries persists. The calendar delay from opponent matching is 30 days at either boundary. These times use the same point alternative, with only the sequential upper cutoff varying. The 440 exercise does not enlarge the reported endpoint testing family.

### Design B and the intermediate design

With matched historical alternatives, Coors's rejection is one day later than under fixed original targets. Fenway stops for futility five days later. Busch's lower-direction target produces futility on June 20. The intermediate design keeps Kauffman instead of Busch; it stops for futility on June 5, with target 112.069, LR 0.1348 and factor 76.42 at the stop. The other intermediate decisions coincide with the Design B rows. The one-boundary and the adjusted fixed test each reject only Coors in both of these families.

| Park | Matched target | Pairs | SPRT decision and pair | Stop LR / PF | Final PF / continued LR | Endpoint raw / adjusted p |
|---|---:|---:|---|---|---|---|
| Coors | 134.779 ↑ | 42 | Reject May 11 (3) | 153.299 / 343.75 | 163.14 / \(6.488\times10^8\) | \(3.1452\times10^{-12}\) / \(1.5726\times10^{-11}\) |
| Petco | 84.504 ↓ | 42 | Unresolved | — | 90.08 / 1.771 | 0.09465 / 0.47323 |
| Citi | 87.129 ↓ | 45 | Unresolved | — | 91.95 / 1.561 | 0.11606 / 0.58029 |
| Fenway | 112.814 ↑ | 42 | Futility Sep 26 (40) | 0.152 / 97.59 | 92.80 / 0.0425 | 0.85910 / 1.00000 |
| Busch | 87.903 ↓ | 45 | Futility Jun 20 (13) | 0.182 / 122.22 | 96.37 / 0.511 | 0.31841 / 1.00000 |

## 5. Simulations

Both experiments use 20,000 trials per regime or effect, keep the original five targets and use the same SPRT boundaries as Design A. Detection frequencies are unconditional, including seasons that first stop for futility or finish unresolved. Pair cost includes all pairs in such an unresolved season. Wilson Monte Carlo intervals are recorded for each probability. Where both procedures are applied to shared simulations, the final difference has a paired Monte Carlo interval.

### 5.1 Release schedules under an identical scoring law

Use independent Poisson mean 9 for road scores and mean \(9F/100\) for home scores, with target \(F\) generated at the neutral factor 100, each park's historical target, and Coors at 120. Draw a single sequence of paired observations per trial and use its relevant prefix in both methods. Each strategy puts those draws on its own 2025 release schedule. The probability of rejection by a given pair number is exactly the same on both simulated prefixes whenever that many pairs are available. The calendar comparison thus isolates observation timing and the final comparison isolates availability by the end of the season. This simulation does not adjudicate scoring comparability.

| Park and true factor | Final rejection C / M | Futility C / M | Mean pairs used C / M |
|---|---:|---:|---:|
| Coors 141.165 | 87.875% / 87.120% | 12.075% / 12.045% | 13.52 / 13.46 |
| Coors 120 | 31.795% / 28.325% | 64.715% / 61.880% | 18.21 / 17.07 |
| Petco 83.607 | 47.855% / 26.900% | 14.530% / 13.290% | 44.53 / 35.75 |
| Fenway 114.736 | 25.940% / 11.165% | 13.430% / 11.665% | 50.33 / 38.51 |
| Citi 85.795 | 36.435% / 16.220% | 14.335% / 12.455% | 52.99 / 40.24 |
| Kauffman 112.573 | 12.610% / 5.075% | 12.005% / 10.305% | 53.59 / 42.32 |

The two release schedules have equal rejection probability at pair deadlines 5, 10, 20 and 30. For Coors at factor 120, those probabilities are 0.445%, 4.325%, 15.450% and 23.220%. For the historical Coors alternative they are 4.875%, 32.515%, 72.040% and 83.780%.

| Calendar deadline | Coors historical effect C / M | Coors factor 120 C / M |
|---|---:|---:|
| Apr 15 | 9.060% / 0% | 0.920% / 0% |
| May 1 | 57.365% / 0% | 9.965% / 0% |
| Jun 1 | 79.480% / 9.060% | 19.755% / 0.920% |
| Jul 1 | 84.810% / 74.020% | 24.265% / 16.340% |
| Aug 1 | 87.295% / 78.290% | 28.875% / 18.895% |
| Sep 1 | 87.650% / 85.705% | 30.195% / 25.335% |

End-of-season power alone conceals the largest cost at Coors. Matching requires almost the same number of pairs on average at the historical effect but cannot release any pairs in April. All park/deadline results, including neutral comparisons, are in [pairing_simulation_results.csv](pairing_simulation_results.csv) and [pairing_detection_curves.csv](pairing_detection_curves.csv).

### 5.2 Scoring heterogeneity on actual games

For each retained MLB game, draw one score total from a Poisson distribution, using the 2025 archived schedules. For focal club \(i\) and opponent \(j\), the multiplicative mean is \(9G_{ij}V_g\) on the road and \(9\rho_iG_{ij}V_g\) at home. \(G_{ij}\) is a single season shock per unordered matchup shared by all its games. \(V_g\) is an independent game-specific shock. Positive shocks are mean-one gamma with shape \(1/v\), scale \(v\), and variance \(v\). A variance of zero sets the shock to one. The four main scenarios use variance 0.125 where present (shape 8), supplemented by opponent-only variances 0.0625 and 0.25. These are sensitivities, with no fitted MLB variance model.

In the joint neutral families set every \(\rho_i=1\) and generate each of the 659 distinct games once, so a game involving two selected clubs supplies the same total to both streams. Both pairing policies use identical simulated game scores. For power, change one focal club's home mean in a separate experiment on that club's schedule. This avoids imposing different means on the same shared game in incompatible focal-club alternatives. Shared scoring draws still compare both pairings within every power trial. In the table, family rejection is any of five formal SPRT rejections. Mean Pearson dispersion averages each park's fitted statistic across trials, then across parks.

| Generator (opponent var, game var) | Dispersion C / M | Family rejection C (95% MC) | Family rejection M (95% MC) |
|---|---:|---|---|
| Neither (0, 0) | 1.001 / 1.001 | 1.665% (1.497–1.852%) | 1.005% (0.876–1.153%) |
| Opponent weak (0.0625, 0) | 1.497 / 1.001 | 18.625% (18.092–19.171%) | 1.150% (1.011–1.307%) |
| Opponent only (0.125, 0) | 1.961 / 1.002 | 37.445% (36.777–38.118%) | 1.125% (0.988–1.281%) |
| Opponent strong (0.25, 0) | 2.820 / 1.001 | 58.415% (57.730–59.096%) | 1.120% (0.983–1.276%) |
| Game only (0, 0.125) | 2.002 / 2.002 | 19.400% (18.858–19.954%) | 15.220% (14.729–15.725%) |
| Both (0.125, 0.125) | 2.867 / 2.000 | 51.430% (50.737–52.122%) | 16.250% (15.745–16.768%) |

With opponent variation alone at variance 0.125, the paired difference in family rejection is −36.32 percentage points (95% MC interval −37.00 to −35.64). Game-only heterogeneity leaves dispersion unchanged on average, and both rejection rates exceed 5%. Matching also shortens the horizon, so the family-rate difference in that scenario does not show a better split model. Under the joint equal-mean game-only or combined law the required conditional null may fail. Those rejection rates describe model failure in the simulator; they are not empirical estimates of the real MLB Type I error.

| Scoring generator | Coors factor 120 by Jun 1 C / M | Coors factor 120 final C / M | Coors historical factor final C / M |
|---|---:|---:|---:|
| Neither | 19.450% / 0.955% | 31.395% / 27.940% | 87.635% / 86.925% |
| Opponent only | 34.430% / 1.055% | 35.690% / 28.545% | 57.890% / 87.270% |
| Game only | 29.120% / 6.835% | 32.295% / 31.800% | 66.280% / 65.670% |
| Both | 35.280% / 7.325% | 35.840% / 32.330% | 54.210% / 64.845% |

When opponent shocks are the only extra variation, matching at Coors's historical target sharply raises final detection despite losing pairs. Chronological futility is 42.110% in that scenario, versus 11.770% with matching. At the same time matching still loses calendar speed: historical-effect detection by June 1 is 56.825% under chronology and 10.010% under matching. At true factor 120 the matched final detection rate is also lower (table). The higher rejection rates of the unmatched rule in some weak-effect scenarios occur under a generator that also inflates equal-mean rejections. They should not be interpreted as a comparison at equal error rates.

## 6. Application-specific conditional calculation

When both games involve opponent \(j\), conditional on shared \(G_j\) and the paired total \(N\), the home-game share is

$$\frac{\rho G_j}{\rho G_j+G_j}=\frac{\rho}{1+\rho}.$$

The resulting binomial law is independent of \(G_j\). Integrating over its conditional distribution, including any information about it in **earlier released pairs**, preserves the binomial law if each new pair is conditionally independent Poisson given that multiplier and the stipulated past. Reusing an opponent can affect totals and render them dependent. The cancellation concerns the split given the total. It is the same mechanism as the shared-gamma stress experiment in the manuscript.

For opponents \(j\ne\ell\), the home-game share becomes \(q_{j\ell}=\rho G_j/(\rho G_j+G_\ell)\). At neutral \(\rho=1\), with independent prior gammas of equal shape \(\alpha\) and equal scale, the ratio \(G_j/(G_j+G_\ell)\) is Beta\((\alpha,\alpha)\) and independent of \(G_j+G_\ell\). As the neutral total is Poisson in that sum, the ratio is independent of \(N\) in this **single-pair marginal** calculation. Integrating the binomial split over the beta distribution gives a beta-binomial home count with

$$\operatorname{Var}(H\mid N=n)=\frac n4\,\frac{n+2\alpha}{1+2\alpha}.$$

For \(\alpha=8\) and \(n=18\), the variance is twice the binomial reference. When opponents recur, previous pairs can update or link the two shocks, so the prior beta distribution need not describe \(q_{j\ell}\) conditional on the sequential filtration. At nonneutral \(\rho\), the paired-total rate also depends on the ratio, so the same neutral beta-binomial argument need not apply. For a matched pair with independent game shocks, the shared opponent multiplier still cancels but the share is \(\rho V_H/(\rho V_H+V_A)\). The simple binomial generally fails. These calculations establish which nuisance term matching removes under an explicit model, without rederiving the SPRT bounds or attributing the observed MLB variation to any fitted gamma distribution.

## 7. Secondary ten-season replay

This check fixes the original 2012–2016 opponent-runs targets and puts each new pair within one season. The published long procedure is one-boundary. The futility dates below refer to what an added 0.20 boundary would do. The reported dispersion is descriptive over the full evaluation path with one fitted share per park. All ten tests reached the Monte Carlo reporting floor for excess variation after separate five-way adjustments.

| Park | Pairs C → M | Dispersion C → M | Original upper crossing | Matched upper crossing | First matched 0.20 hit |
|---|---|---|---|---|---|
| Coors | 559 → 444 | 1.930 → 2.003 | Apr 13, 2018 (68) | Jun 20, 2018 (74) | Jul 5, 2017 |
| Oracle | 573 → 463 | 1.829 → 2.091 | May 28, 2017 (24) | Jul 10, 2018 (79) | Jul 16, 2021 |
| Dodger | 568 → 464 | 1.815 → 1.893 | Apr 11, 2021 (206) | Sep 3, 2019 (152) | Sep 7, 2017 |
| Petco | 566 → 446 | 1.956 → 1.917 | Apr 9, 2018 (66) | Sep 22, 2017 (50) | May 11, 2017 |
| Angel | 469 → 359 | 1.895 → 1.916 | None | None | Aug 6, 2017 |

The same four parks cross 100 under the original one-boundary rule. Petco's later success after early futility is preserved and moves earlier. On matched paths an added futility rule would also prevent the subsequent upper crossings at Coors and Dodger Stadium. Oracle and Dodger still finish below 100 after a crossing. Their final LRs are higher with matching (Oracle 10.62 vs 0.423; Dodger 3.64 vs 0.00257). This shows sensitivity of the continued trajectory and does not date a scoring change. Long-replay matched reselection was omitted to keep the extension focused on the controlled comparison.

## 8. Recommended manuscript treatment and figures

Use **Outcome C** for the 2025 evaluation. Keep chronological pairing as the primary method. Introduce matching as a targeted follow-up to the overdispersion finding, then give the common-sample results and the availability cost together. The historical results guard against an overbroad claim that matching always worsens fit. Use the simulation as a positive control: the procedure works when the model violation it targets is actually present. This is a more useful result than presenting matching as a correction for all MLB heterogeneity. Avoid choosing the pairing scheme by the apparent success of its 2025 decisions and then attaching a prospective error claim to that choice.

If there is space for one figure, use **Figure A (dispersion)** in the main text and give Coors's dates and game counts in the text. Figure B is the most useful companion for showing availability. Move the full trajectories, null generator sensitivity and long replay to an appendix. Key unresolved issues are the live information needed when one game of a pair has already finished, the adequacy of a common within-opponent rate ratio, and how much of the residual variability comes from specific game conditions. The analysis addresses none of those by changing the target or treating the simulator as a true scoring model.

| Figure | Suggested caption |
|---|---|
| [pairing_dispersion_comparison.pdf](pairing_dispersion_comparison.pdf) | Fitted Pearson dispersion for the original five parks in 2025. The common-sample chronological pairs use exactly the games retained by opponent matching. The vertical line marks the binomial reference of one. Opponent matching increases dispersion relative to re-pairing the same games at all five parks. |
| [pairing_observation_availability.pdf](pairing_observation_availability.pdf) | Number of completed pairs by calendar date at Coors and Fenway. The curves count pairs available under the two rules even after any test has stopped. Opponent matching delays releases and uses fewer total games. |
| [opponent_matched_sprt_paths.pdf](opponent_matched_sprt_paths.pdf) | Base-10 log likelihood ratios for chronological and opponent-matched data using the original targets. Dotted lines show rejection at 100 and futility at 0.20. Solid portions are observed through formal stopping, and colored dashed continuations are retrospective. Dots mark rejection and downward triangles mark futility. Vertical ranges can differ by park. |
| [pairing_simulation_comparison.pdf](pairing_simulation_comparison.pdf) | Left: joint family rejection under equal mean rates in 20,000 simulations per generator, sharing scores whenever clubs play each other. Right: detection by June 1 for Coors at true factor 120. Both pairing rules receive the same game scores within each trial. Bars show marginal Wilson Monte Carlo intervals. Opponent matching removes the inflation due to opponent shocks alone, while the game-specific generator retains excess rejection. |

## 9. Proposed LaTeX for a later revision

**Motivation and pairing.**

~~~latex
Opponents can differ in their typical scoring levels. I therefore
tested whether matching each home game to a road game against the same
club improves the conditional binomial fit. Within each season and
opponent, I paired games by completion order and released a pair when
both games were final. I retained the original five parks, directions,
and historical alternatives for this comparison.
~~~

**Model fit with a common sample.**

~~~latex
Median Pearson dispersion in 2025 rose from 2.02 with chronological
pairing to 2.38 with opponent matching. Chronological re-pairing of
exactly the retained games gave a median of 2.29. Matching increased
dispersion relative to this common sample at all five parks, and all
five still showed excess variation after adjustment. The 2021--2023
comparison was mixed, with lower common-sample dispersion in 11 of 15
park-seasons.
~~~

**Detection and observation cost.**

~~~latex
At Coors, opponent matching reduced the sample from 60 to 42 pairs and
moved the observed rejection from April 10 to May 10. The matched
test used two pairs, but 39 eligible games had finished by that date.
With identical simulated pair counts at the historical effect, the
two schedules gave rejection probabilities of 79.5\% and 9.1\% by
June~1, and 87.9\% and 87.1\% by the final pair.
~~~

**Simulation mechanism.**

~~~latex
A shock shared by games against the same opponent cancels from the
conditional home share. In simulations with opponent shocks only,
matching reduced equal-mean family rejection from 37.45\% to 1.13\%.
With game-specific shocks only, the matched rate remained 15.22\%.
These generators isolate sources of model failure and do not estimate
the MLB false-alarm probability.
~~~

**Abstract, if space permits.**

~~~latex
Opponent matching retained the Coors signal but delayed it by a month
and increased fitted dispersion at all five parks on a common set of
2025 games.
~~~

**Discussion.**

~~~latex
The simulations show why matching can help when scoring differences
are shared within an opponent. The 2025 comparison provides little
support for that explanation alone: matching delayed the availability
of pairs and left substantial excess variation. I therefore retain
chronological pairing as the primary retrospective analysis.
~~~
