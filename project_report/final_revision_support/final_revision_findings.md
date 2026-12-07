# Findings for the final report

These results supplement [park_factor_final.tex](../park_factor_final.tex) and the earlier [implementation audit](../../report_verification.md). The report studies two questions: whether a park differs from its club's road baseline, and whether home scoring has departed from a historical forecast. The recommended contribution is the second question's forecast-tolerant likelihood ratio, supported by the new tolerance sweep, information calculation and historical model check.

## Executive summary

- **The cutoff materially changes the apparent cost of forecast tolerance.** Going from 0% to 5% tolerance dropped detection of a sustained 20% Kauffman run increase from 42.22% to 10.04% at the common cutoff. At separately calibrated cutoffs for the same forecast-error profiles, detection dropped from 39.79% to 29.76%. The calibrated 5% rule also signaled at Camden in May 2025, while the common cutoff produced no alarm there.
- **Futility explains most of the power gap at Coors.** At the historical design factor, 2,448 of 20,000 simulated seasons stopped for futility. Of those, 2,373 would subsequently have crossed the same upper boundary. This accounts for the entire 11.865 percentage-point gap between the two- and one-boundary rules. The average number of pairs consumed was 13.44 versus 16.19.
- **The negative binomial materially improves the 2024 forecast distributions.** Run residual variance fell from 2.414 under Poisson to 0.969 when the 2023-based dispersion was used. Central 95% predictive coverage rose from 80.6% to 96.0%. Club-specific forecast errors remained sizeable, including some far beyond 5%. The check supports a better marginal count model without verifying the sequential null.
- **An early crossing and persistence are separate results.** Oracle's historical lower-scoring alternative has zero expected log growth at factor 90.56. Dodger Stadium's has zero expected growth at 92.16. A persistent factor below 100 but above either value can make the corresponding likelihood ratio decline.

## 1. Statistical objectives for the manuscript

### Directional sequential testing

At park $j$, pair the $k$th eligible home game with the $k$th eligible road game within the season and release their counts together on the later completion date. Denote the combined runs in the two games by $H_{jk},A_{jk}$ and their sum by $N_{jk}$. The idealized per-park filtration $\mathcal F_{j,k-1}$ contains the historical reference sample, the pairing schedule used by the algorithm, and earlier released pairs. The test requires that $H_{jk}\mid \mathcal F_{j,k-1},N_{jk}\sim\operatorname{Binomial}(N_{jk},q_j)$. Its parameter is the conditional rate ratio $\rho_j=q_j/(1-q_j)$ or the park factor $100\rho_j$. Conditional independent Poisson totals with equal baseline rates up to $\rho_j$ are sufficient. Actual games can be public before their pairs are released, so the guarantee concerns the stated information structure.

Selection ranks the 22 eligible parks by the absolute deviation of their 2021–2023 historical factor $F_j$ from 100 and fixes the top five and $q_{*j}=F_j/(100+F_j)$ using only those years. The null is $q_j\le1/2$ if $q_{*j}>1/2$ and $q_j\ge1/2$ otherwise. The alternative used for betting and the futility bound is the point $q_{*j}$. Let $\Lambda_{jk}$ be the product of $(2q_{*j})^{H_{ji}}[2(1-q_{*j})]^{A_{ji}}$ over updates $i\le k$. The raw crossing times are

$$T_{Uj}=\inf\{k:\Lambda_{jk}\ge100\},\quad T_{Lj}=\inf\{k:\Lambda_{jk}\le0.20\}.$$

At a finite limit $K_j$, use $T_j=\min(T_{Uj},T_{Lj},K_j)$. $D_j$ is reject or futility if the corresponding boundary is hit first by $K_j$, and unresolved otherwise. A crossing on the final pair counts. Simulated 2025 limits are 60, 60, 59, 66, 59 pairs for Coors, Petco, Fenway, Citi and Kauffman respectively. The one-boundary test drops $T_L$. The fixed-sample test uses only the directional conditional p-value at $K_j$ and always consumes $K_j$ pairs.

Conditional on the historical choices and the specified model, the union bound controls $P(\exists j\text{ with true }H_{0j}\text{ and }D_j=\mathrm{reject})\le0.05$. By monotonicity of the likelihood ratio in the home count, its null conditional expectation is bounded by its expectation at 1/2. Invoke the conservative SPRT bounds from Lecture 3 for $P_{q_{*j}}(D_j=\mathrm{futility})\le0.20$. This is a bound at the design alternative on one route to nonrejection. Unresolved seasons can lower final power further, and weaker effects can reach futility far more often. Use $\pi_j(k)=P(T_j\le k,D_j=\mathrm{reject})$, $\pi_j(K_j)$, and $E[T_j]$ as unconditional performance measures over all trials. Pair count measures data used by the procedure. It differs from both elapsed calendar time and total eligible games already played. The analysis compares early detection against error and observation costs, without a fitted scalar loss or an optimality claim for the composite finite-horizon problem.

### Departures from historical forecasts

A stream is one club and one outcome, combined runs or home runs scored by both teams in a completed eligible home series. Use the series total $Y_t$. The pre-series filtration $\mathcal G_{t-1}$ includes training data, forecasts and schedule inputs available at that opener, past released series totals, and other-venue game finals used in the adjustment. On the working model $Y_t\mid\mathcal G_{t-1}\sim\operatorname{NB}(\theta_t,\phi)$ with variance $\theta_t+\phi\theta_t^2$. Forecast $\mu_t$ is the rolling-adjusted sum of predicted batting-side means. The evaluated replay uses 2022–2024 regression fits and fixed dispersion from earlier errors, 0.05256445 for runs and 0.03738019 for home runs. A prospective claim requires that the rule selecting games and updating forecasts is enforceable in this filtration.

The exact-forecast null is $\theta_t=\mu_t$ throughout. The tolerance null is $(1-\delta)\mu_t\le\theta_t\le(1+\delta)\mu_t$ throughout. Set $R_0(r)=0$, update $R_t(r)=(1+R_{t-1}(r))L_t^\delta(r)$ with the band-edge likelihood ratio, and use $M_t^\delta=\sum_rR_t(r)/6$. The stopping time is $T=\inf\{t:M_t^\delta\ge B\}$, assigning no alarm when no crossing occurs by that stream's final update. The principal error criterion is the chance of any false alarm in the 44 prescribed streams by their fixed cap of 64 updates. The valid-increment argument and the Lecture 9 finite-horizon result give per-stream bound $64/B$, yielding 56,320 by a union bound at 5%. The archive has 50–53 updates per stream. The cap is coded, but prospective registration and opening-day schedule snapshots are unverified. Each detector's null and error budget apply separately.

With $\nu$ the first affected series, count $P_\nu(\nu\le T\le\nu+d-1)$ over **all** trials, where the deadline is clipped to the observed horizon. The CSV distinguishes $P(T<\nu)$, $P(T>K)$, and $P(T<\nu\text{ or }T>K)$ (no successful post-change detection). These are different quantities. The delay summary is $T-\nu+1$ conditional on a successful post-change alarm by $K$. In this schedule $\nu$ is Kauffman's 13th home series in 2025, against Tampa Bay, completed June 26. The 20th affected series ended May 7, 2026, and there are 40 affected series in all.

## 2. Verified baseline results worth keeping

- The 2025 shortlist is Coors, Petco, Fenway, Citi and Kauffman, with historical factors 141.2, 83.6, 114.7, 85.8 and 112.6. Coors alone crossed 100 on April 10 (six pairs, 12 eligible games). On the same path it crossed 440 on April 19 (seven pairs, 14 of 19 games). This holds the scoring path fixed and isolates the consequence of the family cutoff. Table 1's endpoint p-values are exact one-sided conditional binomial results adjusted across five parks. [2025 results](../top_five_sprt_results.json).
- In the independent Poisson simulator, 2025 analytic family rejection rates for the two-boundary, one-boundary and fixed-sample rules were 1.70%, 1.77%, 4.63%. Matched cutoffs reached 4.85%, 4.83%, 4.90% in independent synthetic validation. The 19.66% two-boundary alarm rate under independent gamma multipliers is a model stress test with equal marginal means. It is evidence of sensitivity to conditional misspecification. [2025 results](../top_five_sprt_results.json).
- The verified 2025 opponent-runs benchmark gives Coors 131.4 raw and 122.2 adjusted, with interval 93.3–159.9; all five adjusted intervals include 100. The raw and adjusted estimates share the same matchup benchmark sample. They compare a different outcome from the paired test. Keep only the Coors example in the main text if space is limited. [Implementation audit](../../report_verification.md).
- Four 2017–2026 one-boundary opponent-runs paths crossed. Petco would have stopped at 0.20 on May 16, 2017 and only later crossed 100 on April 9, 2018. The observed comparison illustrates the same stopping-cost question as the simulations. [Opponent-runs figure](../opponent_runs_ten_season_paths.pdf).
- Under the archived exact-forecast, size-matched experiment, the sustained +20% Kauffman change gave final detection 39.8%, 60.8%, and 68.4% for fixed start, all starts with ongoing monitoring, and endpoint-only, respectively. A separate paired run gave 17.1% for all starts and 8.1% for fixed start by the 20th affected series. The new tolerance experiment compares **the same** every-series rule across tolerances. Its calibrated cutoffs come from a different operational null comparison. [Original calibration](../../output_monitor_calibration/matched_power.csv) and [deadline experiment](../review_simulation_results.json).

## 3. Forecast-tolerance experiment

The six alternative multipliers and equal weights stay fixed. The nearest alternative to the reference mean is $1/1.10$, a 9.09% reduction, so each lies strictly outside every band through 7.5%. Each family trial draws independent series Gamma–Poisson counts around the same archived forecasts, with the same counts used for every tolerance. Independence is a simulation assumption across clubs and outcomes. The validation scenarios are exact forecasts, constants $\pm1\%,\pm2.5\%,\pm5\%,\pm7.5\%$, and linear drift from $-5\%$ to $+5\%$ along each stream. This includes both edges of every detector's own band. Use the null classification column before calling an alarm a false alarm. For example, at +5% sustained error only 5% and 7.5% tolerances place that generating process in the null. Drift is inside a band only if the whole path is inside.

At the **common** boundary, compare behavior of the formal rules at 56,320. For the **calibrated** comparison, the common practical goal is to suppress alarms under exact, $-5\%$, $+5\%$ and linear drift scenarios. For each profile, take the 4,751st smallest log maximum across 5,000 families (each maximum uses all 44 streams and all available looks). The calibration rule moves to the next representable larger log value, giving a strict crossing of the order statistic and excluding ties. Use the largest of the four cutoffs for each tolerance. Independent validation uses 5,000 new families per profile. That calibration is an operational comparison across four specified scenarios, with formal guarantees only at the analytic boundary under each corresponding null. In the 10,000-trial power simulations, counts are shared across all five tolerances and both cutoff policies. Differences from the zero-tolerance rule use paired Monte Carlo intervals in the numerical outputs.

### Family alarms

At 56,320, "outside" marks profiles outside that column's detector null. Unmarked entries are simulated Type I rates under the stated tolerance null. Zero means zero observed alarms in 5,000 families, with a Wilson upper limit of 0.077%, rather than a zero alarm probability.

| Forecast deviation | 0% tolerance | 1% | 2.5% | 5% | 7.5% |
|---|---:|---:|---:|---:|---:|
| Exact | 0.44% | 0.12% | 0.04% | 0.00% | 0.00% |
| −1% | 0.90% outside | 0.42% | 0.18% | 0.02% | 0.00% |
| +1% | 0.78% outside | 0.36% | 0.18% | 0.04% | 0.00% |
| −2.5% | 1.38% outside | 0.72% outside | 0.28% | 0.08% | 0.02% |
| +2.5% | 1.62% outside | 0.78% outside | 0.42% | 0.04% | 0.00% |
| −5% | 6.22% outside | 3.98% outside | 1.58% outside | 0.36% | 0.08% |
| +5% | 6.56% outside | 3.52% outside | 1.30% outside | 0.34% | 0.02% |
| Drift −5% to +5% | 1.00% outside | 0.46% outside | 0.14% outside | 0.02% | 0.00% |
| −7.5% | 22.46% outside | 13.74% outside | 5.84% outside | 1.02% outside | 0.20% |
| +7.5% | 23.56% outside | 13.56% outside | 5.44% outside | 1.08% outside | 0.18% |

For example, the +5% result with a 5% band is 0.34% (95% Wilson MC interval 0.21%–0.54%). Under 0% tolerance the 6.56% rate in that same scenario is an operational alarm rate outside the exact null (interval 5.91%–7.28%). With separate operational calibration, +5% supplied the highest fitted cutoff for every tolerance, but the worst **held-out** profile sometimes differed.

| Tolerance | Calibrated cutoff | Exact | −5% | +5% | Drift | Largest held-out rate (MC interval for the selected profile) |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 74,733.16 | 0.24% | 5.18% | 5.36% | 0.74% | 5.36% (4.77–6.02%) |
| 1% | 37,352.24 | 0.28% | 5.22% | 5.14% | 0.86% | 5.22% (4.64–5.87%) |
| 2.5% | 14,461.59 | 0.36% | 5.46% | 5.16% | 0.92% | 5.46% (4.86–6.12%) |
| 5% | 3,898.37 | 0.50% | 5.16% | 4.98% | 1.18% | 5.16% (4.58–5.81%) |
| 7.5% | 1,353.72 | 0.54% | 4.96% | 5.22% | 1.20% | 5.22% (4.64–5.87%) |

These intervals are marginal for the displayed profile and do not incorporate selection of the largest rate. The operating alarm rates near 5% are estimates for the four calibration profiles. At 7.5% tolerance, a sustained +7.5% forecast error is **inside the detector's formal null** but outside the calibration profiles. It produced a 14.60% alarm rate at the tuned cutoff, compared with 0.18% at 56,320. This is a concrete failure of the tuned cutoff to control the whole band in the simulator. The full validation output also reports the fitted procedures on the other profiles.

### Detection and delay

Final detection, as percentages of all trials, is shown for each sustained scoring shift. Each cell gives the common-boundary result followed by the calibrated result.

| Tolerance | −30% | −20% | −10% | +10% | +20% | +30% |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 99.81 / 99.76 | 60.21 / 56.88 | 2.37 / 2.05 | 2.49 / 2.08 | 42.22 / 39.79 | 93.63 / 92.77 |
| 1% | 99.55 / 99.72 | 50.87 / 55.57 | 1.40 / 1.87 | 1.39 / 1.88 | 34.30 / 37.91 | 90.36 / 91.83 |
| 2.5% | 98.88 / 99.58 | 37.17 / 52.77 | 0.60 / 1.62 | 0.53 / 1.61 | 23.29 / 35.17 | 83.42 / 90.50 |
| 5% | 94.98 / 99.35 | 17.82 / 46.36 | 0.10 / 1.33 | 0.08 / 1.23 | 10.04 / 29.76 | 66.17 / 87.25 |
| 7.5% | 84.79 / 98.68 | 7.19 / 38.38 | 0.01 / 0.94 | 0.01 / 0.93 | 3.20 / 24.43 | 43.40 / 83.01 |

For +20%, the move from 0% to 5% cost 32.18 percentage points at 56,320 (paired MC interval −33.10 to −31.26 points) and 10.03 points after calibration (−10.63 to −9.43). The separate cutoffs reduce the end-of-window cost but still leave a material detection difference. The table below shows the early behavior for this key shift. The complete CSV also includes early and delay results for the other five shifts. No +20% trials had pre-change alarms, so no alarm and no successful post-change detection agree to the reported precision for this shift.

| Policy | Tolerance | By 5 | By 10 | By 20 | By 40 | No alarm | Mean / median delay among detections |
|---|---:|---:|---:|---:|---:|---:|---:|
| Common | 0% | 0.07% | 0.97% | 7.58% | 42.22% | 57.78% | 28.53 / 30 |
| Common | 1% | 0.05% | 0.73% | 5.63% | 34.30% | 65.70% | 29.10 / 31 |
| Common | 2.5% | 0.02% | 0.40% | 3.27% | 23.29% | 76.71% | 29.86 / 31 |
| Common | 5% | 0.00% | 0.15% | 1.22% | 10.04% | 89.96% | 30.67 / 33 |
| Common | 7.5% | 0.00% | 0.05% | 0.46% | 3.20% | 96.80% | 29.92 / 31 |
| Calibrated | 0% | 0.05% | 0.87% | 6.75% | 39.79% | 60.21% | 28.86 / 30 |
| Calibrated | 1% | 0.06% | 0.89% | 6.77% | 37.91% | 62.09% | 28.68 / 30 |
| Calibrated | 2.5% | 0.12% | 0.98% | 6.77% | 35.17% | 64.83% | 28.39 / 30 |
| Calibrated | 5% | 0.12% | 1.09% | 6.39% | 29.76% | 70.24% | 28.02 / 29 |
| Calibrated | 7.5% | 0.12% | 1.08% | 5.75% | 24.43% | 75.57% | 27.51 / 29 |

At the calibrated 10-series deadline the 5% rule actually detected 0.22 percentage points more often than the exact rule (paired MC interval 0.12–0.32 points). The prevalence was around 1% and the ordering reversed by 20. The shorter conditional mean delay for the widest bands reflects which trials detected by the end. It does not establish an unconditional speed advantage.

### Camden and Sutter at the common and calibrated cutoffs

| Tolerance | Camden common alarm (series) | Camden peak / 56,320 | Sutter common alarm (series) | Sutter peak / 56,320 | Camden tuned alarm (series) | Sutter tuned alarm (series) |
|---|---|---:|---|---:|---|---|
| 0% | Jul 30, 2025 (18) | 1.372 | Sep 14, 2025 (24) | $1.24\times10^8$ | Jul 30, 2025 (18) | Sep 14, 2025 (24) |
| 1% | None | 0.843 | Apr 19, 2026 (29) | $3.45\times10^7$ | Jul 30, 2025 (18) | Sep 14, 2025 (24) |
| 2.5% | None | 0.417 | Apr 19, 2026 (29) | $5.45\times10^6$ | Jul 30, 2025 (18) | Sep 14, 2025 (24) |
| 5% | None | 0.138 | May 17, 2026 (33) | $3.06\times10^5$ | May 18, 2025 (8) | Sep 14, 2025 (24) |
| 7.5% | None | 0.050 | Jun 17, 2026 (36) | $2.17\times10^4$ | May 18, 2025 (8) | Sep 14, 2025 (24) |

For a fixed path the same peaks underlie both columns of cutoffs. For example the 5% peaks are 7,778 at Camden and $1.72\times10^{10}$ at Sutter. One percent tolerance is already sufficient to remove Camden's alarm at 56,320. At the tuned cutoffs every tolerance signals at both parks. The 5% and 7.5% variants signal earlier at Camden despite lower peak statistics because their tuned cutoffs are also smaller. This is the strongest retrospective illustration of comparing choices of likelihood ratio at a fixed cutoff versus comparing complete rules with separate calibration. Keep the operating objective explicit when presenting the result.

## 4. Expected log evidence and held-out historical diagnostics

### Expected log evidence

The project-specific validity argument needs only monotonicity of the component likelihood ratio and the negative-binomial stochastic order at fixed dispersion. Its expectation is maximized at the edge touched by the component and equals one there. The boundary ratio is also conditionally log-growth optimal for **one** matched directional alternative: the boundary is a member of the composite null, so the Lecture 5 simple-null upper bound applies to every candidate valid for the whole band. The boundary ratio is valid throughout the band and achieves that bound. Full derivations, including the Poisson limit, are in [theoretical_results.md](theoretical_results.md).

Let $P_c$ be the series law at mean $c\mu_t$. Expected log growth is $D(P_a\|P_b)-D(P_a\|P_r)$, where $a$ is the actual multiplier, $b$ the band edge and $r$ the design multiplier. Moving the edge toward an outside change on the same side lowers the first divergence. A mismatch with the actual mean still costs the second divergence. For instance, the 1.50 component has expected log growth $-0.503$ per series at $\delta=0$ and $-0.545$ at $\delta=0.05$ for a genuine +10% increase. The 1.10 component at those tolerances has positive growth of 0.0547 and 0.0130. Averaging over the actual Kauffman forecast sequence gives these best-component growth rates in natural log units per affected series:

| True sustained shift | Best design multiplier on this grid | 0% tolerance | 1% | 2.5% | 5% | 7.5% |
|---|---:|---:|---:|---:|---:|---:|
| −30% | 0.667 | 0.6099 | 0.5756 | 0.5253 | 0.4449 | 0.3690 |
| −20% | 0.800 | 0.2588 | 0.2362 | 0.2037 | 0.1539 | 0.1100 |
| −10% | 0.909 | 0.0604 | 0.0493 | 0.0347 | 0.0155 | 0.0036 |
| +10% | 1.100 | 0.0547 | 0.0439 | 0.0300 | 0.0130 | 0.0032 |
| +20% | 1.250 | 0.1984 | 0.1760 | 0.1453 | 0.1012 | 0.0652 |
| +30% | 1.250 | 0.4385 | 0.4048 | 0.3573 | 0.2859 | 0.2238 |

At +20%, 5% tolerance roughly halves best-component mean growth. Cumulative expected log evidence over 40 affected series goes from 7.93 to 4.05. Independent simulated mean log increments agree with their analytic values within about 2.02 marginal Monte Carlo SE across all configurations. These checks reuse draws across components within each shift. For a +30% change, best-component cumulative expected log evidence first exceeds $\log(6B)$ at series 29 with zero tolerance and never does so by 40 at 5% tolerance. The single-component calculation accounts for its mixture weight and serves only as an information scale. The non-iid forecasts and finite horizon preclude applying the iid detection-delay theorem directly.

### Historical forecast diagnostic

Use forecasts trained through 2023 to predict 2024 and dispersion estimated on the **earlier** 2023 errors. The 2023 forecast used 2022 data. The 2023 rows are included as an estimation-sample check and 2024 is the validation year. The rolling forecast uses earlier finalized scores during 2024, as the model specifies. These diagnostics do not use years or outcomes selected due to a subsequent alarm. There are 576 qualifying series per outcome. Z is $(Y_t-\mu_t)/\sqrt{\mu_t+\phi\mu_t^2}$. A seeded uniform within each count's CDF jump produces randomized PITs, with the same uniform used for Poisson and NB for a given observation. Coverage uses discrete central intervals and is compared to their actual mean model coverage. No iid goodness-of-fit p-value is reported.

| 2024 outcome and model | Mean Z | Var Z | % with abs(Z) > 2 (model expectation) | PIT below .05 / above .95 | 95% coverage (discrete expectation) | Within-club lag 1 |
|---|---:|---:|---:|---:|---:|---:|
| Runs, Poisson | −0.089 | 2.414 | 20.66 (4.49) | 16.15% / 12.67% | 80.56% (96.01%) | 0.085 |
| Runs, negative binomial | −0.051 | 0.969 | 4.34 (4.24) | 6.25% / 3.99% | 96.01% (95.72%) | 0.086 |
| Home runs, Poisson | −0.029 | 1.214 | 5.21 (4.23) | 7.29% / 5.38% | 95.83% (96.89%) | 0.007 |
| Home runs, negative binomial | −0.021 | 0.915 | 2.43 (4.13) | 4.17% / 3.47% | 98.09% (96.80%) | 0.007 |

Run dispersion was substantially closer to one after the variance correction. Home-run predictive intervals were slightly wide overall, although the share of $\lvert Z\rvert>3$ was 0.87% against a model expectation of 0.58%. Negative-binomial Z 5th, 50th and 95th percentiles were (−1.56, −0.10, 1.68) for runs and (−1.42, −0.05, 1.58) for home runs. The audit shows approximately 98% of total forecast counts for both outcomes. Aggregate closeness hides differences, including 83.2% of forecast runs for Atlanta and 115.3% for San Diego, and 74.0% of forecast home runs for Atlanta and 137.2% for Cleveland. Parks may differ from their historical forecasts for many reasons. Use these as descriptive errors rather than a clean no-change sample. Mean home-run Z went from +0.183 to −0.178 across lowest and highest forecast quartiles. April run Z averaged −0.242 and July +0.144. The pooled lag-1 values use residuals centered within each club and adjacent observations within a season. These patterns leave room for local forecast bias and dependence. They do not establish how often the true conditional mean lies in a 5% band.

## 5. SPRT stopping distributions and split diagnostics

### Same-cutoff futility costs

At the historical alternatives, compare the following analytic-cutoff results on 20,000 trials per park. The “later upper” event evaluates the exact same data after a simulated stop using that SPRT's upper boundary. It is a counterfactual diagnostic, not another opportunity for a formal rejection. For separately matched rules the upper thresholds differ, so differences in their rejection fractions need not equal the same-threshold stopping loss.

| Park | Reject | Futility | Unresolved | Futility then later upper | Later upper given futility | Mean pairs, SPRT / one-boundary / fixed |
|---|---:|---:|---:|---:|---:|---:|
| Coors | 87.705% | 12.240% | 0.055% | 11.865% | 96.94% | 13.44 / 16.19 / 60 |
| Petco | 48.005% | 14.020% | 37.975% | 1.180% | 8.42% | 44.69 / 50.11 / 60 |
| Fenway | 25.595% | 13.645% | 60.760% | 0.205% | 1.50% | 50.38 / 55.09 / 59 |
| Citi | 36.000% | 14.495% | 49.505% | 0.590% | 4.07% | 52.93 / 58.94 / 66 |
| Kauffman | 12.650% | 12.265% | 75.085% | 0.015% | 0.12% | 53.51 / 57.43 / 59 |

Coors's 11.87% later-crossing share has a 95% Wilson Monte Carlo interval of about 11.42–12.32%. Even at its more moderate true factor of 120, 65.15% stopped for futility and 13.94% of all paths stopped there before reaching 100 subsequently. At that effect, final rejection was 31.35% / 45.29% / 78.21%, mean pairs used were 17.88 / 45.85 / 60 and medians were 13 / 60 / 60. By pair 20 the same methods rejected in 15.38% / 16.20% / 0% of seasons. Under separately matched cutoffs, final rejection at factor 120 became 36.40% / 53.62% / 79.00%. For Fenway at true factor 110, the analytic rules instead reached 8.61% / 8.66% / 22.01% at the final pair. Calendar dates are deliberately absent from this simulation comparison.

The fixed cutoff is raw endpoint $p\le0.01$ or simulation-matched $p\approx0.0107364$. The sequential rules use 100 each analytically, and matched upper likelihood ratios 41.3703 for SPRT and 43.2853 for one boundary. Futility remains at 0.20. The main SPRT draws were regenerated using the original power seed and their final rejection fractions match the archive exactly. Full outputs include all curves and decisions for historical alternatives, moderate alternatives at factor 110 or $100/1.10$ in the historical direction, and Coors at 120.

### Conditional split variation and drift

Both sets of per-park diagnostics use 20,000 multivariate-hypergeometric draws per park, conditioning the null model on the pair totals and total home count, with a separate five-way Bonferroni correction per analysis. The table uses the archived draws for 2025 and a fresh seed for 2017–2026. Here “pairs” is the count included in the path, which can include zero-total pairs excluded from the dispersion denominator.

| Analysis | Park | Pairs (nonzero) | Fitted home share | Pearson dispersion | MC p | Bonferroni p |
|---|---|---:|---:|---:|---:|---:|
| 2025 combined | Coors | 60 (60) | 0.594 | 2.019 | 0.00005 | 0.00025 |
| 2025 combined | Petco | 60 (60) | 0.475 | 2.095 | 0.00005 | 0.00025 |
| 2025 combined | Fenway | 59 (59) | 0.495 | 1.880 | 0.00005 | 0.00025 |
| 2025 combined | Citi | 66 (66) | 0.479 | 1.978 | 0.00005 | 0.00025 |
| 2025 combined | Kauffman | 59 (59) | 0.460 | 2.319 | 0.00005 | 0.00025 |
| 2017–26 opponent | Coors | 559 (558) | 0.546 | 1.930 | 0.00005 | 0.00025 |
| 2017–26 opponent | Oracle | 573 (571) | 0.476 | 1.829 | 0.00005 | 0.00025 |
| 2017–26 opponent | Dodger | 568 (563) | 0.488 | 1.815 | 0.00005 | 0.00025 |
| 2017–26 opponent | Petco | 566 (564) | 0.468 | 1.956 | 0.00005 | 0.00025 |
| 2017–26 opponent | Angel | 469 (466) | 0.495 | 1.895 | 0.00005 | 0.00025 |

Identical p-values reflect zero exceedances at the simulation's plus-one reporting floor. The shared-gamma generator preserves the conditional binomial. Independent shape-8 gamma multipliers instead give a conditional beta-binomial split with variance inflation $(n+16)/17$ at paired total $n$. Plugging in the observed 2025 combined-run totals gives mean inflation 1.99, about the same scale as the observed dispersion. For the long opponent-runs totals the analogous mean is 1.48. These are illustrations using a fixed stress generator and actual totals. They do not attribute the observed variation to those gamma multipliers.

| Long-replay park | Historical target factor | Factor at zero expected log growth |
|---|---:|---:|
| Coors | 129.04 | 113.58 |
| Oracle | 82.00 | 90.56 |
| Dodger | 84.92 | 92.16 |
| Petco | 85.65 | 92.55 |
| Angel | 87.01 | 93.28 |

An upper-target park has positive growth above its zero-growth factor and a lower-target park has positive growth below its zero-growth factor. The zero is between 100 and the target. The archived declining paths are compatible with a persistent effect weaker than the fitted target. They do not date a change.

### Optional shortlist calculation

Using the same Coors factor-120 draws and holding the historical design target and futility threshold fixed, the powers for sizes 3, 5, 10 and 22 were 34.26%, 31.35%, 27.65% and 23.72%, with boundaries 60, 100, 200 and 440. The CSV gives the actual nesting of candidate clubs. This measures the cutoff effect on a single common path distribution. A broader shortlist also tests additional hypotheses, so a portfolio-wide power comparison is a different analysis. Keep five as the historical design in the report. Design-target optimization and a new mixture-SPRT comparison were unnecessary for the main tolerance question and were not undertaken here.

## 6. Forecast feedback

The experiment uses the same game-level rolling windows reconstructed and validated against the original archived replay. It evaluates two generating laws. Under **fixed truth**, the conditional series mean is the sum of the unadjusted game predictions. Both the fixed and rolling forecasts are evaluated against those exact same simulated scores. The rolling forecasts adapt to earlier observed games, so their predicted means sometimes differ from the fixed conditional mean by more than the tolerance. Under **predictable rolling truth**, the rolling adjustment uses only simulated games with a final date strictly before the opener, and this adjusted forecast is also the conditional mean for the next series. Under either generator a series has a common mean-one gamma shock with the archived outcome dispersion and independent conditional game counts. The two metrics use separate simulated streams. In the second generator, each simulated series' games are generated at its opener, with their scores only available for forecast updates after their listed final dates. Thus the rolling mean is predictable under the simulated information rule. Its generator is a test of that rule under an assumed model. It does not establish that MLB scoring responds to the forecast in the same fashion.

The analytic cutoff is 56,320. The other cutoff is each detector's threshold from the four **fixed-forecast** profiles in Section 3. These cutoffs were carried forward without recalibrating to the feedback mechanism. Interpret fixed-truth/rolling-forecast rates as operational alarm incidence because some conditional means can lie outside each detector's null. Predictability permits changing forecasts in the theoretical argument as long as the conditional distribution and mean band are respected.

| Generating law and forecast used | 0% common | 5% common | 0% calibrated | 5% calibrated |
|---|---:|---:|---:|---:|
| Fixed truth, fixed forecast | 0.78% | 0.06% | 0.56% | 0.90% |
| Fixed truth, rolling forecast | 1.16% | 0.06% | 0.84% | 1.28% |
| Predictable rolling truth, rolling forecast | 0.74% | 0.00% | 0.54% | 0.94% |

When the truth stayed fixed, rolling updates moved the true conditional mean outside the detector's 5% band at 19.98% of evaluated series/trial combinations and somewhere in every sampled family. Under that generator the rolling adjustment increased the tuned 5% detector's operational alarm rate by 0.38 percentage points (paired MC interval 0.12–0.64); at 56,320 both versions signaled in 0.06%. Under rolling truth the adjustment is part of the true conditional mean. Every series is then in both nulls by construction, and the 0.00% outcome for the 5% common cutoff is a count of zero in 5,000 draws. The much lower tuned exact rates here relative to the archived 5.08–6.56% comparison reflect different cutoffs. The older experiment calibrated near 5% at **exact forecasts alone**, whereas this one used cutoffs chosen to guard against ±5% forecast error as well.

## 7. Figures and proposed captions

1. [forecast_tolerance_sensitivity.pdf](forecast_tolerance_sensitivity.pdf). **Calibration and detection as the forecast tolerance varies.** Top panels show the probability of any alarm across 44 streams under four shared forecast-error scenarios, evaluated on 5,000 independent simulated families per scenario. Bottom panels show detection of three sustained Kauffman run increases in 10,000 trials per shift. Points along each tolerance line share generated counts. The left panels use 56,320, and the right panels use separately calibrated thresholds. Shading gives marginal Wilson Monte Carlo intervals. The panels separate the effect of changing the likelihood ratio at a common threshold from the effect of also tuning the threshold.
2. [forecast_tolerance_detection_curves.pdf](forecast_tolerance_detection_curves.pdf). **Detection for the +20% Kauffman run change and two historical home-run replays.** The top panels use 40 affected series, with first-alarm detection probabilities over all trials. The bottom panels show the ratio of the peak statistic to each cutoff. One marks the alarm threshold. The continued path used to compute a peak is descriptive after the first alarm. The Camden and Sutter plots use separate log scales.
3. [negative_binomial_information.pdf](negative_binomial_information.pdf). **Expected post-change log evidence on the Kauffman schedule.** For each simulated shift and tolerance, the best of the six components is chosen by its expected growth over the 40 affected forecasts. Moving the corresponding band edge toward the true mean reduces this growth. These means describe individual components and do not give e-SR delay estimates.
4. [historical_forecast_diagnostics.pdf](historical_forecast_diagnostics.pdf). **Held-out 2024 calibration of series forecasts.** The left panels compare randomized predictive quantiles under Poisson and the negative binomial, using the same randomization draw per observed count. The right panels show negative-binomial standardized residuals against forecast magnitude. The model was trained on 2022–2023 and the dispersion estimated from 2023 errors only. The negative-binomial adjustment reduces the excess spread for runs. The figure checks marginal fit.
5. [sprt_detection_curves.pdf](sprt_detection_curves.pdf). **Timing and end-of-season rejection of three tests.** The panels use the Coors historical target, Coors with true factor 120 and Fenway with true factor 110. Each compares the three procedures on shared Poisson draws with the actual number of available 2025 pairs. The fixed-sample rule has a single final look. The analytic comparison shares the upper cutoff across sequential procedures, and the matched comparison uses separate cutoffs fit under a synthetic Poisson null.

## 8. Recommended manuscript organization

1. **Motivation and goals.** Give one example illustrating the scale of a park factor and the reason a fan might want an early answer. Name the separate forecast-change question once. Define false alarms, detection by a deadline, and observations used as the comparison criteria.
2. **Home–road model and primary replay.** Keep the paired observations, filtration, selected directional null and both SPRT boundaries together. Present Coors's two dates and counts. Use course results for the stopping bounds. Put the full candidate list and the alternate 2024–2026 resets in an appendix.
3. **Power, costs and model fit.** Use the stopping-cost result at Coors and the moderate factor-120 result to illustrate why early stopping can help or hurt. Include the compact split-model diagnostic and the shared/independent-gamma explanation. Keep the full per-park tables and exact calibration order statistic in an appendix. The matchup model belongs there with the Coors result summarized in one sentence. The ten-season replay merits Petco's example and Oracle's drift explanation in the main text if space permits, with the full figure in an appendix.
4. **Forecast monitoring and tolerance.** State the series-level conditional law, the observed replay's information limits, and the tolerance null together. Bring Camden's original 1% forecast perturbation near the start of this section. Use the least-favorable-edge argument and the KL difference for the project-specific method. Invoke the Lecture 9 e-SR result once. Use the main tolerance-sensitivity figure and one short table. Place the full early curves, feedback check, complete historical model diagnostics and alternative-grid detail in an appendix. Give the held-out 2024 coverage comparison in the main text.
5. **Discussion.** Tie the recommendation to the operating objective and the simulation assumptions. End on the specific tradeoff: the cutoff can erase much of the simulation power gap at some tolerances, but a model with good aggregate calibration can still miss individual venue forecasts. Explain how strong an effect had to be for a quick signal. Avoid claiming a unique best tolerance or relating an alarm directly to the wall or relocation.

**Ranked placement.** In the abstract, prioritize the forecast-tolerance comparison at common and calibrated thresholds, the Coors early crossing, and one sentence on model fit. In the introduction, use the Camden sensitivity to motivate the extension and define both objectives. In the main results, prioritize the tolerance sweep, its single-component growth explanation, and the Coors stopping-cost experiment. Use the 2024 check to support the forecasting working model. Keep full alternative grids, simulation thresholds and data sources, forecast-feedback scenarios, all park diagnostics, neutral-venue model encodings and preparation details in the appendix. [Reproduction and data dictionary](README.md).

**Possible abstract result sentence.** “For a sustained 20% run increase, a 5% forecast tolerance reduced detection from 42.2% to 10.0% at the common model-based threshold and from 39.8% to 29.8% after calibrating each rule to the same four forecast-error scenarios.” Follow with the observed Camden reversal in the main text to show why the cutoff policy affects the case interpretation.

**Remaining uncertainties.** The repository does not establish preregistered series membership, a prospective snapshot of all forecast inputs, or exact data retrieval dates. No complete lecture PDFs were available locally; lecture references use the supplied numbering. Simulated families and the 2024 historical check cannot establish the actual live MLB error rate. The separately tuned cutoff comparisons cover four profiles, not the entire band. Unmodeled shared shocks, weather, roster changes or heterogeneous forecast biases may change results. A portfolio-wide shortlist comparison and selection of new SPRT targets would be additional analyses. The report-specific method is an application of course ideas to this scoring model, without a claim of literature-wide novelty.
