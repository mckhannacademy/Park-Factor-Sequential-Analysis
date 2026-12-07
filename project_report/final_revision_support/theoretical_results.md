# Project-specific calculations

These calculations use the mean–dispersion convention in the code, the historical directional likelihood ratio and the lecture results listed in the project brief. No lecture PDFs were present in the workspace, so lecture numbers and theorem labels follow that brief.

## What comes from the course

**Previously established course material.** Invoke bounded optional stopping (Lecture 1), conservative SPRT error bounds with possible nontermination (Lecture 3), the role of KL information and expected log growth (Lectures 4 and 9), likelihood-ratio log-growth optimality at a simple null (Lecture 5), fixed mixtures (Lecture 6), the e-SR construction and finite-horizon bound (Lecture 9), and Bonferroni or alpha spending (Lecture 11). Lecture 7 and Lecture 9's composite-baseline material motivate checking an increment against a whole null set. The proofs needed here concern the selected distributions and the changed likelihood ratio.

## 1. Negative-binomial boundary increment

**Direct application of course material to the project.** Fix the information available before the series, so $\mu>0$, $r$, $\delta$, and $\phi$ are known. For $\phi>0$ put $s=1/\phi$. The mass at $y$ for mean $m$ is

$$f(y;m,\phi)=\frac{\Gamma(y+s)}{y!\Gamma(s)}\frac{(\phi m)^y}{(1+\phi m)^{y+s}}.$$

An upper component uses $b=1+\delta$ and $r>b$. A lower component uses $b=1-\delta$ and $r<b$. Cancelling the factors independent of the mean gives

$$\log L^\delta(r)=Y\log(r/b)-(Y+1/\phi)\log\!\left(\frac{1+\phi r\mu}{1+\phi b\mu}\right).$$

The Poisson limit is $Y\log(r/b)-\mu(r-b)$, which also matches the separate $\phi=0$ branch in the code.

The increment in log likelihood ratio on increasing $y$ by one is $\log[r(1+\phi b\mu)/\{b(1+\phi r\mu)\}]$, with the sign of $r-b$. For the stochastic order, use the same $G\sim\operatorname{Gamma}(1/\phi,\text{scale }\phi)$ for two means $m_1<m_2$. Conditional on $G$, add an independent $\operatorname{Poisson}((m_2-m_1)G)$ to a $\operatorname{Poisson}(m_1G)$ draw. The second count is at least the first and has the required larger-mean law. Consequently $E_\theta L^\delta(r)$ is largest at the upper edge for an upper component and at the lower edge for a lower component. At that edge the likelihood ratio integrates to one. Hence

$$\sup_{\theta\in[(1-\delta)\mu,(1+\delta)\mu]} E_\theta[L^\delta(r)\mid\mathcal G_{t-1}]=1.$$

This checks conditional e-factor validity. Products from fixed restart times and the fixed-weight mixture meet the conditions of the course e-SR and finite-horizon bounds. The latter and the union bound give $44\cdot64/B$ for the family and $B=56{,}320$ at 5%. The conditional distributions, prospective filtration, and cap are conditions of that conclusion. The implemented alternatives remain outside the band throughout the grid because the smallest distance to 1 is $1-1/1.10=0.09091>0.075$.

## 2. Growth, misspecification, and the cost of tolerance

**Additional project-specific derivation.** If the true conditional mean is $a\mu$ at the same dispersion,

$$g(a,r,\delta)=a\mu\log(r/b)-(a\mu+1/\phi)\log\!\left(\frac{1+\phi r\mu}{1+\phi b\mu}\right).$$

In the Poisson limit this is $a\mu\log(r/b)-\mu(r-b)$. Write $P_c=\operatorname{NB}(c\mu,\phi)$. Then

$$g = D_{\mathrm{KL}}(P_a\|P_b)-D_{\mathrm{KL}}(P_a\|P_r).$$

Matching $r=a$ gives the first divergence alone. An overspecified $r$ can give negative growth even under a real shift when the second divergence is larger. In particular, at the null edge $a=b$ any retained component $r\ne b$ has strictly negative growth. At fixed $r,a,\mu,\phi$,

$$\frac{\partial g}{\partial b}=\frac{\mu(b-a)}{b(1+\phi b\mu)}.$$

Thus moving the edge toward a true change **on the same side and still outside the band** decreases expected log growth. The derivative changes sign if the edge passes the true mean. There is no universal monotonicity claim for realized paths, wrong-direction components, the whole mixture or the empirically tuned detectors. This explains the common-boundary power tradeoff separately from the effects of recalibrating thresholds.

The information tables use the actual 40 post-onset Kauffman forecasts and run dispersion. They sum $g_t$ across series for every component. One restart/component contributes its product with weight $1/6$, so a diagnostic sufficient level for **that one term** is $\log(6B)$. The first time the *sum of expectations* reaches that value is only an information scale. It is neither an expected hitting time nor a bound on delay. The observed forecast levels vary, the window ends after 40 affected series, and the e-SR sums over all restart times.

## 3. Conditional log-growth optimality of one component

**Direct application of course material to the project.** Set $P=P_r$, a specified mean outside the band, and $Q=P_b$, the null edge in its direction. Every e-factor $A\ge0$ valid for the composite null also obeys $E_Q A\le1$. With $L=dP/dQ$, Jensen's inequality gives

$$E_P\log A-E_P\log L=E_P\log(A/L)\le \log E_P(A/L)=\log E_Q A\le0.$$

The negative-binomial laws share support. For a zero-valued candidate the inequality is interpreted with extended log expectation. Section 1 proves $L$ is admissible for **all** means in the band, so it attains the bound $D_{\mathrm{KL}}(P\|Q)$. This is the Lecture 5 simple-null result applied at a least favorable edge. The conclusion is conditional and for the matched alternative, with fixed dispersion. It gives no simultaneous optimality for six alternatives or for the e-SR stopping time, especially with an unknown change time and a finite non-iid horizon.

## 4. Shared versus independent gamma multipliers for matched games

**Additional project-specific derivation.** At an equal-mean null, the simulator draws conditionally independent Poisson game totals with rates $9G_H$ and $9G_A$. A shared $G_H=G_A$ increases each marginal variance to $9+81/8$. Conditioning on the total $N$ still gives $H\mid N\sim\operatorname{Binomial}(N,1/2)$ because the two conditional rates have the same common factor.

With independent multipliers of shape 8 and common scale $1/8$, the change of variables $(G_H,G_A)\mapsto(Q,S)=(G_H/(G_H+G_A),G_H+G_A)$ factors the density as Beta$(8,8)$ in $Q$ and Gamma$(16,1/8)$ in $S$. Since the total is Poisson$(9S)$, conditioning on $N$ leaves the law of $Q$ unchanged. Given $N,Q$, the **runs in the home game**, rather than home runs, are Binomial$(N,Q)$. Integrating out $Q$ gives

$$P(H=h\mid N=n)=\binom nh\frac{\mathrm B(h+8,n-h+8)}{\mathrm B(8,8)},\qquad
\operatorname{Var}(H\mid N=n)=\frac n4\frac{n+16}{17}.$$

The inflation is $1+(n-1)/17$. At $n=18$, it is 2.0. This makes extra split variation plausible even with equal marginal game means and the same marginal variance as the shared-gamma generator. The simulated beta-binomial is an explanatory stress model for the paired likelihood. It is not established as the conditional law of baseball scores.

## 5. Where a directional SPRT's evidence changes sign

**Additional project-specific derivation.** In a pair with total $n$ and true home share $q$, the expected log increment for a fixed $q_*$ is

$$n\{q\log(2q_*)+(1-q)\log(2(1-q_*))\}.$$

For $n>0$ and $q_*\ne 1/2$, its zero lies at

$$q_{\rm zero}=\frac{-\log[2(1-q_*)]}{\log[q_* /(1-q_*)]},\qquad
F_{\rm zero}=100\frac{q_{\rm zero}}{1-q_{\rm zero}}.$$

The zero lies between the reference 100 and the historical design factor. For an upper alternative, actual $F>F_{\rm zero}$ gives positive growth. For a lower alternative, actual $F<F_{\rm zero}$ gives positive growth. For either direction, a weaker departure on the historically selected side of 100 can produce negative growth against the particular historical alternative. Consequently a declining continued likelihood ratio at Oracle Park or Dodger Stadium is compatible with a modest persistent departure as well as randomness or a changing scoring environment. The continued paths alone do not identify a change point. The table `sprt_zero_drift_factors.csv` applies this formula to each historical alternative.
