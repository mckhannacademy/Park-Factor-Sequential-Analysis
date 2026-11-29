"""Estimate open-air run park factors and replay scheduled detection looks."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.stats import t

from analysis_open_air import FAMILY_ALPHA, ROOF_CLUBS
from data_2025_exploratory import MLB_CODES


TEST_CLUBS = set(MLB_CODES.values()) - ROOF_CLUBS
NEUTRAL_LOW, NEUTRAL_HIGH = 97, 103
LOOK_WEIGHTS = (.05, .10, .15, .20, .50)
LOOK_DATES = {
    2024: ("2024-05-31", "2024-06-30", "2024-07-31", "2024-08-31", "2024-09-30"),
    2025: ("2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31", "2025-09-28"),
}


def load_open_air_season(source, season):
    raw = pd.read_csv(source, parse_dates=["date", "original_game_date"])
    games = raw.loc[raw.season.eq(season)].copy()
    if (games.empty or not games.mlb_game_pk.is_unique or not games.roof_type.eq("Open").all()
            or games.is_neutral_site.any() or games[["date", "original_game_date"]].isna().any().any()
            or games.date.lt(games.original_game_date).any()):
        raise ValueError(f"Expected unique, completed open-air games in {season}")
    scores = games[["home_score", "away_score"]].to_numpy()
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores % 1 != 0).any():
        raise ValueError(f"Invalid scores in {season}")
    games = games.loc[games.home_team.isin(TEST_CLUBS) | games.away_team.isin(TEST_CLUBS)]
    series_keys = ["venue_id", "home_team", "away_team"]
    games = games.sort_values(["venue_id", "original_game_date", "game_number_in_day", "mlb_game_pk"])
    new_series = games[series_keys].ne(games[series_keys].shift()).any(axis=1)
    new_series |= games.original_game_date.diff().dt.days.gt(2)
    games = games.assign(series_id=new_series.cumsum())
    return games.sort_values(["date", "order_time_utc", "mlb_game_pk"]).reset_index(drop=True)


@dataclass
class LookDesign:
    games: pd.DataFrame
    parks: pd.DataFrame
    matrix: csr_matrix
    contrasts: np.ndarray
    venue_columns: np.ndarray
    series_sum: csr_matrix

    @property
    def scores(self):
        return self.games[["home_score", "away_score"]].to_numpy().ravel()


def build_design(games):
    parks = (games.loc[games.home_team.isin(TEST_CLUBS), ["home_team", "venue_id", "venue"]]
             .drop_duplicates(["home_team", "venue_id"]).sort_values("home_team").reset_index(drop=True))
    if set(parks.home_team) != TEST_CLUBS or len(parks) != len(TEST_CLUBS) or not parks.venue_id.is_unique:
        raise ValueError("Each tested club needs games at one distinct home venue at each look")
    categorical = pd.DataFrame({
        "batting": games[["home_team", "away_team"]].to_numpy().ravel(),
        "fielding": games[["away_team", "home_team"]].to_numpy().ravel(),
        "venue": np.repeat(games.venue_id.astype(str).to_numpy(), 2),
        "month": np.repeat(games.original_game_date.dt.strftime("%m").to_numpy(), 2),
    })
    indicators = pd.get_dummies(categorical, drop_first=True, dtype=float)
    matrix = csr_matrix(np.column_stack([np.ones(len(categorical)), np.tile([1, 0], len(games)), indicators]))
    columns = {name: index for index, name in enumerate(indicators.columns, start=2)}
    venue_columns = np.array([index for name, index in columns.items() if name.startswith("venue_")])
    contrasts = np.zeros((len(parks), matrix.shape[1]))
    for row, venue_id in enumerate(parks.venue_id):
        column = columns.get(f"venue_{venue_id}")
        if column is not None:
            contrasts[row, column] = 1
    contrasts -= contrasts.mean(axis=0)
    series = np.repeat(pd.factorize(games.series_id, sort=True)[0], 2)
    series_sum = csr_matrix((np.ones(len(series)), (series, np.arange(len(series)))))
    counts = games.groupby("venue_id").agg(home_games=("mlb_game_pk", "size"), home_series=("series_id", "nunique"))
    parks = parks.join(counts, on="venue_id")
    appearances = pd.concat([games.home_team, games.away_team]).value_counts()
    parks["eligible_club_games"] = parks.home_team.map(appearances)
    if parks.home_series.min() < 2:
        raise ValueError("Insufficient home series for cluster-based inference")
    return LookDesign(games, parks, matrix, contrasts, venue_columns, series_sum)


def fit_mean(design, scores, initial=None):
    return fit_poisson_mean(design.matrix, scores, initial)


def fit_poisson_mean(matrix, scores, initial=None):
    """Fit the Poisson log mean by Newton iteration with likelihood backtracking."""
    beta = np.zeros(matrix.shape[1]) if initial is None else initial.copy()
    if initial is None:
        beta[0] = np.log(scores.mean())
    for _ in range(30):
        linear = matrix @ beta
        mean = np.exp(linear)
        score = matrix.T @ (scores - mean)
        information = (matrix.T @ matrix.multiply(mean[:, None])).toarray()
        factor = cho_factor(information, check_finite=False)
        step = cho_solve(factor, score, check_finite=False)
        if np.max(np.abs(step)) < 1e-9:
            return beta, mean, factor
        objective = scores @ linear - mean.sum()
        while True:
            proposed = matrix @ (beta + step)
            if (np.max(proposed) < 30 and scores @ proposed - np.exp(proposed).sum() >= objective - 1e-10):
                break
            step *= .5
            if np.max(np.abs(step)) < 1e-12:
                raise RuntimeError("Park model likelihood failed to increase")
        beta += step
    raise RuntimeError("Park model did not converge")


def estimate(design, scores, initial=None):
    beta, mean, factor = fit_mean(design, scores, initial)
    impact = design.matrix @ cho_solve(factor, design.contrasts.T, check_finite=False)
    scores_by_series = design.series_sum @ ((scores - mean)[:, None] * impact)
    groups, observations = design.series_sum.shape
    correction = groups / (groups - 1) * (observations - 1) / (observations - len(beta))
    standard_errors = np.sqrt(correction * np.sum(scores_by_series**2, axis=0))
    if not np.isfinite(standard_errors).all() or (standard_errors <= 0).any():
        raise ValueError("Degenerate series-clustered park uncertainty")
    return design.contrasts @ beta, standard_errors


def critical_values(design, family_alpha):
    return t.isf(family_alpha / (2 * len(design.parks)), design.parks.home_series.to_numpy() - 1)


def interval_table(design, log_factor, standard_error, family_alpha):
    margin = critical_values(design, family_alpha) * standard_error
    lower, upper = 100 * np.exp(log_factor - margin), 100 * np.exp(log_factor + margin)
    return design.parks.assign(
        adjusted_park_factor=100 * np.exp(log_factor), simultaneous_ci_low=lower, simultaneous_ci_high=upper,
        different_from_100=(lower > 100) | (upper < 100),
        classification=np.select(
            [lower > NEUTRAL_HIGH, upper < NEUTRAL_LOW, (lower >= NEUTRAL_LOW) & (upper <= NEUTRAL_HIGH)],
            ["above 103", "below 97", "practically neutral"], default="uncertain",
        ),
        series_clustered_log_se=standard_error,
        park_interval_alpha=family_alpha / len(design.parks),
    )


def detection_summary(looks):
    last = looks.drop_duplicates("venue_id", keep="last").set_index("venue_id")
    summary = last[["home_team", "venue", "adjusted_park_factor", "classification"]].rename(
        columns={"classification": "last_look_classification"},
    )
    flags = {
        "different_from_100": looks.different_from_100,
        "outside_neutral_band": looks.classification.isin(["above 103", "below 97"]),
        "practically_neutral": looks.classification.eq("practically neutral"),
    }
    for name, mask in flags.items():
        first = looks.loc[mask].drop_duplicates("venue_id").set_index("venue_id")
        first = first[["look_date", "home_games", "eligible_club_games", "adjusted_park_factor",
                       "simultaneous_ci_low", "simultaneous_ci_high"]]
        summary = summary.join(first.add_prefix(f"first_{name}_"))
    return summary.reset_index()


def plot_season_end(table, path):
    table = table.sort_values("adjusted_park_factor")
    factor = table.adjusted_park_factor
    low, high = table.simultaneous_ci_low, table.simultaneous_ci_high
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    ax.axvspan(NEUTRAL_LOW, NEUTRAL_HIGH, color="#e3efea", label="Practical neutrality (97–103)")
    ax.axvline(100, color="#52645f", lw=1, ls="--")
    ax.errorbar(factor, table.home_team, xerr=[factor - low, high - factor], fmt="o", color="#224c75",
                ecolor="#7d97b1", capsize=2, ms=4, label="Adjusted estimate and interval")
    ax.set(xlabel="Run park factor (100 = typical open-air park)", ylabel=None,
           title="2025 open-air run park factors\nSeason-end model with Bonferroni intervals (95% nominal family coverage)")
    ax.legend(loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_analysis(source, output):
    games = load_open_air_season(source, 2025)
    tables = []
    for cutoff, weight in zip(LOOK_DATES[2025], LOOK_WEIGHTS, strict=True):
        design = build_design(games.loc[games.date.le(cutoff)])
        estimate_log, se = estimate(design, design.scores)
        table = interval_table(design, estimate_log, se, FAMILY_ALPHA * weight)
        tables.append(table.assign(look_date=cutoff, alpha_weight=weight, model_games=len(design.games)))
    looks = pd.concat(tables, ignore_index=True)
    end = interval_table(design, estimate_log, se, FAMILY_ALPHA).assign(look_date=cutoff, model_games=len(design.games))
    end = end.sort_values("adjusted_park_factor", ascending=False)
    timing = detection_summary(looks)
    output.mkdir(parents=True, exist_ok=True)
    end.to_csv(output / "season_end_factors.csv", index=False)
    looks.to_csv(output / "scheduled_looks.csv", index=False)
    timing.to_csv(output / "detection_timing.csv", index=False)
    plot_season_end(end, output / "season_end_factors.png")
    settings = {
        "source": source.as_posix(), "season": 2025, "parks_tested": len(TEST_CLUBS),
        "model_games": len(games), "inference": "Poisson log-mean fit with series-clustered sandwich variance (CR1). Student t critical values with home series minus one degrees of freedom give approximate marginal intervals.",
        "predictors": "Venue, batting club, fielding club, home batting indicator, and original game month. Each game contributes both scores.",
        "estimand": "Multiplier of expected runs per game compared with the equal-weight geometric mean of the 22 tested park multipliers, for the same teams, batting status and month.",
        "eligibility": "Open-air regular-season games involving at least one of the 22 tested clubs. Scores in suspended games enter on completion.",
        "clustering": "Games at the same venue within consecutive matchups between the same clubs, allowing a gap of at most two calendar days. Both score lines share the series cluster.",
        "neutral_zone": [NEUTRAL_LOW, NEUTRAL_HIGH], "family_alpha": FAMILY_ALPHA,
        "season_end": "One separately interpreted fixed season-end analysis with Bonferroni intervals across 22 parks.",
        "monitoring": "Five calendar looks. Each look divides its family alpha by 22. The family alpha weights sum to one across looks. First detection is reported at a scheduled look.",
        "look_alpha_weights": dict(zip(LOOK_DATES[2025], LOOK_WEIGHTS, strict=True)),
    }
    (output / "analysis_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return end, timing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_2021_present/open_air_games.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_adjusted_open_air_2025"))
    args = parser.parse_args()
    season_end, first = run_analysis(args.source, args.output_dir)
    print(season_end[["home_team", "adjusted_park_factor", "simultaneous_ci_low", "simultaneous_ci_high", "classification"]].to_string(index=False))
    timing_columns = ["venue", "first_different_from_100_look_date", "first_outside_neutral_band_look_date",
                      "first_outside_neutral_band_home_games"]
    detected = first.loc[first.first_different_from_100_look_date.notna(), timing_columns]
    print(detected.to_string(index=False) if not detected.empty else "No park differed from 100 at a scheduled look.")
