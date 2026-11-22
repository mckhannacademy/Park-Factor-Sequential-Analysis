"""Exploratory, game-level sequential run park factors and a model-based diagnostic.

The descriptive factor is 100 * (home total runs/game)/(road total runs/game).
It is not the MLB Statcast player-adjusted park factor.

The optional paired Poisson e-process is a *model-dependent* teaching baseline,
not a nonparametric validation of a park's causal scoring effect.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


DEFAULT_Q_HIGH = 105 / (100 + 105)


@dataclass(frozen=True)
class ParkFactorState:
    home_games: int = 0
    away_games: int = 0
    home_total_runs: int = 0
    away_total_runs: int = 0

    @property
    def home_rate(self) -> float:
        return self.home_total_runs / self.home_games if self.home_games else float("nan")

    @property
    def away_rate(self) -> float:
        return self.away_total_runs / self.away_games if self.away_games else float("nan")

    @property
    def run_park_factor(self) -> float:
        # An undefined denominator is reported as NaN, not as a false large value.
        if self.home_games == 0 or self.away_games == 0 or self.away_total_runs == 0:
            return float("nan")
        return 100.0 * self.home_rate / self.away_rate


def update_park_factor(
    state: ParkFactorState, *, is_home: bool, runs_for: int, runs_against: int
) -> ParkFactorState:
    """Incrementally update one TEAM-game (a result already known at this stage).

    A game contributes its *combined* runs to the home or away rate. This
    immutable update avoids accidentally counting previous games twice.
    """
    if not isinstance(is_home, (bool, np.bool_)):
        raise TypeError("is_home must be a boolean")
    for name, value in (("runs_for", runs_for), ("runs_against", runs_against)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    total = int(runs_for) + int(runs_against)
    if is_home:
        return ParkFactorState(
            home_games=state.home_games + 1,
            away_games=state.away_games,
            home_total_runs=state.home_total_runs + total,
            away_total_runs=state.away_total_runs,
        )
    return ParkFactorState(
        home_games=state.home_games,
        away_games=state.away_games + 1,
        home_total_runs=state.home_total_runs,
        away_total_runs=state.away_total_runs + total,
    )


REQUIRED = {"team", "date", "source_game_order", "home_away", "runs_for", "runs_against"}


def _prepared_games(games: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(games.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    d = games.copy()
    d["date"] = pd.to_datetime(d["date"], errors="raise")
    d["source_game_order"] = pd.to_numeric(d["source_game_order"], errors="raise").astype(int)
    # The collector controls venue exclusions; this updater processes rows provided.
    if not d["home_away"].isin(["Home", "Away"]).all():
        raise ValueError("home_away must contain only 'Home' and 'Away'")
    for col in ["runs_for", "runs_against"]:
        vals = pd.to_numeric(d[col], errors="raise")
        if vals.isna().any() or (vals < 0).any() or (vals % 1 != 0).any():
            raise ValueError(f"Invalid {col} values")
        d[col] = vals.astype(int)
    if d.duplicated(["team", "source_game_order"]).any():
        raise ValueError("Duplicate team / source_game_order records")
    return d.sort_values(["team", "date", "source_game_order"], kind="stable").reset_index(drop=True)


def sequential_run_park_factors(games: pd.DataFrame) -> pd.DataFrame:
    """One cumulative factor snapshot after *each* eligible team-game.

    Includes both home and away games; at the start of a season, a factor may
    be undefined until one home and one away game are recorded.
    """
    d = _prepared_games(games)
    results = []
    for team, group in d.groupby("team", sort=True):
        state = ParkFactorState()
        for n, row in enumerate(group.itertuples(index=False), start=1):
            state = update_park_factor(
                state,
                is_home=row.home_away == "Home",
                runs_for=int(row.runs_for),
                runs_against=int(row.runs_against),
            )
            results.append({
                "team": team,
                "date": row.date,
                "game_number": n,
                "source_game_order": row.source_game_order,
                "opponent": getattr(row, "opponent", None),
                "home_away": row.home_away,
                "runs_for": int(row.runs_for),
                "runs_against": int(row.runs_against),
                "total_runs": int(row.runs_for) + int(row.runs_against),
                "home_games": state.home_games,
                "away_games": state.away_games,
                "home_total_runs": state.home_total_runs,
                "away_total_runs": state.away_total_runs,
                "home_runs_per_game": state.home_rate,
                "away_runs_per_game": state.away_rate,
                "run_park_factor": state.run_park_factor,
            })
    return pd.DataFrame(results)


def _logsumexp2(a: float, b: float) -> float:
    m = max(a, b)
    return m + math.log(math.exp(a-m) + math.exp(b-m))


def paired_poisson_eprocess(games: pd.DataFrame, *, alpha: float = 0.05,
                             q_high: float = DEFAULT_Q_HIGH,
                             q_alternative: float | None = None,
                             opponent_runs_only: bool = False) -> pd.DataFrame:
    """Matched-game Poisson likelihood-ratio e-process (diagnostic).

    Pair kth eligible home game with kth eligible away game in each team's
    chronological HOME and AWAY lists. A pair is released only on completion.
    Model assumption (strong): conditional on pre-pair information, the two
    total-run counts are independent Poisson with the same (possibly changing)
    mean under H0. Conditional on their sum, H ~ Binomial(H+A, 1/2).

    Fixed q_high > 0.5 and q_low=1-q_high define the mixture alternatives.
    The default targets park factors 105 and 100/1.05.
    An explicit q_alternative uses a single fixed reference in either direction.
    With opponent_runs_only, each game contributes only the focal club's runs against.
    Under this specific conditional model each component is a martingale;
    their 50/50 mixture is a valid e-process. In real MLB, opponent mix,
    scheduling, innings, temporal variation, etc. may invalidate the model.

    This evaluates equal HOME versus AWAY scoring intensity for this team's
    games; it does not, by itself, test the exact Statcast venue-effect null.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if q_alternative is None:
        if not 0.5 < q_high < 1:
            raise ValueError("q_high must be in (0.5,1)")
        q = q_high
    else:
        if not 0 < q_alternative < 1:
            raise ValueError("q_alternative must be in (0,1)")
        q = q_alternative
    log_home, log_away = math.log(2*q), math.log(2*(1-q))
    d = _prepared_games(games)
    d["scoring_runs"] = d.runs_against if opponent_runs_only else d.runs_for + d.runs_against
    output = []
    for team, group in d.groupby("team", sort=True):
        home = group.loc[group.home_away == "Home"].reset_index(drop=True)
        away = group.loc[group.home_away == "Away"].reset_index(drop=True)
        n_pairs = min(len(home), len(away))
        log_high = log_low = 0.0
        maximum_log_e = 0.0
        first_rejection_pair = None
        cumulative_h = cumulative_a = 0
        pairs = []
        for i in range(n_pairs):
            h, a = home.iloc[i], away.iloc[i]
            pair_complete = max((h.date, h.source_game_order), (a.date, a.source_game_order))
            pairs.append((pair_complete, i + 1, h, a))
        # Monotone completion times: pair k cannot complete before pair k-1.
        pairs.sort(key=lambda p: (p[0][0], p[0][1], p[1]))
        for completed, pair_no, h, a in pairs:
            H = int(h.scoring_runs)
            A = int(a.scoring_runs)
            cumulative_h += H
            cumulative_a += A
            log_high += H * log_home + A * log_away
            log_e = log_high
            if q_alternative is None:
                log_low += H * log_away + A * log_home
                log_e = _logsumexp2(log_high, log_low) - math.log(2)
            maximum_log_e = max(maximum_log_e, log_e)
            rejected = maximum_log_e >= math.log(1/alpha)
            if rejected and first_rejection_pair is None:
                first_rejection_pair = pair_no
            output.append({
                "team": team,
                "pair_number": pair_no,
                "date": completed[0],
                "home_date": h.date,
                "away_date": a.date,
                "home_pair_runs": H,
                "away_pair_runs": A,
                "cumulative_home_pair_runs": cumulative_h,
                "cumulative_away_pair_runs": cumulative_a,
                "paired_run_park_factor": 100.0 * cumulative_h / cumulative_a if cumulative_a > 0 else float("nan"),
                "log_e_value": log_e,
                "e_value": math.exp(log_e) if log_e < 700 else float("inf"),
                "anytime_p_value": min(1.0, math.exp(-maximum_log_e)),
                "ever_rejected": rejected,
                "first_rejection_pair": first_rejection_pair,
                "alpha": alpha,
            })
    result = pd.DataFrame(output)
    if result.empty:
        return result
    return result.assign(q_high=q) if q_alternative is None else result.assign(q_alternative=q)


def add_pair_game_numbers(game_path: pd.DataFrame, pair_path: pd.DataFrame) -> pd.DataFrame:
    """Attach the eligible game number for each side and for pair completion."""
    games = game_path.assign(pair_number=game_path.groupby(["team", "home_away"]).cumcount() + 1)
    keys = ["team", "pair_number"]
    for side in ("home", "away"):
        lookup = games.loc[games.home_away.eq(side.capitalize()), keys + ["game_number"]]
        pair_path = pair_path.merge(lookup.rename(columns={"game_number": f"{side}_game_number"}),
                                    on=keys, validate="one_to_one")
    return pair_path.assign(completion_game_number=pair_path[["home_game_number", "away_game_number"]].max(axis=1))
