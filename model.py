"""Core prediction logic for the NFL Match Predictor.

Everything here is plain pandas / scikit-learn so it can be tested without
Streamlit. The key rule throughout: a game's features may only use
information that was available *before* kickoff.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Franchise moves: map old abbreviations so a team's history is continuous.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

FEATURES = ["elo_diff", "form_pf_diff", "form_pa_diff", "rest_diff"]
# The total depends on how much both teams score and allow, not on who is better.
TOTAL_FEATURES = ["form_pf_sum", "form_pa_sum"]

# Current divisions (team -> (conference, division)), used for playoff odds.
NFL_DIVISIONS = {
    **{t: ("AFC", "AFC East") for t in ("BUF", "MIA", "NE", "NYJ")},
    **{t: ("AFC", "AFC North") for t in ("BAL", "CIN", "CLE", "PIT")},
    **{t: ("AFC", "AFC South") for t in ("HOU", "IND", "JAX", "TEN")},
    **{t: ("AFC", "AFC West") for t in ("DEN", "KC", "LV", "LAC")},
    **{t: ("NFC", "NFC East") for t in ("DAL", "NYG", "PHI", "WAS")},
    **{t: ("NFC", "NFC North") for t in ("CHI", "DET", "GB", "MIN")},
    **{t: ("NFC", "NFC South") for t in ("ATL", "CAR", "NO", "TB")},
    **{t: ("NFC", "NFC West") for t in ("ARI", "LA", "SF", "SEA")},
}


@dataclass(frozen=True)
class Config:
    elo_start: float = 1500.0
    k_factor: float = 20.0
    home_field_elo: float = 48.0      # Elo points for playing at home
    season_revert: float = 1 / 3      # share of rating pulled back to the mean each offseason
    form_alpha: float = 0.15          # weight of the latest game in the scoring form average
    form_revert: float = 0.5          # share of scoring form pulled to league average each offseason
    league_avg_points: float = 22.0
    max_rest_diff: int = 7


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def prepare_schedule(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean an nflverse schedule: unify team codes, sort by kickoff, add flags."""
    df = raw.copy()
    for col in ("home_team", "away_team"):
        df[col] = df[col].replace(TEAM_ALIASES)
    df["gameday"] = pd.to_datetime(df["gameday"])
    df["completed"] = df["home_score"].notna() & df["away_score"].notna()
    df["neutral"] = df.get("location", "Home").eq("Neutral") if "location" in df else False
    for col in ("home_rest", "away_rest"):
        if col not in df:
            df[col] = 7
    sort_cols = [c for c in ("season", "gameday", "gametime", "game_id") if c in df]
    return df.sort_values(sort_cols, kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rolling team state (Elo + scoring form)
# ---------------------------------------------------------------------------
def elo_expected(diff: float) -> float:
    """Win probability for a side that is `diff` Elo points stronger."""
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def mov_multiplier(margin: float, winner_elo_diff: float) -> float:
    """FiveThirtyEight-style margin-of-victory multiplier.

    Bigger wins move ratings more, but less so when a heavy favourite wins
    big (that's expected, and would otherwise inflate ratings).
    """
    return math.log(abs(margin) + 1) * 2.2 / (winner_elo_diff * 0.001 + 2.2)


@dataclass
class TeamState:
    cfg: Config
    elo: dict = field(default_factory=dict)
    form_pf: dict = field(default_factory=dict)
    form_pa: dict = field(default_factory=dict)
    season: int | None = None
    history: list = field(default_factory=list)  # (season, week, team, elo) after each game

    def _ensure(self, team: str) -> None:
        if team not in self.elo:
            self.elo[team] = self.cfg.elo_start
            self.form_pf[team] = self.cfg.league_avg_points
            self.form_pa[team] = self.cfg.league_avg_points

    def roll_to_season(self, season: int) -> None:
        """Apply offseason regression to the mean when a new season starts."""
        if self.season is not None and season > self.season:
            c = self.cfg
            for t in self.elo:
                self.elo[t] += c.season_revert * (c.elo_start - self.elo[t])
                self.form_pf[t] += c.form_revert * (c.league_avg_points - self.form_pf[t])
                self.form_pa[t] += c.form_revert * (c.league_avg_points - self.form_pa[t])
        if self.season is None or season > self.season:
            self.season = season

    def features(self, home: str, away: str, neutral: bool = False,
                 home_rest: float = 7, away_rest: float = 7) -> dict:
        self._ensure(home)
        self._ensure(away)
        rest = 0 if pd.isna(home_rest) or pd.isna(away_rest) else home_rest - away_rest
        lim = self.cfg.max_rest_diff
        hfa = 0.0 if neutral else self.cfg.home_field_elo
        return {
            # Home-field advantage is part of the Elo gap, so neutral sites are handled.
            "elo_diff": self.elo[home] + hfa - self.elo[away],
            "form_pf_diff": self.form_pf[home] - self.form_pf[away],
            "form_pa_diff": self.form_pa[home] - self.form_pa[away],
            "rest_diff": float(np.clip(rest, -lim, lim)),
            "form_pf_sum": self.form_pf[home] + self.form_pf[away],
            "form_pa_sum": self.form_pa[home] + self.form_pa[away],
        }

    def elo_prob(self, home: str, away: str, neutral: bool = False) -> float:
        self._ensure(home)
        self._ensure(away)
        hfa = 0.0 if neutral else self.cfg.home_field_elo
        return elo_expected(self.elo[home] + hfa - self.elo[away])

    def update(self, home: str, away: str, home_score: float, away_score: float,
               neutral: bool, week=None) -> None:
        c = self.cfg
        hfa = 0.0 if neutral else c.home_field_elo
        diff = self.elo[home] + hfa - self.elo[away]
        expected = elo_expected(diff)
        margin = home_score - away_score
        actual = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_diff = diff if margin > 0 else -diff
        mult = mov_multiplier(margin, winner_diff) if margin != 0 else 1.0
        delta = c.k_factor * mult * (actual - expected)
        self.elo[home] += delta
        self.elo[away] -= delta

        a = c.form_alpha
        self.form_pf[home] = (1 - a) * self.form_pf[home] + a * home_score
        self.form_pa[home] = (1 - a) * self.form_pa[home] + a * away_score
        self.form_pf[away] = (1 - a) * self.form_pf[away] + a * away_score
        self.form_pa[away] = (1 - a) * self.form_pa[away] + a * home_score

        self.history.append((self.season, week, home, self.elo[home]))
        self.history.append((self.season, week, away, self.elo[away]))


def build_features(schedule: pd.DataFrame, cfg: Config = Config()) -> tuple[pd.DataFrame, TeamState]:
    """Walk through completed games in order, recording pre-game features.

    Returns one row per completed game plus the team state after the last one.
    """
    state = TeamState(cfg)
    rows = []
    for g in schedule[schedule["completed"]].itertuples(index=False):
        state.roll_to_season(g.season)
        feats = state.features(g.home_team, g.away_team, g.neutral, g.home_rest, g.away_rest)
        margin = g.home_score - g.away_score
        rows.append({
            "game_id": g.game_id, "season": g.season, "week": g.week,
            "game_type": g.game_type, "gameday": g.gameday,
            "home_team": g.home_team, "away_team": g.away_team,
            "home_score": g.home_score, "away_score": g.away_score,
            "spread_line": getattr(g, "spread_line", np.nan),
            "total_line": getattr(g, "total_line", np.nan),
            "margin": margin,
            "total": g.home_score + g.away_score,
            **feats,
            "elo_prob": state.elo_prob(g.home_team, g.away_team, g.neutral),
            "tie": margin == 0,
            "home_win": int(margin > 0),
        })
        state.update(g.home_team, g.away_team, g.home_score, g.away_score, g.neutral, g.week)
    return pd.DataFrame(rows), state


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def fit_model(train: pd.DataFrame):
    train = train[~train["tie"]]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[FEATURES], train["home_win"])
    return model


def predict_home_prob(model, feats: dict | pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame([feats]) if isinstance(feats, dict) else feats
    return model.predict_proba(X[FEATURES])[:, 1]


@dataclass
class ScoreModels:
    """Linear regressions for the home margin (spread) and combined points (total)."""
    margin: object
    total: object


def fit_score_models(train: pd.DataFrame) -> ScoreModels:
    margin = make_pipeline(StandardScaler(), LinearRegression())
    margin.fit(train[FEATURES], train["home_score"] - train["away_score"])
    total = make_pipeline(StandardScaler(), LinearRegression())
    total.fit(train[TOTAL_FEATURES], train["home_score"] + train["away_score"])
    return ScoreModels(margin, total)


def predict_scores(models: ScoreModels, feats: dict | pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predicted home margin (+ = home favoured, same sign as nflverse spread_line) and total."""
    X = pd.DataFrame([feats]) if isinstance(feats, dict) else feats
    return models.margin.predict(X[FEATURES]), models.total.predict(X[TOTAL_FEATURES])


def spread_prob(spread_line: pd.Series) -> pd.Series:
    """Convert a betting spread (nflverse: positive = home favoured) to a win
    probability with the usual normal approximation (sd ~13.5 points)."""
    from math import erf, sqrt
    return spread_line.map(lambda s: np.nan if pd.isna(s) else 0.5 * (1 + erf(s / 13.5 / sqrt(2))))


def elo_to_spread(elo_diff: float) -> float:
    """Rough points equivalent of an Elo gap (about 25 Elo per point)."""
    return elo_diff / 25.0


# ---------------------------------------------------------------------------
# Helpers for the app
# ---------------------------------------------------------------------------
def team_table(features: pd.DataFrame, state: TeamState, season: int) -> pd.DataFrame:
    """Current Elo, scoring form and this season's record for every team."""
    cur = features[features["season"] == season]
    long = pd.concat([
        pd.DataFrame({"team": cur["home_team"], "pf": cur["home_score"], "pa": cur["away_score"]}),
        pd.DataFrame({"team": cur["away_team"], "pf": cur["away_score"], "pa": cur["home_score"]}),
    ])
    rec = long.assign(
        W=(long.pf > long.pa).astype(int), L=(long.pf < long.pa).astype(int), T=(long.pf == long.pa).astype(int)
    ).groupby("team")[["W", "L", "T", "pf", "pa"]].sum()

    teams = sorted(state.elo)
    out = pd.DataFrame(index=pd.Index(teams, name="team"))
    out["elo"] = [state.elo[t] for t in teams]
    out["form_points_for"] = [state.form_pf[t] for t in teams]
    out["form_points_against"] = [state.form_pa[t] for t in teams]
    out = out.join(rec).fillna({"W": 0, "L": 0, "T": 0, "pf": 0, "pa": 0})
    for c in ("W", "L", "T"):
        out[c] = out[c].astype(int)
    out["record"] = (out["W"].astype(str) + "-" + out["L"].astype(str)
                     + out["T"].map(lambda t: f"-{t}" if t else ""))
    out["point_diff"] = (out["pf"] - out["pa"]).astype(int)

    hist = pd.DataFrame(state.history, columns=["season", "week", "team", "elo"])
    hist = hist[hist["season"] == season]
    out["elo_trend"] = [hist.loc[hist.team == t, "elo"].round(0).tolist() for t in teams]
    out = out.sort_values("elo", ascending=False)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def upcoming_games(schedule: pd.DataFrame, state: TeamState, model,
                   score_models: ScoreModels | None = None) -> pd.DataFrame:
    """Predictions for the next week of scheduled games that hasn't been played.

    With score_models, also predicts each game's margin and total.
    """
    done = schedule[schedule["completed"]]
    todo = schedule[~schedule["completed"]]
    if not done.empty:  # skip old games that never got a score (e.g. cancelled)
        todo = todo[todo["gameday"] >= done["gameday"].max()]
    if todo.empty:
        return pd.DataFrame()
    first = todo.iloc[0]
    week = todo[(todo["season"] == first["season"]) & (todo["week"] == first["week"])]
    st_ = _copy_state(state)
    st_.roll_to_season(int(first["season"]))
    rows = []
    for g in week.itertuples(index=False):
        feats = st_.features(g.home_team, g.away_team, g.neutral, g.home_rest, g.away_rest)
        p = float(predict_home_prob(model, feats)[0])
        spread_line = getattr(g, "spread_line", np.nan)
        row = {
            "gameday": g.gameday, "away_team": g.away_team, "home_team": g.home_team,
            "home_win_prob": p,
            "pick": g.home_team if p >= 0.5 else g.away_team,
            "confidence": max(p, 1 - p),
            "line_home_prob": float(spread_prob(pd.Series([spread_line])).iloc[0]),
            "spread_line": spread_line,
            "total_line": getattr(g, "total_line", np.nan),
            "neutral": bool(g.neutral),
        }
        if score_models is not None:
            margin, total = predict_scores(score_models, feats)
            row["pred_margin"], row["pred_total"] = float(margin[0]), float(total[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["season"], out.attrs["week"] = int(first["season"]), first["week"]
    return out


def predict_matchup(state: TeamState, model, home: str, away: str,
                    neutral: bool = False, season: int | None = None,
                    score_models: ScoreModels | None = None) -> dict:
    """Win probability for any pairing, using each team's current ratings.

    With score_models, also returns the predicted margin (+ = home favoured) and total.
    """
    st_ = _copy_state(state)
    if season is not None:
        st_.roll_to_season(season)
    feats = st_.features(home, away, neutral)
    p = float(predict_home_prob(model, feats)[0])
    out = {
        "home_win_prob": p,
        "elo_home_win_prob": st_.elo_prob(home, away, neutral),
        "elo_spread": elo_to_spread(feats["elo_diff"]),  # + means home favoured
        "features": feats,
    }
    if score_models is not None:
        margin, total = predict_scores(score_models, feats)
        out["margin"], out["total"] = float(margin[0]), float(total[0])
    return out


def _copy_state(state: TeamState) -> TeamState:
    return TeamState(state.cfg, dict(state.elo), dict(state.form_pf), dict(state.form_pa),
                     state.season, list(state.history))


def _scores(y: pd.Series, p: pd.Series) -> dict:
    p = p.clip(1e-6, 1 - 1e-6)
    return {
        "games": len(y),
        "accuracy": float(((p > 0.5).astype(int) == y).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
    }


def walk_forward(features: pd.DataFrame, test_seasons, min_train_season: int) -> pd.DataFrame:
    """For each test season, train only on earlier seasons and predict it.

    This mimics real use: you never get to train on the games you predict.
    """
    out = []
    for s in test_seasons:
        train = features[(features["season"] >= min_train_season) & (features["season"] < s)]
        test = features[features["season"] == s].copy()
        if train.empty or test.empty:
            continue
        test["model_prob"] = predict_home_prob(fit_model(train), test)
        test["pred_margin"], test["pred_total"] = predict_scores(fit_score_models(train), test)
        out.append(test)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def score_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """Compare the model with simple baselines on the same games (ties excluded)."""
    d = preds[~preds["tie"]].copy()
    y = d["home_win"]
    rows = {
        "This model": _scores(y, d["model_prob"]),
        "Elo only": _scores(y, d["elo_prob"]),
        "Always pick home team": {"games": len(y), "accuracy": float(y.mean()),
                                  "brier": np.nan, "log_loss": np.nan},
    }
    vegas = d.dropna(subset=["spread_line"])
    if len(vegas):
        rows["Betting line (reference)"] = _scores(vegas["home_win"], spread_prob(vegas["spread_line"]))
    return pd.DataFrame(rows).T


def score_spreads(preds: pd.DataFrame) -> pd.DataFrame:
    """Average miss, in points, on the margin and the total (games with betting lines only,
    so every row is scored on the same games)."""
    d = preds.dropna(subset=["spread_line", "total_line"])
    if d.empty:
        return pd.DataFrame()

    def mae(pred, actual):
        return float((pred - actual).abs().mean())

    return pd.DataFrame({
        "This model": {"games": len(d), "spread_mae": mae(d["pred_margin"], d["margin"]),
                       "total_mae": mae(d["pred_total"], d["total"])},
        "Elo only": {"games": len(d), "spread_mae": mae(d["elo_diff"].map(elo_to_spread), d["margin"]),
                     "total_mae": np.nan},
        "Betting line (reference)": {"games": len(d), "spread_mae": mae(d["spread_line"], d["margin"]),
                                     "total_mae": mae(d["total_line"], d["total"])},
    }).T


# ---------------------------------------------------------------------------
# Model vs betting line
# ---------------------------------------------------------------------------
EDGE_BINS = [0, 0.05, 0.10, 1.0]
EDGE_LABELS = ["Under 5 pts", "5–10 pts", "Over 10 pts"]


def line_comparison(preds: pd.DataFrame) -> pd.DataFrame:
    """Back-tested games with a betting line, with the model's and the line's picks.

    `edge` is the model's home win probability minus the line's. A spread of 0
    (pick'em) gives the line no pick, so those games never count as disagreements.
    """
    d = preds[~preds["tie"]].dropna(subset=["spread_line"]).copy()
    d["line_prob"] = spread_prob(d["spread_line"])
    d["edge"] = d["model_prob"] - d["line_prob"]
    d["model_pick"] = np.where(d["model_prob"] >= 0.5, d["home_team"], d["away_team"])
    d["line_pick"] = np.select([d["spread_line"] > 0, d["spread_line"] < 0],
                               [d["home_team"], d["away_team"]], default="")
    d["winner"] = np.where(d["home_win"] == 1, d["home_team"], d["away_team"])
    d["model_right"] = d["model_pick"] == d["winner"]
    d["line_right"] = d["line_pick"] == d["winner"]
    d["disagree"] = (d["line_pick"] != "") & (d["model_pick"] != d["line_pick"])
    return d


def disagreement_record(comp: pd.DataFrame) -> pd.DataFrame:
    """How the model and the line did, grouped by how far apart they were."""
    if comp.empty:
        return pd.DataFrame()

    def summary(d: pd.DataFrame) -> dict:
        y = d["home_win"]
        return {
            "games": len(d),
            "model_accuracy": d["model_right"].mean(),
            "line_accuracy": d["line_right"].mean(),
            "model_brier": ((d["model_prob"] - y) ** 2).mean(),
            "line_brier": ((d["line_prob"] - y) ** 2).mean(),
        }

    rows = {}
    gap = comp["edge"].abs()
    for label, lo, hi in zip(EDGE_LABELS, EDGE_BINS[:-1], EDGE_BINS[1:]):
        sub = comp[(gap >= lo) & (gap < hi)]
        if len(sub):
            rows[f"Probability gap {label}"] = summary(sub)
    sub = comp[comp["disagree"]]
    if len(sub):
        rows["Picked different winners"] = summary(sub)
    rows["All games with a line"] = summary(comp)
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Playoff odds
# ---------------------------------------------------------------------------
def simulate_playoffs(schedule: pd.DataFrame, state: TeamState, season: int,
                      n_sims: int = 10_000, divisions: dict = NFL_DIVISIONS,
                      wildcards: int = 3, seed: int = 0) -> pd.DataFrame:
    """Monte Carlo playoff odds: play out the rest of the regular season many times.

    Each remaining game is decided by the Elo win probability (ratings are held
    fixed during a simulated season). Each division winner makes the playoffs,
    plus the `wildcards` best other teams in each conference. The top seed gets
    the bye. Ties in the standings are broken by current point differential,
    then at random: a simplification of the NFL's real tiebreakers.
    """
    teams = sorted(divisions)
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    reg = schedule[(schedule["season"] == season) & (schedule.get("game_type", "REG") == "REG")]
    reg = reg[reg["home_team"].isin(idx) & reg["away_team"].isin(idx)]
    done, todo = reg[reg["completed"]], reg[~reg["completed"]]

    w, l, t, pdiff = (np.zeros(n) for _ in range(4))
    for g in done.itertuples(index=False):
        h, a, m = idx[g.home_team], idx[g.away_team], g.home_score - g.away_score
        if m > 0:
            w[h] += 1; l[a] += 1
        elif m < 0:
            w[a] += 1; l[h] += 1
        else:
            t[h] += 1; t[a] += 1
        pdiff[h] += m; pdiff[a] -= m

    st_ = _copy_state(state)
    st_.roll_to_season(season)
    p = np.array([st_.elo_prob(g.home_team, g.away_team, g.neutral) for g in todo.itertuples(index=False)])
    rng = np.random.default_rng(seed)
    home_wins = (rng.random((n_sims, len(todo))) < p).astype(float)
    H = np.zeros((len(todo), n))
    A = np.zeros((len(todo), n))
    H[np.arange(len(todo)), todo["home_team"].map(idx).to_numpy()] = 1
    A[np.arange(len(todo)), todo["away_team"].map(idx).to_numpy()] = 1
    wins = (w + 0.5 * t) + home_wins @ H + (1 - home_wins) @ A  # ties count as half a win

    # Standings key: wins first; point diff and a random draw only separate equal records.
    key = wins + np.clip(pdiff, -400, 400) * 1e-4 + rng.random((n_sims, n)) * 1e-6

    made = np.zeros((n_sims, n), dtype=bool)
    div_win = np.zeros((n_sims, n), dtype=bool)
    top_seed = np.zeros((n_sims, n), dtype=bool)
    rows = np.arange(n_sims)
    conf_of = {c for c, _ in divisions.values()}
    for conf in sorted(conf_of):
        conf_teams = np.array([idx[x] for x in teams if divisions[x][0] == conf])
        winners = []
        for div in sorted({d for c, d in divisions.values() if c == conf}):
            members = np.array([idx[x] for x in teams if divisions[x][1] == div])
            best = members[np.argmax(key[:, members], axis=1)]
            div_win[rows, best] = True
            winners.append(best)
        winners = np.stack(winners, axis=1)  # (n_sims, divisions)
        top_seed[rows, winners[rows, np.argmax(key[rows[:, None], winners], axis=1)]] = True
        others = np.where(div_win[:, conf_teams], -np.inf, key[:, conf_teams])
        wc = conf_teams[np.argsort(-others, axis=1)[:, :wildcards]]
        made[rows[:, None], wc] = True
    made |= div_win

    out = pd.DataFrame({
        "team": teams,
        "conference": [divisions[x][0] for x in teams],
        "division": [divisions[x][1] for x in teams],
        "record": [f"{int(a)}-{int(b)}" + (f"-{int(c)}" if c else "") for a, b, c in zip(w, l, t)],
        "elo": [st_.elo.get(x, st_.cfg.elo_start) for x in teams],
        "proj_wins": wins.mean(axis=0),
        "playoff_pct": made.mean(axis=0),
        "division_pct": div_win.mean(axis=0),
        "top_seed_pct": top_seed.mean(axis=0),
    })
    out.attrs["games_left"] = len(todo)
    out.attrs["n_sims"] = n_sims
    return out.sort_values(["conference", "playoff_pct", "proj_wins"],
                           ascending=[True, False, False]).reset_index(drop=True)
