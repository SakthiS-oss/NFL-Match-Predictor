import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import (  # noqa: E402
    Config, TeamState, build_features, disagreement_record, elo_expected, fit_model,
    fit_score_models, line_comparison, predict_matchup, prepare_schedule, score_spreads,
    simulate_playoffs, team_table, upcoming_games, walk_forward,
)

FAKE_DIVISIONS = {"A": ("X", "X1"), "B": ("X", "X1"), "C": ("X", "X2"), "D": ("X", "X2")}


def make_schedule(n_seasons=3, seed=0):
    """Small fake league where team A is clearly the best."""
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D"]
    strength = {"A": 10, "B": 3, "C": 0, "D": -8}
    rows = []
    for s in range(2020, 2020 + n_seasons):
        for w in range(1, 13):
            pairs = [("A", "B"), ("C", "D")] if w % 2 else [("B", "C"), ("D", "A")]
            for h, a in pairs:
                hs = 21 + strength[h] + 2 + rng.normal(0, 6)
                as_ = 21 + strength[a] + rng.normal(0, 6)
                rows.append(dict(game_id=f"{s}_{w}_{a}_{h}", season=s, game_type="REG", week=w,
                                 gameday=f"{s}-09-{w + 1:02d}", gametime="13:00",
                                 home_team=h, away_team=a, home_score=round(hs), away_score=round(as_),
                                 location="Home", home_rest=7, away_rest=7, spread_line=np.nan))
    # one unplayed week
    rows.append(dict(game_id="x", season=2020 + n_seasons - 1, game_type="REG", week=13,
                     gameday=f"{2020 + n_seasons - 1}-12-30", gametime="13:00", home_team="D",
                     away_team="A", home_score=np.nan, away_score=np.nan, location="Home",
                     home_rest=7, away_rest=7, spread_line=-7.0))
    return prepare_schedule(pd.DataFrame(rows)), teams


def test_team_aliases_merge_relocated_franchises():
    raw = pd.DataFrame(dict(game_id=["g"], season=[2015], game_type=["REG"], week=[1],
                            gameday=["2015-09-10"], home_team=["OAK"], away_team=["SD"],
                            home_score=[10], away_score=[3]))
    df = prepare_schedule(raw)
    assert df.loc[0, "home_team"] == "LV" and df.loc[0, "away_team"] == "LAC"


def test_features_use_only_pregame_information():
    sched, _ = make_schedule()
    feats, _ = build_features(sched)
    first = feats.iloc[0]
    assert first["elo_diff"] == Config().home_field_elo  # nobody has played yet: only home field
    assert first["form_pf_diff"] == 0
    # Changing a later score must not change any earlier game's features.
    sched2 = sched.copy()
    last_done = sched2.index[sched2["completed"]][-1]
    sched2.loc[last_done, "home_score"] += 50
    feats2, _ = build_features(sched2)
    pd.testing.assert_frame_equal(feats.iloc[:-1][["elo_diff", "form_pf_diff"]],
                                  feats2.iloc[:-1][["elo_diff", "form_pf_diff"]])


def test_elo_is_zero_sum_and_ranks_best_team_first():
    sched, teams = make_schedule()
    _, state = build_features(sched)
    assert sum(state.elo.values()) == pytest.approx(1500 * len(teams))
    assert max(state.elo, key=state.elo.get) == "A"
    assert min(state.elo, key=state.elo.get) == "D"


def test_tie_moves_ratings_toward_each_other():
    s = TeamState(Config())
    s.roll_to_season(2020)
    s.features("X", "Y")
    s.elo["X"], s.elo["Y"] = 1600, 1400
    s.update("X", "Y", 20, 20, neutral=True)
    assert s.elo["X"] < 1600 and s.elo["Y"] > 1400


def test_offseason_regression():
    s = TeamState(Config(season_revert=0.5))
    s.roll_to_season(2020)
    s.features("X", "Y")
    s.elo["X"] = 1700
    s.roll_to_season(2021)
    assert s.elo["X"] == pytest.approx(1600)


def test_home_field_and_neutral_site():
    s = TeamState(Config())
    assert s.elo_prob("X", "Y") > 0.5
    assert s.elo_prob("X", "Y", neutral=True) == pytest.approx(0.5)
    assert elo_expected(0) == 0.5


def test_model_prefers_stronger_team_both_ways():
    sched, _ = make_schedule()
    feats, state = build_features(sched)
    model = fit_model(feats)
    assert predict_matchup(state, model, "A", "D")["home_win_prob"] > 0.7
    assert predict_matchup(state, model, "D", "A")["home_win_prob"] < 0.4
    home = predict_matchup(state, model, "B", "C")["home_win_prob"]
    neutral = predict_matchup(state, model, "B", "C", neutral=True)["home_win_prob"]
    assert home > neutral


def test_walk_forward_never_trains_on_test_season():
    sched, _ = make_schedule(n_seasons=4)
    feats, _ = build_features(sched)
    preds = walk_forward(feats, [2022, 2023], min_train_season=2020)
    assert set(preds["season"]) == {2022, 2023}
    assert preds["model_prob"].between(0, 1).all()


def test_upcoming_and_team_table():
    sched, teams = make_schedule()
    feats, state = build_features(sched)
    model = fit_model(feats)
    up = upcoming_games(sched, state, model)
    assert len(up) == 1 and up.iloc[0]["pick"] == "A"
    assert up.iloc[0]["line_home_prob"] < 0.5  # spread -7 = away favoured
    tt = team_table(feats, state, 2022)
    assert list(tt.index[:1]) == ["A"] and set(tt.index) == set(teams)
    assert (tt["W"] + tt["L"] + tt["T"]).sum() == 2 * 24


def test_score_models_predict_margin_and_total():
    sched, _ = make_schedule()
    feats, state = build_features(sched)
    r = predict_matchup(state, fit_model(feats), "A", "D", score_models=fit_score_models(feats))
    assert r["margin"] > 5          # A is far stronger and at home
    assert 30 < r["total"] < 60     # fake league averages ~44 points a game
    r2 = predict_matchup(state, fit_model(feats), "D", "A", score_models=fit_score_models(feats))
    assert r2["margin"] < 0


def test_walk_forward_adds_spread_and_total_and_scores_them():
    sched, _ = make_schedule(n_seasons=4)
    sched["spread_line"] = 0.0
    sched["total_line"] = 44.0
    feats, _ = build_features(sched)
    preds = walk_forward(feats, [2022, 2023], min_train_season=2020)
    assert preds[["pred_margin", "pred_total"]].notna().all().all()
    sc = score_spreads(preds)
    assert set(sc.index) == {"This model", "Elo only", "Betting line (reference)"}
    # The model should beat a "pick'em, 44 points" line in a league with clear favourites.
    assert sc.loc["This model", "spread_mae"] < sc.loc["Betting line (reference)", "spread_mae"]


def test_line_comparison_and_disagreement_record():
    preds = pd.DataFrame({
        "home_team": ["H"] * 4, "away_team": ["V"] * 4, "tie": [False] * 4,
        "home_win": [1, 0, 1, 0],
        "model_prob": [0.7, 0.7, 0.4, 0.4],
        "spread_line": [3.0, 3.0, 3.0, 0.0],   # last game is a pick'em: line has no pick
    })
    comp = line_comparison(preds)
    assert comp["line_pick"].tolist() == ["H", "H", "H", ""]
    assert comp["disagree"].tolist() == [False, False, True, False]
    assert comp["model_right"].tolist() == [True, False, False, True]
    assert comp["line_right"].tolist() == [True, False, True, False]
    rec = disagreement_record(comp)
    assert rec.loc["Picked different winners", "games"] == 1
    assert rec.loc["All games with a line", "games"] == 4


def test_playoff_sim_odds_are_consistent():
    sched, _ = make_schedule()
    # Leave the last three weeks of the final season unplayed.
    late = (sched["season"] == 2022) & (sched["week"] >= 10)
    sched.loc[late, ["home_score", "away_score"]] = np.nan
    sched["completed"] = sched["home_score"].notna() & sched["away_score"].notna()
    feats, state = build_features(sched)
    po = simulate_playoffs(sched, state, 2022, n_sims=2000, divisions=FAKE_DIVISIONS, wildcards=1).set_index("team")
    assert po.attrs["games_left"] == 7  # 3 weeks x 2 games + the extra unplayed game
    for col in ("playoff_pct", "division_pct", "top_seed_pct"):
        assert po[col].between(0, 1).all()
    # Exactly 2 division winners, 3 playoff teams and 1 top seed in every simulation.
    assert po["division_pct"].sum() == pytest.approx(2)
    assert po["playoff_pct"].sum() == pytest.approx(3)
    assert po["top_seed_pct"].sum() == pytest.approx(1)
    assert (po["playoff_pct"] >= po["division_pct"]).all()
    assert po.loc["A", "playoff_pct"] > po.loc["D", "playoff_pct"]


def test_playoff_sim_with_no_games_left_is_deterministic():
    sched, _ = make_schedule()
    sched = sched[sched["completed"]]
    feats, state = build_features(sched)
    po = simulate_playoffs(sched, state, 2022, n_sims=100, divisions=FAKE_DIVISIONS, wildcards=1)
    assert po.attrs["games_left"] == 0
    assert set(po["playoff_pct"].unique()) <= {0.0, 1.0}
