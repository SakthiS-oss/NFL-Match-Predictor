"""NFL Match Predictor: Streamlit front end. Prediction logic lives in model.py."""
from datetime import date

import pandas as pd
import streamlit as st

from model import (
    Config, build_features, disagreement_record, fit_model, fit_score_models, line_comparison,
    predict_matchup, prepare_schedule, score_predictions, score_spreads, simulate_playoffs,
    team_table, upcoming_games, walk_forward,
)

FIRST_SEASON = 2002          # first season with today's 32 teams
FIRST_TRAIN_SEASON = 2005    # earlier seasons only warm up the Elo ratings
EVAL_SEASONS_BACK = 6        # how many past seasons to report accuracy on
SCHEDULE_CSV = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"

st.set_page_config(page_title="NFL Match Predictor", page_icon="🏈", layout="wide")


# =========================
# Data + model (cached)
# =========================
def current_season() -> int:
    try:
        import nflreadpy
        return int(nflreadpy.get_current_season())
    except Exception:
        today = date.today()
        return today.year if today.month >= 9 else today.year - 1


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_schedule(last_season: int) -> pd.DataFrame:
    seasons = list(range(FIRST_SEASON, last_season + 1))
    try:
        import nflreadpy
        raw = nflreadpy.load_schedules(seasons).to_pandas()
    except Exception:
        # Same nflverse file nflreadpy reads, fetched directly.
        raw = pd.read_csv(SCHEDULE_CSV)
        raw = raw[raw["season"].isin(seasons)]
    return prepare_schedule(raw)


@st.cache_resource(show_spinner=False)
def build_everything(schedule: pd.DataFrame, season: int):
    features, state = build_features(schedule, Config())
    train = features[features["season"] >= FIRST_TRAIN_SEASON]
    model = fit_model(train)
    score_models = fit_score_models(train)
    eval_seasons = range(season - EVAL_SEASONS_BACK, season + 1)
    backtest = walk_forward(features, eval_seasons, FIRST_TRAIN_SEASON)
    playoffs = simulate_playoffs(schedule, state, season)
    return features, state, model, score_models, backtest, playoffs


def pct(p: float) -> str:
    return f"{p * 100:.0f}%"


def margin_text(margin: float, home: str, away: str) -> str:
    """'KC by 3.5' from a home margin (+ = home favoured)."""
    if abs(margin) < 0.05:
        return "Even"
    return f"{home if margin > 0 else away} by {abs(margin):.1f}"


# =========================
# Load
# =========================
SEASON = current_season()
with st.spinner("Loading NFL schedules and building ratings…"):
    try:
        schedule = load_schedule(SEASON)
    except Exception as e:  # network or data source problem
        st.error(f"Couldn't load NFL data: {e}")
        st.stop()
    if not schedule["completed"].any():
        st.error("No completed games found.")
        st.stop()
    features, state, model, score_models, backtest, playoffs = build_everything(schedule, SEASON)

teams_df = team_table(features, state, SEASON)
teams = sorted(teams_df.index)
last_game = features["gameday"].max()

st.title("🏈 NFL Match Predictor")
st.caption(
    f"Elo ratings + logistic regression, trained on {len(features):,} games since {FIRST_SEASON}. "
    f"Data through {last_game:%b %d, %Y}."
)

tab_match, tab_week, tab_rank, tab_playoff, tab_line, tab_acc = st.tabs(
    ["Matchup", "Upcoming games", "Power rankings", "Playoff odds", "Model vs betting line",
     "How accurate is it?"]
)

# =========================
# Matchup
# =========================
with tab_match:
    c1, c2, c3 = st.columns([2, 2, 1])
    home = c1.selectbox("Home team", teams, index=teams.index("KC") if "KC" in teams else 0)
    away_default = teams.index("BUF") if "BUF" in teams else 1
    away = c2.selectbox("Away team", teams, index=away_default)
    c3.write("")
    neutral = c3.checkbox("Neutral site", help="No home-field advantage (e.g. Super Bowl, international games).")

    if home == away:
        st.warning("Pick two different teams.")
    else:
        r = predict_matchup(state, model, home, away, neutral, SEASON, score_models)
        p_home = r["home_win_prob"]
        winner, conf = (home, p_home) if p_home >= 0.5 else (away, 1 - p_home)

        st.subheader(f"🏆 {winner} wins — {pct(conf)} chance")
        st.progress(p_home, text=f"{home} {pct(p_home)}  ·  {away} {pct(1 - p_home)}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{home} win chance", pct(p_home))
        m2.metric(f"{away} win chance", pct(1 - p_home))
        m3.metric("Predicted spread", margin_text(r["margin"], home, away),
                  help=f"Expected winning margin from a regression on the same features. "
                       f"Elo alone says {margin_text(r['elo_spread'], home, away)}.")
        m4.metric("Predicted total", f"{r['total']:.1f} pts",
                  help="Expected combined points, from both teams' recent scoring and defence.")

        if conf < 0.55:
            st.info("This one is close to a coin flip.")

        st.markdown("#### Team comparison")
        cols = {"rank": "Elo rank", "elo": "Elo rating", "record": f"{SEASON} record",
                "point_diff": "Point diff", "form_points_for": "Recent pts scored / game",
                "form_points_against": "Recent pts allowed / game"}
        comp = teams_df.loc[[home, away], list(cols)].rename(columns=cols).T
        comp.columns = [f"{home} (home)" if not neutral else home, away]
        st.dataframe(comp.style.format(lambda v: f"{v:.1f}" if isinstance(v, float) else v),
                     width="stretch")

# =========================
# Upcoming games
# =========================
with tab_week:
    up = upcoming_games(schedule, state, model, score_models)
    if up.empty:
        st.info("No upcoming games on the schedule.")
    else:
        wk = up.attrs["week"]
        label = f"Week {wk}" if str(wk).isdigit() else str(wk)
        st.subheader(f"{up.attrs['season']} {label} predictions")
        spread_txt = lambda col: [  # noqa: E731
            "–" if pd.isna(m) else margin_text(m, h, a)
            for m, h, a in zip(up[col], up["home_team"], up["away_team"])
        ]
        show = up.assign(
            matchup=up["away_team"] + " @ " + up["home_team"],
            home_win_prob=up["home_win_prob"] * 100,
            confidence=up["confidence"] * 100,
            line_home_prob=up["line_home_prob"] * 100,
            model_spread=spread_txt("pred_margin"),
            line_spread=spread_txt("spread_line"),
        )[["gameday", "matchup", "pick", "confidence", "home_win_prob", "line_home_prob",
           "model_spread", "line_spread", "pred_total", "total_line"]]
        st.dataframe(
            show, hide_index=True, width="stretch",
            column_config={
                "gameday": st.column_config.DateColumn("Date", format="ddd MMM D"),
                "matchup": "Game",
                "pick": "Pick",
                "confidence": st.column_config.ProgressColumn("Confidence", format="%.0f%%", min_value=50, max_value=100),
                "home_win_prob": st.column_config.NumberColumn("Home win %", format="%.0f%%"),
                "line_home_prob": st.column_config.NumberColumn("Betting line home win %", format="%.0f%%",
                                                                help="Implied by the point spread, for comparison."),
                "model_spread": "Model spread",
                "line_spread": "Betting spread",
                "pred_total": st.column_config.NumberColumn("Model total", format="%.1f"),
                "total_line": st.column_config.NumberColumn("Betting total", format="%.1f"),
            },
        )

# =========================
# Power rankings
# =========================
with tab_rank:
    st.subheader(f"Elo power rankings — {SEASON}")
    st.dataframe(
        teams_df[["rank", "elo", "record", "point_diff", "form_points_for", "form_points_against", "elo_trend"]],
        width="stretch", height=36 * 33,
        column_config={
            "rank": "Rank",
            "elo": st.column_config.NumberColumn("Elo", format="%.0f"),
            "record": "Record",
            "point_diff": "Point diff",
            "form_points_for": st.column_config.NumberColumn("Recent pts scored", format="%.1f"),
            "form_points_against": st.column_config.NumberColumn("Recent pts allowed", format="%.1f"),
            "elo_trend": st.column_config.LineChartColumn(f"Elo this season"),
        },
    )
    st.caption("1500 is average. Ratings carry over between seasons, pulled one third of the way back to average.")

# =========================
# Playoff odds
# =========================
with tab_playoff:
    st.subheader(f"{SEASON} playoff odds")
    n_left, n_sims = playoffs.attrs["games_left"], playoffs.attrs["n_sims"]
    if n_left == 0:
        st.info("The regular season is over, so these are the final standings.")
    else:
        st.caption(
            f"The {n_left} remaining regular-season games were played out {n_sims:,} times, "
            "each decided by the teams' Elo win probability. Seven teams per conference make it: "
            "four division winners and three wild cards. The top seed gets the only bye. "
            "Ties in the standings are broken by point differential, a simplification of the NFL's real rules."
        )
    pct_col = lambda label, help_=None: st.column_config.ProgressColumn(  # noqa: E731
        label, format="%.0f%%", min_value=0, max_value=100, help=help_)
    for conf_name, conf_df in playoffs.groupby("conference"):
        st.markdown(f"#### {conf_name}")
        view = conf_df.assign(**{c: conf_df[c] * 100 for c in ("playoff_pct", "division_pct", "top_seed_pct")})
        st.dataframe(
            view[["team", "division", "record", "elo", "proj_wins", "playoff_pct", "division_pct", "top_seed_pct"]],
            hide_index=True, width="stretch",
            column_config={
                "team": "Team", "division": "Division", "record": "Record",
                "elo": st.column_config.NumberColumn("Elo", format="%.0f"),
                "proj_wins": st.column_config.NumberColumn("Projected wins", format="%.1f",
                                                           help="Average final wins (ties count as half)."),
                "playoff_pct": pct_col("Make playoffs"),
                "division_pct": pct_col("Win division"),
                "top_seed_pct": pct_col("#1 seed (bye)"),
            },
        )

# =========================
# Model vs betting line
# =========================
with tab_line:
    st.subheader("Where the model and the betting line disagree")
    st.write(
        "The betting line is the toughest benchmark there is. These tables show where the model's "
        "win probability differs most from the one implied by the point spread, and how those "
        "disagreements turned out in past games."
    )
    if not up.empty and up["line_home_prob"].notna().any():
        st.markdown("#### This week's biggest disagreements")
        wk_line = up.dropna(subset=["line_home_prob"]).assign(
            matchup=lambda d: d["away_team"] + " @ " + d["home_team"],
            model=lambda d: d["home_win_prob"] * 100,
            line=lambda d: d["line_home_prob"] * 100,
            gap=lambda d: (d["home_win_prob"] - d["line_home_prob"]) * 100,
            model_side=lambda d: [h if g > 0 else a for h, a, g in
                                  zip(d["home_team"], d["away_team"], d["home_win_prob"] - d["line_home_prob"])],
        )
        wk_line = wk_line.reindex(wk_line["gap"].abs().sort_values(ascending=False).index)
        st.dataframe(
            wk_line[["gameday", "matchup", "model", "line", "gap", "model_side"]],
            hide_index=True, width="stretch",
            column_config={
                "gameday": st.column_config.DateColumn("Date", format="ddd MMM D"),
                "matchup": "Game",
                "model": st.column_config.NumberColumn("Model home win %", format="%.0f%%"),
                "line": st.column_config.NumberColumn("Line home win %", format="%.0f%%"),
                "gap": st.column_config.NumberColumn("Gap (pts)", format="%+.0f",
                                                     help="Model minus line, in percentage points."),
                "model_side": st.column_config.TextColumn("Model likes",
                                                          help="The team the model rates higher than the line does."),
            },
        )

    comp = line_comparison(backtest) if not backtest.empty else pd.DataFrame()
    if comp.empty:
        st.info("No back-tested games with betting lines yet.")
    else:
        st.markdown("#### Track record")
        st.caption(
            f"{len(comp):,} back-tested games since {int(comp['season'].min())}. The model never saw these games "
            "when it was trained. Brier score: lower is better."
        )
        rec = disagreement_record(comp)
        rec[["model_accuracy", "line_accuracy"]] *= 100
        st.dataframe(
            rec, width="stretch",
            column_config={
                "games": st.column_config.NumberColumn("Games", format="%d"),
                "model_accuracy": st.column_config.NumberColumn("Model right", format="%.1f%%"),
                "line_accuracy": st.column_config.NumberColumn("Line right", format="%.1f%%"),
                "model_brier": st.column_config.NumberColumn("Model Brier", format="%.3f"),
                "line_brier": st.column_config.NumberColumn("Line Brier", format="%.3f"),
            },
        )

        st.markdown("#### Biggest past disagreements")
        top = comp.reindex(comp["edge"].abs().sort_values(ascending=False).index).head(25)
        top = top.assign(
            matchup=top["away_team"] + " @ " + top["home_team"],
            score=top["away_score"].astype(int).astype(str) + "–" + top["home_score"].astype(int).astype(str),
            model=top["model_prob"] * 100,
            line=top["line_prob"] * 100,
            who_right=[("Both" if m and l else "Model" if m else "Line" if l else "Neither")
                       for m, l in zip(top["model_right"], top["line_right"])],
        )
        st.dataframe(
            top[["season", "week", "matchup", "score", "model", "line", "who_right"]],
            hide_index=True, width="stretch",
            column_config={
                "season": st.column_config.NumberColumn("Season", format="%d"),
                "week": "Week", "matchup": "Game", "score": "Final (away–home)",
                "model": st.column_config.NumberColumn("Model home win %", format="%.0f%%"),
                "line": st.column_config.NumberColumn("Line home win %", format="%.0f%%"),
                "who_right": "Who picked the winner",
            },
        )
    st.caption("For fun and learning only. Not betting advice.")

# =========================
# Accuracy
# =========================
with tab_acc:
    st.subheader("Tested on games it never saw")
    st.write(
        "Each season below was predicted by a model trained **only on earlier seasons**, "
        "using only information available before each kickoff, which is how it is used for real."
    )
    if backtest.empty:
        st.info("Not enough seasons to back-test.")
    else:
        scores = score_predictions(backtest)
        scores["accuracy"] *= 100
        st.dataframe(
            scores, width="stretch",
            column_config={
                "games": st.column_config.NumberColumn("Games", format="%d"),
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.1f%%"),
                "brier": st.column_config.NumberColumn("Brier score", format="%.3f",
                                                       help="Error of the probabilities; lower is better. 0.25 = coin flip."),
                "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f", help="Lower is better."),
            },
        )
        spreads = score_spreads(backtest)
        if not spreads.empty:
            st.markdown("#### Spread and total")
            st.caption("Average miss in points on the final margin and the combined score. Lower is better.")
            st.dataframe(
                spreads, width="stretch",
                column_config={
                    "games": st.column_config.NumberColumn("Games", format="%d"),
                    "spread_mae": st.column_config.NumberColumn("Spread miss (pts)", format="%.2f"),
                    "total_mae": st.column_config.NumberColumn("Total miss (pts)", format="%.2f"),
                },
            )

        bt = backtest[~backtest["tie"]]
        correct = ((bt["model_prob"] > 0.5) == bt["home_win"]) * 100
        by_season = correct.groupby(bt["season"]).mean().rename("Accuracy %")
        st.bar_chart(by_season, y_label="Accuracy %", x_label="Season")

        # Calibration: when the model says 70%, does that team win ~70% of the time?
        bins = pd.cut(bt["model_prob"], [0, .2, .3, .4, .5, .6, .7, .8, 1])
        calib = bt.groupby(bins, observed=True).agg(predicted=("model_prob", "mean"),
                                                    actual=("home_win", "mean"),
                                                    games=("home_win", "size"))
        calib.index = calib.index.astype(str)
        st.markdown("#### Calibration")
        st.caption("Predicted vs actual home-win rate. Close numbers mean the percentages can be trusted.")
        st.dataframe((calib[["predicted", "actual"]] * 100).round(1).join(calib["games"]),
                     width="stretch")
    st.caption("For fun and learning only. Not betting advice.")
