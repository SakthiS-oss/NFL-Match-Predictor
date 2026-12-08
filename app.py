"""NFL Match Predictor: Streamlit front end. Prediction logic lives in model.py."""
from datetime import date

import pandas as pd
import streamlit as st

from model import (
    Config, build_features, fit_model, predict_matchup, prepare_schedule,
    score_predictions, team_table, upcoming_games, walk_forward,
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
    eval_seasons = range(season - EVAL_SEASONS_BACK, season + 1)
    backtest = walk_forward(features, eval_seasons, FIRST_TRAIN_SEASON)
    return features, state, model, backtest


def pct(p: float) -> str:
    return f"{p * 100:.0f}%"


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
    features, state, model, backtest = build_everything(schedule, SEASON)

teams_df = team_table(features, state, SEASON)
teams = sorted(teams_df.index)
last_game = features["gameday"].max()

st.title("🏈 NFL Match Predictor")
st.caption(
    f"Elo ratings + logistic regression, trained on {len(features):,} games since {FIRST_SEASON}. "
    f"Data through {last_game:%b %d, %Y}."
)

tab_match, tab_week, tab_rank, tab_acc = st.tabs(
    ["Matchup", "Upcoming games", "Power rankings", "How accurate is it?"]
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
        r = predict_matchup(state, model, home, away, neutral, SEASON)
        p_home = r["home_win_prob"]
        winner, conf = (home, p_home) if p_home >= 0.5 else (away, 1 - p_home)

        st.subheader(f"🏆 {winner} wins — {pct(conf)} chance")
        st.progress(p_home, text=f"{home} {pct(p_home)}  ·  {away} {pct(1 - p_home)}")

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{home} win chance", pct(p_home))
        m2.metric(f"{away} win chance", pct(1 - p_home))
        fav = home if r["elo_spread"] >= 0 else away
        m3.metric("Elo point spread", f"{fav} −{abs(r['elo_spread']):.1f}",
                  help="Roughly how many points better the favourite is, from Elo alone.")

        if conf < 0.55:
            st.info("This one is close to a coin flip.")

        st.markdown("#### Team comparison")
        cols = {"rank": "Elo rank", "elo": "Elo rating", "record": f"{SEASON} record",
                "point_diff": "Point diff", "form_points_for": "Recent pts scored / game",
                "form_points_against": "Recent pts allowed / game"}
        comp = teams_df.loc[[home, away], list(cols)].rename(columns=cols).T
        comp.columns = [f"{home} (home)" if not neutral else home, away]
        st.dataframe(comp.style.format(lambda v: f"{v:.1f}" if isinstance(v, float) else v),
                     use_container_width=True)

# =========================
# Upcoming games
# =========================
with tab_week:
    up = upcoming_games(schedule, state, model)
    if up.empty:
        st.info("No upcoming games on the schedule.")
    else:
        wk = up.attrs["week"]
        label = f"Week {wk}" if str(wk).isdigit() else str(wk)
        st.subheader(f"{up.attrs['season']} {label} predictions")
        show = up.assign(
            matchup=up["away_team"] + " @ " + up["home_team"],
            home_win_prob=up["home_win_prob"] * 100,
            confidence=up["confidence"] * 100,
            line_home_prob=up["line_home_prob"] * 100,
        )[["gameday", "matchup", "pick", "confidence", "home_win_prob", "line_home_prob"]]
        st.dataframe(
            show, hide_index=True, use_container_width=True,
            column_config={
                "gameday": st.column_config.DateColumn("Date", format="ddd MMM D"),
                "matchup": "Game",
                "pick": "Pick",
                "confidence": st.column_config.ProgressColumn("Confidence", format="%.0f%%", min_value=50, max_value=100),
                "home_win_prob": st.column_config.NumberColumn("Home win %", format="%.0f%%"),
                "line_home_prob": st.column_config.NumberColumn("Betting line home win %", format="%.0f%%",
                                                                help="Implied by the point spread, for comparison."),
            },
        )

# =========================
# Power rankings
# =========================
with tab_rank:
    st.subheader(f"Elo power rankings — {SEASON}")
    st.dataframe(
        teams_df[["rank", "elo", "record", "point_diff", "form_points_for", "form_points_against", "elo_trend"]],
        use_container_width=True, height=36 * 33,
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
            scores, use_container_width=True,
            column_config={
                "games": st.column_config.NumberColumn("Games", format="%d"),
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.1f%%"),
                "brier": st.column_config.NumberColumn("Brier score", format="%.3f",
                                                       help="Error of the probabilities; lower is better. 0.25 = coin flip."),
                "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f", help="Lower is better."),
            },
        )
        bt = backtest[~backtest["tie"]]
        by_season = bt.groupby("season").apply(
            lambda d: ((d["model_prob"] > 0.5) == d["home_win"]).mean() * 100
        ).rename("Accuracy %")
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
                     use_container_width=True)
    st.caption("For fun and learning only. Not betting advice.")
