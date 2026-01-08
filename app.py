import streamlit as st
import nflreadpy
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# =========================
# Constants
# =========================
ELO_START = 1500
K_FACTOR = 32
HOME_FIELD_ADV = 55

st.set_page_config(
    page_title="NFL Match Predictor",
    layout="centered",
)

# =========================
# Data Loading
# =========================
@st.cache_data
def load_game_data(seasons=range(2025, 2027)):
    games = nflreadpy.load_schedules(seasons).to_pandas()
    return games.dropna(subset=["home_score", "away_score"])


# =========================
# Team Statistics
# =========================
@st.cache_data
def build_team_stats(games):
    home = games[['home_team', 'home_score', 'away_score']].copy()
    away = games[['away_team', 'away_score', 'home_score']].copy()

    home.columns = ['team', 'points_for', 'points_against']
    away.columns = ['team', 'points_for', 'points_against']

    df = pd.concat([home, away])
    df['win'] = (df['points_for'] > df['points_against']).astype(int)

    stats = df.groupby('team').agg(
        avg_points_for=('points_for', 'mean'),
        avg_points_against=('points_against', 'mean'),
        games_played=('points_for', 'count'),
        wins=('win', 'sum')
    )

    stats['win_pct'] = stats['wins'] / stats['games_played'] * 100
    return stats


# =========================
# Training Data + ELO
# =========================
@st.cache_data
def build_training_data(games, team_stats):
    teams = pd.unique(games[['home_team', 'away_team']].values.ravel())
    elo = {team: ELO_START for team in teams}
    rows = []

    def expected_score(r, opp):
        return 1 / (1 + 10 ** ((opp - r) / 400))

    for _, g in games.iterrows():
        home, away = g['home_team'], g['away_team']
        home_score, away_score = g['home_score'], g['away_score']

        home_elo = elo[home] + HOME_FIELD_ADV
        away_elo = elo[away]

        rows.append({
            'pf_diff': team_stats.loc[home, 'avg_points_for']
                       - team_stats.loc[away, 'avg_points_for'],
            'pa_diff': team_stats.loc[home, 'avg_points_against']
                       - team_stats.loc[away, 'avg_points_against'],
            'elo_diff': home_elo - away_elo,
            'label': int(home_score > away_score)
        })

        exp_home = expected_score(home_elo, away_elo)
        home_actual = int(home_score > away_score)

        elo[home] += K_FACTOR * (home_actual - exp_home)
        elo[away] += K_FACTOR * ((1 - home_actual) - (1 - exp_home))

    return pd.DataFrame(rows), elo


# =========================
# Model Training
# =========================
@st.cache_resource
def train_model(train_df):
    X = train_df[['pf_diff', 'pa_diff', 'elo_diff']]
    y = train_df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model, model.score(X_test, y_test)


# =========================
# Feature Builder
# =========================
def build_features(team1, team2):
    return np.array([[
        team_stats.loc[team1, 'avg_points_for']
        - team_stats.loc[team2, 'avg_points_for'],

        team_stats.loc[team1, 'avg_points_against']
        - team_stats.loc[team2, 'avg_points_against'],

        elo[team1] - elo[team2]
    ]])


def predict_match(team1, team2):
    features = build_features(team1, team2)
    prob_home = model.predict_proba(features)[0][1]

    winner = team1 if prob_home > 0.5 else team2
    confidence = prob_home if prob_home > 0.5 else 1 - prob_home

    return winner, confidence, prob_home


# =========================
# Streamlit UI
# =========================
st.title("🏈 NFL Match Predictor")

with st.spinner("Loading NFL data..."):
    games = load_game_data()

    if games.empty:
        st.error("No completed games found. Check season range.")
        st.stop()

    team_stats = build_team_stats(games)
    train_df, elo = build_training_data(games, team_stats)

    if train_df.empty:
        st.error("Training data is empty.")
        st.stop()

    model, accuracy = train_model(train_df)

teams = sorted(team_stats.index.tolist())

col1, col2 = st.columns(2)
with col1:
    team1 = st.selectbox("Home Team", teams)
with col2:
    team2 = st.selectbox("Away Team", teams)

if st.button("Predict Winner"):
    if team1 == team2:
        st.warning("Choose two different teams.")
    else:
        winner, confidence, prob_home = predict_match(team1, team2)
        prob_away = 1 - prob_home

        st.success(f"🏆 Predicted Winner: **{winner}**")
        st.metric(f"{team1} Win Chance", f"{prob_home * 100:.1f}%")
        st.metric(f"{team2} Win Chance", f"{prob_away * 100:.1f}%")

st.subheader("📊 Team Comparison")
comparison = pd.DataFrame({
    team1: team_stats.loc[team1],
    team2: team_stats.loc[team2]
})
st.dataframe(comparison)
