# 🏈 NFL Match Predictor

An interactive NFL game predictor built with Python, scikit-learn and Streamlit. It combines a
FiveThirtyEight-style **Elo rating system** with a **logistic regression** model trained on
every game since 2002, and reports how accurate it really is on games it has never seen.

## What the app does

| Tab | What you get |
| --- | --- |
| **Matchup** | Pick any home and away team (or a neutral site) and get each side's win probability, a predicted point spread and total, and a side-by-side team comparison. |
| **Upcoming games** | Predictions for the next week on the schedule (winner, spread and total), with the betting line alongside for comparison. |
| **Power rankings** | All 32 teams ranked by Elo, with record, point differential, recent scoring form and a sparkline of each team's rating this season. |
| **Playoff odds** | Each team's chance to make the playoffs, win its division and earn the #1 seed, from 10,000 Monte Carlo simulations of the rest of the season. |
| **Model vs betting line** | This week's games where the model and the betting line disagree most, plus the back-tested record of how those disagreements turned out. |
| **How accurate is it?** | Back-tested accuracy, Brier score and log loss versus simple baselines, spread and total error, accuracy by season, and a calibration table. |

## How it works

### Data
Schedules and scores come from [nflverse](https://github.com/nflverse) via `nflreadpy` (with a
direct CSV fallback). Relocated franchises are merged (OAK→LV, SD→LAC, STL→LA) so each team has
one continuous history. Data is cached for 6 hours, so new results show up automatically.

### Elo ratings
Games are processed in kickoff order. Each team starts at 1500 and after every game:

- **Expected result:** `E = 1 / (1 + 10^(-(Rhome + HFA - Raway) / 400))`
- **Home-field advantage:** +48 Elo (0 at neutral sites)
- **K-factor:** 20, scaled by a **margin-of-victory multiplier**, so a 30-point win counts for more than a 1-point win, but a heavy favourite's blowout counts for less
- **Ties** score 0.5 for each team
- **Offseason:** every rating is pulled one third of the way back to 1500

### Model features
For each game, using only what was known **before kickoff**:

| Feature | Meaning |
| --- | --- |
| `elo_diff` | Home Elo + home-field advantage − away Elo |
| `form_pf_diff` | Difference in recent points scored (exponentially weighted) |
| `form_pa_diff` | Difference in recent points allowed |
| `rest_diff` | Difference in days of rest (capped at ±7) |

The features are standardized and fed to a logistic regression that outputs the home team's win probability.

### Honest evaluation
Each test season is predicted by a model trained **only on earlier seasons**, so nothing about
the outcome leaks into the inputs. Results on 2020 through week 13 of 2026 (1,880 games):

| | Accuracy | Brier score ↓ |
| --- | --- | --- |
| **This model** | **63.8%** | **0.221** |
| Elo only | 63.7% | 0.222 |
| Always pick the home team | 53.8% | – |
| Betting line (reference) | 66.7% | 0.211 |

For context, about 63–67% is the realistic ceiling for pre-game NFL picks. Even the betting
markets miss one game in three.

## Run it locally

```bash
git clone https://github.com/SakthiS-oss/NFL-Match-Predictor.git
cd NFL-Match-Predictor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To run the tests, install the dev requirements and run `pytest`:

```bash
pip install -r requirements-dev.txt
pytest
```

## Project layout

```
app.py            Streamlit interface
model.py          Data prep, Elo, features, model, evaluation (no Streamlit, so it's testable)
tests/            Unit tests, including checks that features never use future games
requirements.txt
```

## Ideas for next steps

- Add quarterback changes or injuries (the biggest thing Elo misses)
- Use play-by-play efficiency (EPA per play) instead of points for the form features
- Apply the NFL's full tiebreaker rules in the playoff simulation

## Tech stack
Python · pandas · NumPy · scikit-learn · Streamlit · nflreadpy

## ⚠️ Disclaimer
For educational and analytical purposes only. Not betting advice.
