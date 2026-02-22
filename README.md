🏈 NFL Match Predictor (ELO + Machine Learning)

An interactive NFL game prediction application built with Python, scikit-learn, and Streamlit.
This project uses historical NFL data, statistical feature engineering, and a custom ELO rating system to predict game outcomes and win probabilities.

📌 Project Overview

This application predicts the winner of an NFL matchup based on:

Average points scored

Average points allowed

ELO rating differential

Home-field advantage

Logistic regression classification

Users can select two teams and instantly receive:

🏆 Predicted winner

📊 Win probability for each team

📈 Team statistical comparison

🔢 ELO-based strength comparison

The goal of this project was to combine sports analytics, machine learning, and interactive deployment into a complete end-to-end data science application.

🧠 Model & Methodology
1️⃣ Data Source

Historical NFL schedules and scores are loaded using:

nflreadpy

Completed games are filtered and transformed into team-level features.

2️⃣ Feature Engineering

For each matchup, the model uses:

Points For Differential

Points Against Differential

ELO Rating Differential

Home-Field Advantage Boost

ELO ratings are computed sequentially using:

𝐸
𝑥
𝑝
𝑒
𝑐
𝑡
𝑒
𝑑
𝑆
𝑐
𝑜
𝑟
𝑒
=
1
1
+
10
(
𝑂
𝑝
𝑝
𝑅
𝑎
𝑡
𝑖
𝑛
𝑔
−
𝑅
𝑎
𝑡
𝑖
𝑛
𝑔
)
/
400
ExpectedScore=
1+10
(OppRating−Rating)/400
1
	​


Initial rating: 1500

K-factor: 32

Home-field advantage: +55 Elo

ELO is updated after every game to reflect team strength dynamically.

3️⃣ Machine Learning Model

The project uses:

Logistic Regression (scikit-learn)

Train/test split (80/20)

Model accuracy evaluation

The model outputs a win probability for the selected home team.

🚀 How to Run Locally
1️⃣ Clone the repository
git clone https://github.com/yourusername/nfl-match-predictor.git
cd nfl-match-predictor
2️⃣ Create a virtual environment
python -m venv venv

Activate:

Windows:

venv\Scripts\activate

Mac/Linux:

source venv/bin/activate
3️⃣ Install dependencies
pip install -r requirements.txt

If no requirements file:

pip install streamlit nflreadpy pandas numpy scikit-learn
4️⃣ Run the app
streamlit run app.py
📊 Example Output

After selecting two teams, the app displays:

Predicted Winner

Home Team Win Probability (%)

Away Team Win Probability (%)

Statistical comparison table

Model accuracy metric

🛠 Tech Stack

Python

pandas

NumPy

scikit-learn

Streamlit

nflreadpy

📈 Key Skills Demonstrated

Feature engineering from real-world data

Implementation of ELO rating system

Logistic regression classification

Model evaluation & validation

Interactive web app deployment

Performance optimization using caching

End-to-end ML workflow

⚠️ Disclaimer

This model is for educational and analytical purposes only.
Predictions are based on historical data and do not guarantee future outcomes.
