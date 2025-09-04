⚽ La Liga Match Outcome Prediction

This project predicts the outcome of Spanish La Liga football matches (Home Win, Draw, or Away Win) using historical data, engineered features (Elo ratings, team form, head-to-head records, cumulative points, rolling stats), and an XGBoost classifier.

📌 Features

Elo Ratings – Dynamic team strength based on past results.

Rolling Statistics – Average goals, points, shots, cards, etc. over last n matches.

Head-to-Head Records – Historical performance between two teams.

Cumulative Points – League progression before each match.

Chronological Train/Test Split – Prevents data leakage by training on past seasons and testing on future matches.

🛠️ Tech Stack

Python 3.9+

Pandas, NumPy – Data processing

scikit-learn – Preprocessing, metrics

XGBoost – Gradient boosting classifier

📂 Dataset

The model uses multiple seasons of La Liga match data (CSV files). Example included files:

dataset/
├── season-2425.csv
├── season-2324.csv
├── season-2223.csv
...
├── season-1516.csv

🚀 How to Run

Clone the repo:

git clone https://github.com/JayMistry0612/laliga-prediction.git
cd laliga-prediction


Install dependencies (from the requirements section below):

pip install -r requirements.txt

Run the script: python predict.py

Enter teams when prompted:
Example:

Enter Home Team: Real Madrid
Enter Away Team: Barcelona

Prediction for Real Madrid vs Barcelona: HomeWin
Probabilities (HomeWin, Draw, AwayWin): [58.2 19.3 22.5]

Accuracy: ~48%

Confusion Matrix:

[[259  22  55]   # Home Wins
 [124  16  64]   # Draws
 [110  20  90]]  # Away Wins


Classification Report:

Home Wins: Precision 0.53, Recall 0.77

Draws: Precision 0.28, Recall 0.08

Away Wins: Precision 0.43, Recall 0.41