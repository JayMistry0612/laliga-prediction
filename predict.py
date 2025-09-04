import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

# -----------------------------
# 1️⃣ Helper Functions
# -----------------------------

# Compute Elo ratings safely
def compute_elo(df, k=30, start_rating=1500):
    df = df.sort_values("Date").reset_index(drop=True)
    elo_ratings = {}
    df["HomeElo"] = 0.0
    df["AwayElo"] = 0.0
    for i, row in df.iterrows():
        home, away, result = row["HomeTeam"], row["AwayTeam"], row["FTR"]
        elo_ratings.setdefault(home, start_rating)
        elo_ratings.setdefault(away, start_rating)
        R_home, R_away = float(elo_ratings[home]), float(elo_ratings[away])
        df.at[i, "HomeElo"] = R_home
        df.at[i, "AwayElo"] = R_away
        E_home = 1 / (1 + 10 ** ((R_away - R_home) / 400))
        if result == "H":
            S_home, S_away = 1, 0
        elif result == "A":
            S_home, S_away = 0, 1
        else:
            S_home, S_away = 0.5, 0.5
        elo_ratings[home] = R_home + k * (S_home - E_home)
        elo_ratings[away] = R_away + k * (S_away - (1 - E_home))
    df["EloDiff"] = df["HomeElo"] - df["AwayElo"]
    return df

# Rolling form features over last n matches
def add_rolling_features(df, n=5):
    df = df.sort_values("Date").reset_index(drop=True)
    
    df["HomePoints"] = df["FTR"].map({"H":3,"D":1,"A":0})
    df["AwayPoints"] = df["FTR"].map({"H":0,"D":1,"A":3})

    home_stats = df[["Date","HomeTeam","FTHG","FTAG","HomePoints","HS","HST","HC","HY","HR"]].copy()
    away_stats = df[["Date","AwayTeam","FTAG","FTHG","AwayPoints","AS","AST","AC","AY","AR"]].copy()

    home_stats.columns = ["Date","Team","GoalsFor","GoalsAgainst","Points","Shots","ShotsTarget","Corners","Yellows","Reds"]
    away_stats.columns = ["Date","Team","GoalsFor","GoalsAgainst","Points","Shots","ShotsTarget","Corners","Yellows","Reds"]

    team_stats = pd.concat([home_stats, away_stats]).sort_values(["Team","Date"])
    rolling_features = ["GoalsFor","GoalsAgainst","Points","Shots","ShotsTarget","Corners","Yellows","Reds"]

    for feat in rolling_features:
        # Shift 1 to prevent leakage
        team_stats[f"{feat}_roll"] = team_stats.groupby("Team")[feat].shift().rolling(n, min_periods=1).mean()

    # Merge back
    df = df.merge(team_stats.add_prefix("Home_"),
                  left_on=["Date","HomeTeam"],
                  right_on=["Home_Date","Home_Team"], how="left")
    df = df.merge(team_stats.add_prefix("Away_"),
                  left_on=["Date","AwayTeam"],
                  right_on=["Away_Date","Away_Team"], how="left")
    df.drop(columns=["Home_Date","Home_Team","Away_Date","Away_Team"], inplace=True)
    return df

# Head-to-head features (last n matches between two teams)
def add_h2h(df, n=5):
    df = df.sort_values("Date").reset_index(drop=True)
    df["H2H_HomeWins"] = 0
    df["H2H_AwayWins"] = 0
    df["H2H_Draws"] = 0
    match_history = {}

    for i, row in df.iterrows():
        home, away, result = row["HomeTeam"], row["AwayTeam"], row["FTR"]
        key = tuple(sorted([home, away]))
        history = match_history.get(key, [])

        # Count last n matches
        h_wins = sum(1 for r in history[-n:] if r=="H" and row["HomeTeam"]==home)
        a_wins = sum(1 for r in history[-n:] if r=="A" and row["AwayTeam"]==away)
        draws = sum(1 for r in history[-n:] if r=="D")

        df.at[i,"H2H_HomeWins"] = h_wins
        df.at[i,"H2H_AwayWins"] = a_wins
        df.at[i,"H2H_Draws"] = draws

        history.append(result)
        match_history[key] = history
    return df

# Cumulative points before match
def add_cumulative_points(df):
    df = df.sort_values("Date").reset_index(drop=True)
    points = {}
    df["HomeCumPoints"] = 0
    df["AwayCumPoints"] = 0
    for i, row in df.iterrows():
        home, away, result = row["HomeTeam"], row["AwayTeam"], row["FTR"]
        points.setdefault(home,0)
        points.setdefault(away,0)
        df.at[i,"HomeCumPoints"] = points[home]
        df.at[i,"AwayCumPoints"] = points[away]
        if result=="H": points[home]+=3
        elif result=="A": points[away]+=3
        else: points[home]+=1; points[away]+=1
    df["PointsDiff"] = df["HomeCumPoints"] - df["AwayCumPoints"]
    return df

# Build all features safely
def build_features(df):
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = compute_elo(df)
    df = add_rolling_features(df)
    df = add_h2h(df)
    df = add_cumulative_points(df)
    df["Target"] = df["FTR"].map({"H":0,"D":1,"A":2})
    return df

# -----------------------------
# 2️⃣ Train Model
# -----------------------------
def train_model(df):
    df_feat = build_features(df)

    # Chronological train/test split
    split_idx = int(len(df_feat)*0.8)
    df_train = df_feat.iloc[:split_idx].copy()
    df_test = df_feat.iloc[split_idx:].copy()

    # Encode teams
    le_team = LabelEncoder()
    le_team.fit(pd.concat([df_train["HomeTeam"], df_train["AwayTeam"]]))

    for col in ["HomeTeam","AwayTeam"]:
        df_train[col+"_enc"] = le_team.transform(df_train[col])
        df_test[col+"_enc"] = le_team.transform(df_test[col])

    features = [
        "HomeTeam_enc","AwayTeam_enc","HomeElo","AwayElo","EloDiff",
        "HomeCumPoints","AwayCumPoints","PointsDiff",
        "H2H_HomeWins","H2H_AwayWins","H2H_Draws"
    ]

    # Add rolling stats
    roll_cols = [c for c in df_feat.columns if "_roll" in c]
    features += roll_cols

    X_train, y_train = df_train[features], df_train["Target"]
    X_test, y_test = df_test[features], df_test["Target"]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred,
          target_names=["HomeWin","Draw","AwayWin"]))
    print("Test Accuracy:", accuracy_score(y_test, y_pred))

    return model, le_team, df_feat, features

# -----------------------------
# 3️⃣ Predict new match
# -----------------------------
def predict_match(model, df_feat, home_team, away_team, le_team, features):
    X_new = pd.Series(0.0, index=features)

    # Encode teams
    X_new["HomeTeam_enc"] = le_team.transform([home_team])[0]
    X_new["AwayTeam_enc"] = le_team.transform([away_team])[0]

    # Last known points, Elo, H2H, rolling
    for col in ["HomeElo","AwayElo","EloDiff","HomeCumPoints","AwayCumPoints","PointsDiff",
                "H2H_HomeWins","H2H_AwayWins","H2H_Draws"]:
        try:
            X_new[col] = df_feat[df_feat["HomeTeam"]==home_team][col].iloc[-1]
        except:
            X_new[col] = 0
        try:
            X_new[col] = df_feat[df_feat["AwayTeam"]==away_team][col].iloc[-1]
        except:
            X_new[col] = X_new[col]

    # Rolling stats
    roll_cols = [c for c in df_feat.columns if "_roll" in c]
    for col in roll_cols:
        try:
            if "Home" in col:
                X_new[col] = df_feat[df_feat["HomeTeam"]==home_team][col].iloc[-1]
            else:
                X_new[col] = df_feat[df_feat["AwayTeam"]==away_team][col].iloc[-1]
        except:
            X_new[col] = 0

    # Predict
    pred = model.predict([X_new])[0]
    proba = model.predict_proba([X_new])[0]
    target_map = {0:"HomeWin",1:"Draw",2:"AwayWin"}
    print(f"\nPrediction for {home_team} vs {away_team}: {target_map[pred]}")
    print("Probabilities (HomeWin, Draw, AwayWin):", proba*100)

# -----------------------------
# 4️⃣ Run everything
# -----------------------------
if __name__ == "__main__":
    seasons = ["season-2425.csv","season-2324.csv","season-2223.csv","season-2122.csv",
               "season-2021.csv","season-1920.csv","season-1819.csv","season-1718.csv",
               "season-1617.csv","season-1516.csv"]

    df_list = [pd.read_csv(f"dataset/{s}") for s in seasons]
    df = pd.concat(df_list, ignore_index=True).sort_values("Date").reset_index(drop=True)

    model, le_team, df_feat, features = train_model(df)

    home_team = input("Enter Home Team: ")
    away_team = input("Enter Away Team: ")
    predict_match(model, df_feat, home_team, away_team, le_team, features)
