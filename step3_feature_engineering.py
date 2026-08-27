"""
Step 3: Feature engineering
Builds pre-match features per team (rolling form, rest days, head-to-head).
All features use only information available strictly before each match.
"""

import pandas as pd
import numpy as np

matches = pd.read_csv("data/processed/combined_matches.csv")
matches["Date"] = pd.to_datetime(matches["Date"], errors="coerce")
matches = matches.sort_values("Date", kind="mergesort").reset_index(drop=True)
matches["MatchID"] = matches.index

print(f"Loaded {len(matches)} matches from {matches['Date'].min()} to {matches['Date'].max()}")
assert matches["Date"].isna().sum() == 0, "Found unparsed dates -- stop and investigate before continuing"

# Reshape to one row per team-appearance so rolling stats can be computed per team
home_rows = matches[["MatchID", "Date", "HomeTeam", "FTHG", "FTAG", "FTR"]].copy()
home_rows.columns = ["MatchID", "Date", "Team", "GoalsFor", "GoalsAgainst", "FTR"]
home_rows["IsHome"] = 1
home_rows["Points"] = home_rows["FTR"].map({"H": 3, "D": 1, "A": 0})

away_rows = matches[["MatchID", "Date", "AwayTeam", "FTAG", "FTHG", "FTR"]].copy()
away_rows.columns = ["MatchID", "Date", "Team", "GoalsFor", "GoalsAgainst", "FTR"]
away_rows["IsHome"] = 0
away_rows["Points"] = away_rows["FTR"].map({"A": 3, "D": 1, "H": 0})

team_matches = pd.concat([home_rows, away_rows], ignore_index=True)
team_matches = team_matches.sort_values(["Team", "Date"]).reset_index(drop=True)

ROLLING_WINDOW = 5

def add_rolling_features(group):
    group = group.sort_values("Date")
    # shift(1) excludes the current match from its own rolling average -- leakage prevention
    group["RollingGoalsFor"] = group["GoalsFor"].shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    group["RollingGoalsAgainst"] = group["GoalsAgainst"].shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    group["RollingPoints"] = group["Points"].shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    group["SeasonPointsAvg"] = group["Points"].shift(1).expanding(min_periods=1).mean()
    group["RestDays"] = group["Date"].diff().dt.days
    # capped at 30: relegation/promotion gaps between PL appearances can be
    # hundreds of days and aren't meaningful "rest" -- would dominate the scale otherwise
    group["RestDays"] = group["RestDays"].clip(upper=30)
    return group

team_matches = team_matches.groupby("Team", group_keys=False)[team_matches.columns].apply(add_rolling_features)

home_features = team_matches[team_matches["IsHome"] == 1][
    ["MatchID", "RollingGoalsFor", "RollingGoalsAgainst", "RollingPoints", "SeasonPointsAvg", "RestDays"]
].add_prefix("Home_")
home_features = home_features.rename(columns={"Home_MatchID": "MatchID"})

away_features = team_matches[team_matches["IsHome"] == 0][
    ["MatchID", "RollingGoalsFor", "RollingGoalsAgainst", "RollingPoints", "SeasonPointsAvg", "RestDays"]
].add_prefix("Away_")
away_features = away_features.rename(columns={"Away_MatchID": "MatchID"})

# merge on MatchID column, not positional index -- index shifts after the first merge
featured = matches.merge(home_features, on="MatchID")
featured = featured.merge(away_features, on="MatchID", suffixes=("", "_dup"))

# Head-to-head history: running per-pair record, computed via loop since it
# doesn't fit a vectorized rolling window. For each match, history is read
# BEFORE this match's own result is appended to it (leakage prevention).
h2h_history = {}
h2h_home_win_rate = []
h2h_matches_played = []

for _, row in matches.iterrows():
    home, away = row["HomeTeam"], row["AwayTeam"]
    pair_key = frozenset([home, away])
    history = h2h_history.get(pair_key, [])

    h2h_matches_played.append(len(history))
    if len(history) == 0:
        h2h_home_win_rate.append(np.nan)
    else:
        home_wins = sum(1 for winner in history if winner == home)
        h2h_home_win_rate.append(home_wins / len(history))

    if row["FTR"] == "H":
        winner = home
    elif row["FTR"] == "A":
        winner = away
    else:
        winner = "Draw"
    h2h_history.setdefault(pair_key, []).append(winner)

matches["H2H_HomeWinRate"] = h2h_home_win_rate
matches["H2H_MatchesPlayed"] = h2h_matches_played
matches["H2H_HomeWinRate"] = matches["H2H_HomeWinRate"].fillna(0.5)  # no history -- neutral prior

featured = featured.merge(
    matches[["MatchID", "H2H_HomeWinRate", "H2H_MatchesPlayed"]], on="MatchID"
)

before = len(featured)
featured = featured.dropna(subset=["Home_RollingPoints", "Away_RollingPoints", "Home_RestDays", "Away_RestDays"])
print(f"Dropped {before - len(featured)} early-history rows with no prior form/rest data")

feature_cols = [
    "Home_RollingGoalsFor", "Home_RollingGoalsAgainst", "Home_RollingPoints", "Home_SeasonPointsAvg",
    "Away_RollingGoalsFor", "Away_RollingGoalsAgainst", "Away_RollingPoints", "Away_SeasonPointsAvg",
    "Home_RestDays", "Away_RestDays", "H2H_HomeWinRate", "H2H_MatchesPlayed",
]

final_dataset = featured[["Date", "HomeTeam", "AwayTeam"] + feature_cols + ["FTR"]].copy()

print("\n--- Final feature set preview ---")
print(final_dataset.head(10))

print("\n--- Feature summary stats ---")
print(final_dataset[feature_cols].describe().round(2))

final_dataset.to_csv("data/processed/match_features.csv", index=False)
print(f"\nSaved {len(final_dataset)} feature rows to data/processed/match_features.csv")
