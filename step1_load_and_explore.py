"""
Step 1: Load and explore Premier League match data
Source: https://www.football-data.co.uk/englandm.php (season CSVs in data/raw/)
"""

import pandas as pd
import glob
import os

DATA_DIR = "data/raw"

csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
print(f"Found {len(csv_files)} season files:")
for f in csv_files:
    print(" -", os.path.basename(f))

all_seasons = []
for f in csv_files:
    try:
        df = pd.read_csv(f, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(f, encoding="latin1")
    df["source_file"] = os.path.basename(f)
    all_seasons.append(df)

matches = pd.concat(all_seasons, ignore_index=True)
print(f"\nTotal matches loaded: {len(matches)}")

print("\n--- Columns available ---")
print(matches.columns.tolist())

print("\n--- Data types ---")
print(matches.dtypes)

print("\n--- First 5 rows of key columns ---")
key_cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
key_cols = [c for c in key_cols if c in matches.columns]
print(matches[key_cols].head())

print("\n--- Missing values per column (key columns only) ---")
print(matches[key_cols].isna().sum())

print("\n--- Result distribution (FTR: H=Home win, D=Draw, A=Away win) ---")
print(matches["FTR"].value_counts(normalize=True).round(3))

print("\n--- Date range covered ---")
if "Date" in matches.columns:
    # source data mixes 2-digit and 4-digit year formats across seasons;
    # dayfirst + pandas' fallback parser handles both correctly
    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, errors="coerce")
    print("Earliest match:", matches["Date"].min())
    print("Latest match:", matches["Date"].max())

print("\n--- Unique teams in dataset ---")
teams = pd.unique(matches[["HomeTeam", "AwayTeam"]].values.ravel())
print(f"{len(teams)} unique team names found")
print(sorted(teams))

os.makedirs("data/processed", exist_ok=True)
matches.to_csv("data/processed/combined_matches.csv", index=False)
print("\nSaved combined dataset to data/processed/combined_matches.csv")
