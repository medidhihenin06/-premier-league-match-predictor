"""
Step 4: Baseline model
Majority-class baseline + logistic regression (unweighted and class-balanced),
evaluated with a temporal train/test split.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/processed/match_features.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

print(f"Total rows: {len(df)}")
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")

# temporal split -- not random, to avoid training on future matches
SPLIT_DATE = "2023-07-01"
train = df[df["Date"] < SPLIT_DATE].copy()
test = df[df["Date"] >= SPLIT_DATE].copy()

print(f"\nTrain set: {len(train)} matches ({train['Date'].min()} to {train['Date'].max()})")
print(f"Test set:  {len(test)} matches ({test['Date'].min()} to {test['Date'].max()})")

feature_cols = [
    "Home_RollingGoalsFor", "Home_RollingGoalsAgainst", "Home_RollingPoints", "Home_SeasonPointsAvg",
    "Away_RollingGoalsFor", "Away_RollingGoalsAgainst", "Away_RollingPoints", "Away_SeasonPointsAvg",
    "Home_RestDays", "Away_RestDays", "H2H_HomeWinRate", "H2H_MatchesPlayed",
]

X_train, y_train = train[feature_cols], train["FTR"]
X_test, y_test = test[feature_cols], test["FTR"]

# Baseline: always predict the majority class
majority_class = y_train.mode()[0]
baseline_preds = [majority_class] * len(y_test)
baseline_acc = accuracy_score(y_test, baseline_preds)

print(f"\n--- Baseline (always predict '{majority_class}') ---")
print(f"Baseline accuracy: {baseline_acc:.3f}")

# Scale features -- logistic regression is distance/gradient-based, unlike tree models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # fit on train only

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

preds = model.predict(X_test_scaled)
pred_probs = model.predict_proba(X_test_scaled)

model_acc = accuracy_score(y_test, preds)
model_logloss = log_loss(y_test, pred_probs, labels=model.classes_)

print(f"\n--- Logistic regression ---")
print(f"Accuracy: {model_acc:.3f}")
print(f"Log-loss: {model_logloss:.3f}")
print(f"Improvement over baseline: {(model_acc - baseline_acc):.3f} ({(model_acc - baseline_acc)*100:.1f} percentage points)")

print("\n--- Confusion matrix (rows=actual, columns=predicted) ---")
labels = sorted(y_test.unique())
cm = confusion_matrix(y_test, preds, labels=labels)
print(pd.DataFrame(cm, index=[f"actual_{l}" for l in labels], columns=[f"pred_{l}" for l in labels]))

print("\n--- Per-class report ---")
print(classification_report(y_test, preds, zero_division=0))

print("\n--- Feature coefficients (by class) ---")
coef_df = pd.DataFrame(model.coef_, columns=feature_cols, index=model.classes_)
print(coef_df.round(3))

# class_weight="balanced" penalizes minority-class (Draw) mistakes more heavily
model_balanced = LogisticRegression(max_iter=1000, class_weight="balanced")
model_balanced.fit(X_train_scaled, y_train)

preds_balanced = model_balanced.predict(X_test_scaled)
probs_balanced = model_balanced.predict_proba(X_test_scaled)

acc_balanced = accuracy_score(y_test, preds_balanced)
logloss_balanced = log_loss(y_test, probs_balanced, labels=model_balanced.classes_)

print(f"\n--- Logistic regression (class_weight='balanced') ---")
print(f"Accuracy: {acc_balanced:.3f}")
print(f"Log-loss: {logloss_balanced:.3f}")

print("\n--- Confusion matrix (balanced model) ---")
cm_balanced = confusion_matrix(y_test, preds_balanced, labels=labels)
print(pd.DataFrame(cm_balanced, index=[f"actual_{l}" for l in labels], columns=[f"pred_{l}" for l in labels]))

print("\n--- Per-class report (balanced model) ---")
print(classification_report(y_test, preds_balanced, zero_division=0))

results_summary = pd.DataFrame({
    "model": ["baseline_majority_class", "logistic_regression_v2", "logistic_regression_balanced_v2"],
    "accuracy": [baseline_acc, model_acc, acc_balanced],
    "log_loss": [np.nan, model_logloss, logloss_balanced],
})
results_summary.to_csv("data/processed/model_results.csv", index=False)
print("\nSaved results summary to data/processed/model_results.csv")
