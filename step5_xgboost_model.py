"""
Step 5: XGBoost model
Non-linear gradient boosting (unweighted and class-weighted), compared
against the step 4 logistic regression results using the same split.
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/processed/match_features.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

SPLIT_DATE = "2023-07-01"  # identical split to step 4, for a fair comparison
train = df[df["Date"] < SPLIT_DATE].copy()
test = df[df["Date"] >= SPLIT_DATE].copy()

feature_cols = [
    "Home_RollingGoalsFor", "Home_RollingGoalsAgainst", "Home_RollingPoints", "Home_SeasonPointsAvg",
    "Away_RollingGoalsFor", "Away_RollingGoalsAgainst", "Away_RollingPoints", "Away_SeasonPointsAvg",
    "Home_RestDays", "Away_RestDays", "H2H_HomeWinRate", "H2H_MatchesPlayed",
]

X_train, y_train_raw = train[feature_cols], train["FTR"]
X_test, y_test_raw = test[feature_cols], test["FTR"]

label_encoder = LabelEncoder()
label_encoder.fit(df["FTR"])
y_train = label_encoder.transform(y_train_raw)
y_test = label_encoder.transform(y_test_raw)

# no feature scaling needed -- tree models split on raw thresholds
model = XGBClassifier(
    n_estimators=200,
    max_depth=3,  # shallow -- ~2,600 training rows would let deeper trees overfit
    learning_rate=0.05,
    eval_metric="mlogloss",
    random_state=42,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)

acc = accuracy_score(y_test, preds)
logloss = log_loss(y_test, probs)

print("--- XGBoost (unweighted) ---")
print(f"Accuracy: {acc:.3f}")
print(f"Log-loss: {logloss:.3f}")

print("\n--- Confusion matrix ---")
labels_int = sorted(np.unique(y_test))
labels_str = label_encoder.inverse_transform(labels_int)
cm = confusion_matrix(y_test, preds, labels=labels_int)
print(pd.DataFrame(cm, index=[f"actual_{l}" for l in labels_str], columns=[f"pred_{l}" for l in labels_str]))

print("\n--- Per-class report ---")
print(classification_report(y_test, preds, target_names=labels_str, zero_division=0))

# XGBoost has no class_weight="balanced" shortcut -- compute inverse-frequency
# sample weights manually to penalize minority-class (Draw) mistakes more
class_counts = pd.Series(y_train).value_counts()
class_weights = {cls: len(y_train) / (len(class_counts) * count) for cls, count in class_counts.items()}
sample_weights = pd.Series(y_train).map(class_weights).values

model_balanced = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    eval_metric="mlogloss",
    random_state=42,
)
model_balanced.fit(X_train, y_train, sample_weight=sample_weights)

preds_balanced = model_balanced.predict(X_test)
probs_balanced = model_balanced.predict_proba(X_test)

acc_balanced = accuracy_score(y_test, preds_balanced)
logloss_balanced = log_loss(y_test, probs_balanced)

print("\n--- XGBoost (class-weighted) ---")
print(f"Accuracy: {acc_balanced:.3f}")
print(f"Log-loss: {logloss_balanced:.3f}")

print("\n--- Confusion matrix (weighted) ---")
cm_balanced = confusion_matrix(y_test, preds_balanced, labels=labels_int)
print(pd.DataFrame(cm_balanced, index=[f"actual_{l}" for l in labels_str], columns=[f"pred_{l}" for l in labels_str]))

print("\n--- Per-class report (weighted) ---")
print(classification_report(y_test, preds_balanced, target_names=labels_str, zero_division=0))

print("\n--- Feature importance ---")
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)
print(importance_df.to_string(index=False))

# append to the shared results ledger from step 4
new_results = pd.DataFrame({
    "model": ["xgboost_unweighted_v2", "xgboost_balanced_v2"],
    "accuracy": [acc, acc_balanced],
    "log_loss": [logloss, logloss_balanced],
})

try:
    existing_results = pd.read_csv("data/processed/model_results.csv")
    all_results = pd.concat([existing_results, new_results], ignore_index=True)
except FileNotFoundError:
    print("\nWarning: model_results.csv from step 4 not found -- saving XGBoost results only.")
    all_results = new_results

all_results.to_csv("data/processed/model_results.csv", index=False)
print("\n--- Full results ledger so far ---")
print(all_results.to_string(index=False))
