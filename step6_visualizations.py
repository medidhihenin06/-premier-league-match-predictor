"""
Step 6: Visualizations
Retrains both feature sets and all four model configs from scratch, then
generates the comparison charts used in the README.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier
import os

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/processed/match_features.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

SPLIT_DATE = "2023-07-01"
train = df[df["Date"] < SPLIT_DATE].copy()
test = df[df["Date"] >= SPLIT_DATE].copy()

FEATURE_SETS = {
    "8 features (rolling form only)": [
        "Home_RollingGoalsFor", "Home_RollingGoalsAgainst", "Home_RollingPoints", "Home_SeasonPointsAvg",
        "Away_RollingGoalsFor", "Away_RollingGoalsAgainst", "Away_RollingPoints", "Away_SeasonPointsAvg",
    ],
    "12 features (+ rest days, head-to-head)": [
        "Home_RollingGoalsFor", "Home_RollingGoalsAgainst", "Home_RollingPoints", "Home_SeasonPointsAvg",
        "Away_RollingGoalsFor", "Away_RollingGoalsAgainst", "Away_RollingPoints", "Away_SeasonPointsAvg",
        "Home_RestDays", "Away_RestDays", "H2H_HomeWinRate", "H2H_MatchesPlayed",
    ],
}

label_encoder = LabelEncoder()
label_encoder.fit(df["FTR"])
y_train_enc = label_encoder.transform(train["FTR"])
y_test_enc = label_encoder.transform(test["FTR"])
class_labels = label_encoder.classes_

results = []
saved_predictions = {}
saved_importance = None

baseline_acc = accuracy_score(test["FTR"], [train["FTR"].mode()[0]] * len(test))
results.append({"model": "Baseline", "feature_set": "-", "accuracy": baseline_acc})

for set_name, cols in FEATURE_SETS.items():
    X_train, X_test = train[cols], test[cols]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for weight_label, weight_arg in [("unweighted", None), ("balanced", "balanced")]:
        model = LogisticRegression(max_iter=1000, class_weight=weight_arg)
        model.fit(X_train_scaled, train["FTR"])
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(test["FTR"], preds)
        model_name = f"LogReg ({weight_label})"
        results.append({"model": model_name, "feature_set": set_name, "accuracy": acc})
        saved_predictions[f"{model_name} - {set_name}"] = (test["FTR"].values, preds)

    for weight_label in ["unweighted", "balanced"]:
        if weight_label == "balanced":
            counts = pd.Series(y_train_enc).value_counts()
            weights = {c: len(y_train_enc) / (len(counts) * n) for c, n in counts.items()}
            sample_weight = pd.Series(y_train_enc).map(weights).values
        else:
            sample_weight = None

        xgb_model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                   eval_metric="mlogloss", random_state=42)
        xgb_model.fit(X_train, y_train_enc, sample_weight=sample_weight)
        preds_enc = xgb_model.predict(X_test)
        preds_str = label_encoder.inverse_transform(preds_enc)
        acc = accuracy_score(test["FTR"], preds_str)
        model_name = f"XGBoost ({weight_label})"
        results.append({"model": model_name, "feature_set": set_name, "accuracy": acc})
        saved_predictions[f"{model_name} - {set_name}"] = (test["FTR"].values, preds_str)

        if set_name == "8 features (rolling form only)" and weight_label == "unweighted":
            saved_importance = pd.Series(xgb_model.feature_importances_, index=cols).sort_values()

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))


fig, ax = plt.subplots(figsize=(10, 6))

model_order = ["LogReg (unweighted)", "LogReg (balanced)", "XGBoost (unweighted)", "XGBoost (balanced)"]
feature_set_names = list(FEATURE_SETS.keys())
bar_width = 0.35
x = np.arange(len(model_order))

for i, set_name in enumerate(feature_set_names):
    accs = [results_df[(results_df["model"] == m) & (results_df["feature_set"] == set_name)]["accuracy"].values[0]
            for m in model_order]
    offset = (i - 0.5) * bar_width
    ax.bar(x + offset, accs, bar_width, label=set_name)

ax.axhline(baseline_acc, color="gray", linestyle="--", linewidth=1, label=f"Baseline ({baseline_acc:.3f})")
ax.set_xticks(x)
ax.set_xticklabels(model_order, rotation=15, ha="right")
ax.set_ylabel("Accuracy")
ax.set_title("Model Accuracy Comparison: Feature Sets and Class Weighting")
ax.set_ylim(0.40, 0.55)
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig("figures/model_comparison.png", dpi=150)
plt.close()
print("\nSaved figures/model_comparison.png")

# Side by side, so the accuracy-vs-usefulness trade-off is visible at a glance

best_set = "8 features (rolling form only)"
pair_to_plot = [f"LogReg (unweighted) - {best_set}", f"LogReg (balanced) - {best_set}"]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, key in zip(axes, pair_to_plot):
    y_true, y_pred = saved_predictions[key]
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_labels)))
    ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels)
    ax.set_yticklabels(class_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(key.split(" - ")[0])
    for r in range(len(class_labels)):
        for c in range(len(class_labels)):
            ax.text(c, r, cm[r, c], ha="center", va="center",
                     color="white" if cm[r, c] > cm.max() / 2 else "black")

fig.suptitle("Confusion Matrix: Unweighted vs Class-Balanced (Logistic Regression, 8 features)")
plt.tight_layout()
plt.savefig("figures/confusion_matrices.png", dpi=150)
plt.close()
print("Saved figures/confusion_matrices.png")


fig, ax = plt.subplots(figsize=(8, 5))
saved_importance.plot(kind="barh", ax=ax, color="steelblue")
ax.set_xlabel("Importance")
ax.set_title("XGBoost Feature Importance (8-feature model)")
plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=150)
plt.close()
print("Saved figures/feature_importance.png")

print("\nAll figures saved to the figures/ folder.")
