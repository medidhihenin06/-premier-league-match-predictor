# Premier League Match Outcome Predictor

A machine learning project predicting Premier League match results (Home Win / Draw / Away Win) using pre-match team form, built as a hands-on introduction to applied ML and a portfolio project for AI/Data Werkstudent applications.

## Project Goal

Given only information available *before* kickoff (team form, historical performance), predict whether a match will end in a Home Win, Draw, or Away Win. The focus of this project is less about squeezing out maximum accuracy and more about doing the fundamentals correctly: clean data pipelines, leakage-free features, sound evaluation, and honest interpretation of results.

## Dataset

- **Source:** [football-data.co.uk](https://www.football-data.co.uk/englandm.php) — free, publicly available match-level data
- **Scope:** English Premier League, 10 seasons (2016/17 through 2025/26), 3,800 matches
- **Fields used:** match date, teams, full-time goals, full-time result, plus dozens of bookmaker odds columns (not yet used in modeling, reserved for future comparison)

### Data quality notes
- The source data changed date formats partway through its archive: seasons through 2016/17 use 2-digit years (`13/08/16`), later seasons use 4-digit years (`11/08/2017`). Handled with `pd.to_datetime(dayfirst=True)`, which resolves both formats correctly via its fallback parser.
- Column sets differ across seasons — newer seasons include many additional betting-exchange columns (Betfair, etc.) not present in older files. Handled via `pd.concat`, which aligns on column names and fills missing ones with NaN.
- No missing values in the core fields used (date, teams, goals, result) — the dataset is clean in that respect.

## Pipeline

| Step | File | Purpose |
|---|---|---|
| 1 | `step1_load_and_explore.py` | Load all season CSVs, combine, explore, sanity-check |
| 2 | — | Conceptual: classification framing, temporal splitting, evaluation metrics |
| 3 | `step3_feature_engineering.py` | Build pre-match features per team, leakage-checked |
| 4 | `step4_baseline_model.py` | Majority-class baseline + logistic regression (plain and class-weighted) |
| 5 | `step5_xgboost_model.py` | XGBoost (plain and class-weighted), compared against the logistic regression ledger |
| 6 | `step6_visualizations.py` | Self-contained script that reproduces all results and generates the charts below |

### Features used (Step 3)
For both the home and away team, computed **strictly from matches before the current one** (never including the match itself):
- Rolling average goals scored (last 5 games)
- Rolling average goals conceded (last 5 games)
- Rolling average points won (last 5 games)
- Season-to-date average points (expanding window)
- Rest days since the team's previous match (capped at 30 days — see experiment notes below)
- Head-to-head home win rate between the two specific teams, and how many times they've previously met

Leakage prevention: all rolling/expanding stats use `.shift(1)` before the window calculation, so a team's "form" going into a match never includes that match's own result. The head-to-head feature uses an explicit loop that reads each pair's history *before* recording the current match's own result into it. Verified with a manual spot-check (Man United's first tracked match: 3 goals scored, 1 conceded, confirmed correct against the rolling feature value) and a hand-checked synthetic 3-match example for the head-to-head logic.

## Methodology notes

- **Temporal train/test split, not random.** Train: 2016–2023 (2,638 matches). Test: 2023–2026 (1,138 matches). A random split would let the model train on future matches relative to what it's predicting, which can't happen in reality and would inflate apparent accuracy.
- **Scaler fit on train only**, then applied to test — fitting on combined data would leak test-set distribution information into training.
- **Baseline = majority class.** Always predicting "Home Win" (the most common outcome) scores 43.1% accuracy on the test set. This is the floor any real model must clear to be worth using.

## Results so far

![Model comparison](figures/model_comparison.png)

| Model | Features | Accuracy | Log-loss | Notes |
|---|---|---|---|---|
| Baseline (always predict Home) | — | 0.431 | — | Floor to beat |
| Logistic Regression (unweighted) | 8 (rolling form) | **0.497** | 1.010 | Best accuracy overall, but never predicts Draw |
| Logistic Regression (balanced) | 8 (rolling form) | 0.465 | 1.033 | Draw F1: 0.00 → 0.30 |
| XGBoost (unweighted) | 8 (rolling form) | 0.494 | 1.025 | Roughly tied with logistic regression |
| XGBoost (balanced) | 8 (rolling form) | 0.489 | 1.046 | Best accuracy among balanced models |
| Logistic Regression (unweighted) | 12 (+ rest days, head-to-head) | 0.491 | 1.007 | Extra features slightly hurt |
| Logistic Regression (balanced) | 12 (+ rest days, head-to-head) | 0.453 | 1.039 | Extra features slightly hurt |
| XGBoost (unweighted) | 12 (+ rest days, head-to-head) | 0.492 | 1.032 | Roughly unchanged |
| XGBoost (balanced) | 12 (+ rest days, head-to-head) | 0.439 | 1.054 | Extra features hurt most here |

### Key finding: accuracy vs. usefulness trade-off
The unweighted models score higher on raw accuracy but achieve this by essentially never predicting "Draw" — they lean on the numerically dominant Home Win class. The class-weighted versions trade some accuracy for models that actually attempt all three outcomes (Draw recall: 0% → 30-37% depending on model). This is a deliberate, explainable trade-off rather than a flaw: which model is "better" depends on whether the goal is raw accuracy or a model that behaves sensibly across all outcome classes.

![Confusion matrices](figures/confusion_matrices.png)

The unweighted model's Draw column (left) is completely empty — it never once predicts a draw. The balanced model (right) spreads its predictions across all three outcomes, at some cost to overall accuracy.

### Why draws are hard
Across every model tried, Draw is consistently the weakest predicted class. This matches known findings in football analytics — draws lack a strong pre-match statistical signature the way clear favorites/underdogs do, since they often result from two evenly matched teams rather than any predictable pattern.

### Context for the accuracy numbers
Professional bookmakers, with far more data and resources, typically achieve around 50-55% accuracy on match outcome prediction. A hobby project landing near that range (0.497 best result) is a genuinely reasonable outcome, not a disappointing one — football has a large irreducible element of randomness.

### Experiment: does adding rest days and head-to-head history help?
Two additional features were engineered and tested:
- **Rest days since last match** (per team, computed from fixture dates — no leakage risk since match dates are scheduled in advance)
- **Head-to-head history** (this specific matchup's historical home-win rate, using only meetings strictly before the current match, verified correct with a hand-checked synthetic example)

**Result: both features made every single model slightly worse**, not better (see table above, 12-feature rows vs. 8-feature rows).

**First hypothesis (partially wrong): an outlier in `RestDays`.** Inspecting the feature revealed a data-quality issue: `RestDays` is computed per team-name across the full 10-season dataset, so a relegated team returning to the league after 1-3 seasons away shows up as an absurd "454 days of rest" — conflating genuine short-term fatigue with unrelated relegation gaps. This looked like a likely culprit, so the feature was capped at 30 days (a sane ceiling for any real mid-season gap) and every model was rerun.

**The cap barely changed anything** (e.g. logistic regression: 0.491 → 0.491; XGBoost: 0.485 → 0.492 — differences within noise). This ruled out the outlier as the dominant cause, for a specific reason: XGBoost is inherently robust to single extreme values (it splits on thresholds, not distances), so if the outlier had been the main problem, XGBoost — already robust to it — should have been unaffected either way, and logistic regression (which *is* sensitive to outliers via feature scaling) should have shown a clear recovery after capping. Neither pattern held.

**Revised, more mundane conclusion:** with only ~2,600 training rows, adding 4 features with genuinely weak individual signal (confirmed by their small logistic regression coefficients, ~0.01-0.04 vs. ~0.3+ for season form) dilutes the model's signal-to-noise ratio slightly rather than helping — a standard small-dataset bias-variance effect, not a data-cleaning problem. This is a good example of forming a specific, testable hypothesis, testing it directly, and revising the conclusion when the result didn't match the prediction, rather than assuming the first plausible explanation was correct.

**Takeaway:** more features are not automatically better, especially with a limited training set. The original 8 rolling-form features remain the best-performing set found so far.

![Feature importance](figures/feature_importance.png)

Season-long form (`SeasonPointsAvg`) is the strongest predictor for both teams — clearly more informative than short-term (5-game) rolling form, which matches football intuition: a team's overall season quality is a more stable signal than a small recent sample.

## Notable bugs fixed along the way

Documenting these deliberately, since debugging process is as relevant to an ML role as final results:

1. **Silent date-parsing failure** — forcing a hardcoded date format (`%d/%m/%y`) on a column that had already been saved in a different format (ISO) caused every date to silently become `NaT` instead of raising an error. Fixed by not forcing a format and letting pandas infer it, plus adding an explicit `assert` to catch this class of bug immediately in future runs rather than discovering it downstream.
2. **Chained merge on stale index** — merging two feature tables onto the match data using `left_index=True` twice in a row silently dropped ~50% of rows, because the first merge reset the dataframe's index, breaking the assumption that index position still equaled the original match ID. Fixed by merging on an explicit `MatchID` column instead of positional index.
3. **Stale intermediate file** — an early corrupted version of the combined dataset persisted on disk across debugging sessions, causing confusing results that had nothing to do with the code itself. Resolved by deleting and regenerating the file, and by adding debug print statements at each pipeline stage to make issues like this easier to localize in future.

## Next steps

- [ ] Compare model performance against bookmaker implied probabilities (odds columns already in the dataset)
- [ ] Consider additional features less prone to the small-data dilution effect seen above — e.g. a promoted/relegated team flag, or league position instead of raw points
- [ ] Add a `requirements.txt` and `.gitignore` (exclude raw/processed data), then publish as a public GitHub repo
