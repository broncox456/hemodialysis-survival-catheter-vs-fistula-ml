import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/hd_survival_dataset.csv")

# Encode categorical variables
df["sex"] = df["sex"].map({"Male": 1, "Female": 0})
df["access_type"] = df["access_type"].map({
    "catheter": 0,
    "fistula": 1,
    "graft": 2
})
df["dialysis_shift"] = df["dialysis_shift"].map({
    "morning": 0,
    "afternoon": 1,
    "evening": 2
})

# Features and target
X = df.drop(columns=["patient_id", "death_1y", "survival_days_1y"])
y = df["death_1y"]

# Model
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

# Stratified 5-fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")

# Save results
cv_results = pd.DataFrame({
    "fold": [f"fold_{i}" for i in range(1, 6)],
    "roc_auc": cv_scores
})

summary_rows = pd.DataFrame({
    "fold": ["mean", "std"],
    "roc_auc": [cv_scores.mean(), cv_scores.std()]
})

cv_results = pd.concat([cv_results, summary_rows], ignore_index=True)
cv_results.to_csv("results/tables/cv_auc_results.csv", index=False)

print("Cross-validation completed.")
print(cv_results)