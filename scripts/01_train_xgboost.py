import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/hd_survival_dataset.csv")

# Encoding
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

# Features / target
X = df.drop(["patient_id", "death_1y", "survival_days_1y"], axis=1)
y = df["death_1y"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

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

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_pred)

print("Model trained.")
print(f"AUC: {auc:.3f}")
print("\nTarget distribution:")
print(df["death_1y"].value_counts(normalize=True))

pd.DataFrame({
    "y_true": y_test,
    "y_pred_prob": y_pred
}).to_csv("results/tables/predictions.csv", index=False)


import pandas as pd

pd.DataFrame({
    "y_true": y_test,
    "y_pred_prob": y_pred
}).to_csv("results/tables/predictions.csv", index=False)

print("Predictions saved.")