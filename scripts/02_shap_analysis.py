import pandas as pd
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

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

# Train/test split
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

# SHAP explainer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary plot
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("results/figures/shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

# Mean absolute SHAP values
importance = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": abs(shap_values).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

importance.to_csv("results/tables/shap_feature_importance.csv", index=False)

print("SHAP analysis completed.")
print("Saved: results/figures/shap_summary.png")
print("Saved: results/tables/shap_feature_importance.csv")
print("\nTop 10 features:")
print(importance.head(10))