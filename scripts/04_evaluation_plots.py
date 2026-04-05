import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve
)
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

# Probabilities
y_pred_prob = model.predict_proba(X_test)[:, 1]

# Evaluate two thresholds
thresholds = [0.50, 0.20]
metrics_rows = []

for thr in thresholds:
    y_pred = (y_pred_prob >= thr).astype(int)
    metrics_rows.append({
        "threshold": thr,
        "roc_auc": roc_auc_score(y_test, y_pred_prob),
        "pr_auc": average_precision_score(y_test, y_pred_prob),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "predicted_positives": int(y_pred.sum())
    })

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv("results/tables/model_metrics.csv", index=False)

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_pred_prob):.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - 1-Year Mortality Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("results/figures/roc_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# PR curve
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(7, 5))
plt.plot(recall_vals, precision_vals, label=f"PR-AUC = {average_precision_score(y_test, y_pred_prob):.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - 1-Year Mortality Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("results/figures/pr_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# Confusion matrix at threshold 0.20
y_pred_020 = (y_pred_prob >= 0.20).astype(int)
cm = confusion_matrix(y_test, y_pred_020)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix - Threshold 0.20")
plt.tight_layout()
plt.savefig("results/figures/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

print("Evaluation completed.")
print(metrics_df)
print("Saved: results/tables/model_metrics.csv")
print("Saved: results/figures/roc_curve.png")
print("Saved: results/figures/pr_curve.png")
print("Saved: results/figures/confusion_matrix.png")