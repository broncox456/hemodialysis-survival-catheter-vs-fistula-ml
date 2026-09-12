# Hemodialysis Survival Prediction: Catheter vs Fistula (ML + SHAP)

> **⚠️ Synthetic data — methodological demonstration.**
> This project uses a **synthetic, clinically grounded dataset (n = 2,500)**. It is **not** a real patient registry, **not** externally validated, and **not** a clinical decision-support tool. It exists to demonstrate modelling, interpretability and clinical reasoning. Reported performance: held-out test ROC-AUC **0.758**; cross-validated ROC-AUC **≈ 0.63 (± 0.04)** — moderate and unstable. The cross-validated figure is the honest one.

![SHAP Summary](results/figures/shap_summary.png)

---

## Clinical Question

Vascular access is a major determinant of outcomes in hemodialysis. Catheter use is associated with higher infection rates, inflammation and mortality compared with fistula-based access.

Can these clinical patterns be recovered by an explainable machine-learning model, and does the model's feature attribution match what nephrologists already know?

---

## Dataset

**Synthetic, clinically grounded — n = 2,500 simulated patients.** Variable relationships were specified to reflect well-established patterns in hemodialysis populations, but no real patient data are used, and no real patient data are shared.

Variables include:

- demographics
- comorbidities
- vascular access type (catheter vs fistula)
- inflammation markers (CRP)
- anemia and iron markers (Hb, ferritin, TSAT)
- dialysis parameters (Kt/V, UFR)
- hospitalisation and infection history
- 1-year mortality (outcome)

---

## Methods

- preprocessing and categorical encoding
- XGBoost classifier
- held-out test evaluation (ROC-AUC)
- 5-fold cross-validation for stability
- threshold sensitivity analysis under class imbalance
- SHAP feature attribution

---

## Key Results

| Metric | Value |
|---|---|
| Held-out test ROC-AUC | 0.758 |
| Cross-validated ROC-AUC | ≈ 0.63 (± 0.04) |
| Recall at threshold 0.5 | 0 (no positives detected — class imbalance) |
| Recall at threshold 0.2 | 0.17 (lower precision) |

Strongest predictors by SHAP attribution: **age** and **vascular access type**, followed by **inflammation (CRP)** and **nutritional status (albumin)**, with an additional contribution from **iron metabolism markers (ferritin, TSAT)**.

---

## Clinical Interpretation

Within this synthetic cohort, mortality is driven by a combined effect of vascular access, inflammation and nutritional status rather than any single isolated variable — the malnutrition–inflammation–access risk profile familiar from real hemodialysis populations.

Catheter use emerged among the top predictors, consistent with its established association with infection burden, inflammation and worse prognosis.

---

## Honest Assessment of Model Performance

The gap between the held-out test ROC-AUC (0.758) and the cross-validated ROC-AUC (≈ 0.63) means the single test-set number is optimistic and the model is **not stable across data splits**.

At the default 0.5 threshold the model identified no positive cases because of class imbalance; lowering the threshold to 0.2 recovered some recall (0.17) at the cost of precision. This is the point of the exercise: in imbalanced clinical datasets, ROC-AUC alone is not an adequate evaluation, and threshold selection is a clinical decision, not a default.

---

## Limitations

- **Synthetic dataset** — relationships are specified, not observed; no real-world confounding, missingness or measurement error
- No external validation and no real registry cohort
- Unstable cross-validated performance
- Class imbalance not fully addressed
- **Not suitable for any patient-level decision**

---

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/01_train_xgboost.py
```

Project structure:

- `data/` → synthetic dataset
- `scripts/` → model scripts
- `results/` → figures and outputs
- `logs/` → notes
- `runlog.txt` → execution history

---

## Disclaimer

Research and methodological work only. This repository is not a medical device, has no regulatory clearance, has not been clinically validated, and must not be used to inform the care of any patient.

---

## Author

**Cristian Arias Ramírez, MD, MSc**
Nephrologist & Internal Medicine Specialist · MSc in Bioinformatics, Universidad Alfonso X el Sabio (2026)
[LinkedIn](https://www.linkedin.com/in/cristian-arias-healthcare-data/) · [Portfolio](https://github.com/broncox456)
