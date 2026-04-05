# Hemodialysis Survival Prediction: Catheter vs Fistula ML

![SHAP Summary](results/figures/shap_summary.png)

## Clinical Problem

Vascular access is a major determinant of outcomes in hemodialysis. Catheter use is associated with higher infection rates, inflammation, and mortality compared with fistula-based access.

This project evaluates whether these clinical patterns can be captured using machine learning.

---

## Objective

To build an explainable model that predicts 1-year mortality in hemodialysis patients and evaluates the impact of vascular access type.

---

## Data

Synthetic but clinically grounded dataset (n=2500 patients).

Includes:
- demographics
- comorbidities
- vascular access
- inflammation markers (CRP)
- anemia markers (Hb, ferritin, TSAT)
- dialysis parameters (Kt/V, UFR)
- hospitalization and infection history
- 1-year mortality

---

## Methods

- preprocessing and encoding
- XGBoost model
- AUC evaluation
- SHAP interpretation (next step)

---

## Key Findings

- Model achieved AUC = 0.758 on the held-out test set
- Age and vascular access were the strongest predictors
- Catheter use was associated with increased mortality risk
- Inflammation (CRP) and nutritional status (albumin) were major contributors
- Iron metabolism markers (ferritin, TSAT) added additional signal

## Clinical Insight

Mortality in hemodialysis patients appears to be driven by a combined effect of vascular access, inflammation, and nutritional status rather than a single isolated variable.



## Clinical Interpretation

The model identified age and vascular access type as the strongest predictors of 1-year mortality.

Catheter use emerged as one of the top predictors of mortality, consistent with its association with infection burden, inflammation, and worse overall prognosis in hemodialysis patients.

Markers of inflammation (CRP) and nutritional status (albumin) also contributed strongly, supporting the role of a broader malnutrition-inflammation-risk profile rather than a single isolated driver.

---

## Project Structure

- `data/` → dataset
- `scripts/` → model scripts
- `results/` → outputs
- `logs/` → notes
- `runlog.txt` → execution history

## Expected Output

- mortality prediction model
- AUC score
- feature importance
- clinical interpretation

---

## Limitations


This is not a real registry dataset. The value lies in the clinical logic, modeling approach, and explainability.


## Limitations and Real-World Context


This model is based on a synthetic but clinically grounded dataset, and therefore does not represent a real-world registry.

However, the relationships encoded in the data reflect well-established clinical patterns in hemodialysis populations, including the impact of vascular access, inflammation, and comorbidity burden.

The model is intended to demonstrate methodology, interpretability, and clinical reasoning rather than provide deployable predictions.

---

## Reproducibility

Run using Python from project root:

```bash
python scripts/01_train_xgboost.py
```
---

## Model Robustness

Cross-validation analysis showed a mean ROC-AUC of approximately 0.63 (± 0.04), indicating moderate and variable performance across folds.

This suggests that while the model captures clinically relevant signals, its predictive performance is not fully stable and may depend on data distribution.

---

## Threshold Sensitivity

At the default threshold (0.5), the model failed to identify positive cases due to class imbalance.

Lowering the threshold to 0.2 improved recall (0.17) and allowed detection of high-risk patients, although with reduced precision.

---

## Interpretation

These findings highlight the importance of threshold selection and evaluation beyond ROC-AUC in imbalanced clinical datasets.
---
## Author

Cristian Arias Ramirez MD.
Nephrologist / Internal Medicine 
Healthcare Data Analyst 
MSc Bioinformatics.
