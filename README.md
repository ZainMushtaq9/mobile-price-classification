# Mobile Price Classification — Mobile Price Classification Dataset
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same train/test
files concatenated, same `id` drop and `dropna`, same 80/20 split with seed
116, same StandardScaler, same SVC defaults and same Random Forest
n_estimators=100). Only the variable names were renamed consistently
throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new
models were added and nothing in the training pipeline was changed.
- **Dataset:** Mobile Price Classification — 2,000 phones, 20 hardware features, target `price_range` (0–3, 500 phones each)
- **Notebook:** `mobile-price-classification.ipynb` (41 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=400, seed 116)
The baseline states no accuracy figure, so these are the verified numbers.
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC (macro OvR) |
|---|---|---|---|---|
| SVM | **0.8575** | 0.8574 | 0.8546 | — |
| Random Forest | 0.8475 | 0.8476 | 0.8434 | 0.9726 |
Per class, SVM: low cost (0): 0.90/0.90/0.90; medium (1): 0.82/0.77/0.80; high (2): 0.73/0.86/0.79; very high (3): 0.96/0.90/0.93. Confusion matrix, SVM (test, n=400): [[84, 9, 0, 0], [9, 80, 15, 0], [0, 8, 73, 4], [0, 0, 12, 106]].
5-fold CV (training set, Random Forest): mean **0.8744**, std 0.0180; fold scores 0.8938, 0.8844, 0.8594, 0.8875, 0.8469. Strongest feature: RAM 0.4653 (47% of Random Forest importance; correlation +0.917 with price range). Majority-class baseline: 0.2950.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Ranked correlation with target](outputs/figures/eda25_feature_target_corr.png)
![Confusion matrix, SVM](outputs/figures/confusion_matrix_svc.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `mobile-price-classification.ipynb` — clean notebook: 41 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
SVC and Random Forest training, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/train.csv`, `data/test.csv` — dataset (2,000 labelled + 1,000 unlabelled rows)
- `outputs/figures/` — 29 PNG charts
- `outputs/tables/` — 23 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 45-mobile-price-classification
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
mobile-price-classification.ipynb \
--output mobile-price-classification.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
