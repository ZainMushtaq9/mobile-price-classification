# Mobile Price Classification

Predict a phone's price range (low, medium, high, very high) from 20 hardware features — and check how much the model adds over a RAM-only rule.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro) | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|
| **LogisticRegression** | **0.9725** | 0.9725 | 0.9725 | 0.9724 | 0.9987 | **0.9575** |
| GradientBoosting | 0.9075 | 0.9095 | 0.9075 | 0.9075 | — | — |
| RandomForest | 0.8925 | 0.8921 | 0.8925 | 0.8919 | — | — |
| SVC | 0.8700 | 0.8701 | 0.8700 | 0.8699 | — | — |
| KNeighbors | 0.5150 | 0.5359 | 0.5150 | 0.5158 | — | — |

- Test set: **400 held-out phones** (100 per price range), 389 correct for the best model; only 11 errors, all between neighbouring bands.
- Majority-class baseline: **0.25**. RAM-only rule: **0.7325** — the full 20-feature model beats it by 24 points.
- Train–test gap: **0.0062** (train 0.9788, test 0.9725) — neither over- nor underfit.
- Final live demo in the notebook: **3/3 CORRECT** on three sampled test phones.
- Honest note: RAM dominates (r = 0.917, coefficient 7.1607), so accuracy would fall on phones where RAM does not track price. Full discussion in `REPORT.md`.

## Data

2,000 phones with 20 hardware features (RAM, battery power, screen size, processor, cameras, memory, connectivity) in `data_train.csv`. Price range is balanced at 500 phones per class. 0 missing values, 0 duplicate rows. Split is 80/20, stratified, seed 42 (train 1,600 / test 400). **The data file is not shipped in the repository** — place `data_train.csv` in the same folder as the notebook to rerun it.

Mean RAM rises cleanly by class (785.3, 1,679.5, 2,582.8, 3,449.2 MB), but neighbouring classes overlap, so RAM alone cannot separate them — the full model gains 24 points over the RAM-only rule.

![RAM by price range](figures/ram-by-price-range.png)

![Correlation matrix](figures/correlation-matrix.png)

![ROC curves one-vs-rest (LogisticRegression)](figures/roc-curves.png)

![LogisticRegression top 10 mean absolute coefficient](figures/lr-coefficients.png)

![Learning curve (LogisticRegression)](figures/learning-curve.png)

## Files

- `45-mobile-price-classification-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local `data_train.csv`, trains five models on one split, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: feature distributions, RAM by price range, correlation matrix, ROC curves, LR coefficients, learning curve.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib and scikit-learn. Place `data_train.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
