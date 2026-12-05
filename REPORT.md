# Mobile Price Classification

## 1. Title

Mobile Price Classification: Predicting the Price Range from 20 Hardware Features, with Logistic Regression at 0.9725

## 2. Abstract

This project predicts a phone's price range (0 = low cost, 1 = medium, 2 = high, 3 = very high) from 20 hardware features — RAM, battery power, screen size, processor speed, cameras, memory and connectivity flags. The data are 2,000 phones, exactly 500 per price range, with 0 missing values and 0 duplicate rows. The split is 80/20, stratified, seed 42: 1,600 train, 400 test (100 per class).

Logistic Regression is the best model at test accuracy **0.9725** (389/400 correct), macro precision, recall and F1 of 0.9725 / 0.9725 / 0.9724 and macro ROC-AUC 0.9987. Its 5-fold cross-validation accuracy on the training set is **0.9575** (std 0.0146). A majority-class baseline scores 0.25, so the models are doing real work. The honest check on this result is the RAM-only rule: RAM alone correlates 0.917 with price and a RAM-band lookup already scores 0.7325 — the full 20-feature model beats that by 24 points, so it is doing more than reading RAM, but RAM still carries most of the signal (mean absolute coefficient 7.1607, far ahead of battery power at 1.8027).

## 3. Gap

A price-range model on this data can look good while being a RAM lookup table in disguise: RAM correlates 0.917 with the target, mean RAM rises cleanly by class (785.3, 1,679.5, 2,582.8, 3,449.2 MB), and a simple RAM-band rule already scores 0.7325. A model that only reads RAM would score well and teach nothing. The earlier version of this notebook also reported Random Forest and SVC numbers without a same-split comparison across models and without checking what the full feature set adds over RAM alone.

What was missing was a same-split comparison of five models that answers the RAM question directly: how much do the other 19 features add, and does the best model beat a RAM-only rule by a margin that matters?

## 4. Innovation

The fix is a **five-model comparison with a RAM-only control**:

- **RAM-only rule as a control.** A price-from-RAM-bands rule is scored on the same test set: 0.7325. Logistic Regression scores 0.9725 on the same 400 phones — the 19 other features add 24 points over RAM alone.
- **Five models, one split.** Logistic Regression, K-Nearest Neighbours (k=5), SVC (RBF), Random Forest (300 trees) and Gradient Boosting all run on the same 80/20 stratified split (seed 42) with the same scaled features, so the ranking is a fair comparison.
- **Per-class recall reported, not just accuracy.** Logistic Regression recalls 1.00 on price 0, 0.96 on price 1, 0.95 on price 2 and 0.98 on price 3 — no class is sacrificed for the headline number.
- **Coefficients, not just importance.** The best model is linear, so the report gives its mean absolute coefficients (RAM 7.1607, battery power 1.8027, px_width 1.0921, px_height 1.0173) instead of a black-box ranking — the RAM dominance is measured, not guessed.

## 5. Methodology

1. **Load** the local file `data_train.csv` (2,000 rows, 21 columns).
2. **Explore** the raw data: shape, columns, dtypes, missing values (0), exact-duplicate rows (0), descriptives, target balance (500 per class), group means by price range, correlations with the target.
3. **Clean**: 0 rows removed, 0 missing values, 0 duplicates — nothing to clean.
4. **Split** 80/20, stratified, seed 42: train 1,600 (400 per class), test 400 (100 per class).
5. **Baseline**: majority class, test accuracy 0.25 (random-guess accuracy for 4 balanced classes is also 0.25).
6. **Train** five models: Logistic Regression (max_iter=1000, scaled), K-Nearest Neighbours (k=5, scaled), SVC (RBF, scaled), Random Forest (300 trees), Gradient Boosting.
7. **Validate** with 5-fold stratified cross-validation on the training set (Logistic Regression) and a learning curve (3-fold, accuracy).
8. **Evaluate** on the 400 held-out test phones: accuracy, macro precision/recall/F1, macro ROC-AUC (one-vs-rest), classification report, confusion matrix, ROC curves, per-class recall, mean absolute coefficients, and the RAM-only rule check. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 2,000 phones with 20 hardware features and a price-range label, in the local file `data_train.csv`. **The data file is not shipped in the repository** — place `data_train.csv` in the same folder as the notebook to rerun it.

| Item | Value |
|---|---|
| File | `data_train.csv` (not shipped in the repository) |
| Rows | 2,000 |
| Columns | 21 — 20 features + `price_range` |
| Features | battery_power, blue, clock_speed, dual_sim, fc, four_g, int_memory, m_dep, mobile_wt, n_cores, pc, px_height, px_width, ram, sc_h, sc_w, talk_time, three_g, touch_screen, wifi |
| Target | `price_range`: 0 = low cost, 1 = medium, 2 = high, 3 = very high — 500 phones each |
| Missing values | 0 |
| Exact-duplicate rows | 0 |
| Mean RAM by price range | 0: 785.3 MB, 1: 1,679.5 MB, 2: 2,582.8 MB, 3: 3,449.2 MB |
| RAM range by class | 0: 256–1,974 MB, 1: 387–2,811 MB, 2: 1,185–3,916 MB, 3: 2,259–3,998 MB |
| Strongest correlation with target | RAM r = 0.917; battery_power 0.2007; px_width 0.1658; px_height 0.1489 |
| Train / test split | 80/20, stratified, seed 42 → train 1,600, test 400 |

RAM is the dominant signal: its correlation with price (0.917) is more than four times the next feature's (battery_power 0.2007), and the RAM ranges of neighbouring classes overlap (class 2 starts at 1,185 MB while class 1 reaches 2,811 MB), so RAM alone cannot separate the classes cleanly — which is why the full-feature model gains 24 points over the RAM-only rule.

![Feature distributions](figures/feature-distributions.png)

![RAM by price range](figures/ram-by-price-range.png)

![Correlation matrix](figures/correlation-matrix.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 400)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro, OvR) | CV accuracy (5-fold, train only) |
|---|---|---|---|---|---|---|
| **LogisticRegression** | **0.9725** | 0.9725 | 0.9725 | 0.9724 | 0.9987 | **0.9575** |
| GradientBoosting | 0.9075 | 0.9095 | 0.9075 | 0.9075 | — | — |
| RandomForest | 0.8925 | 0.8921 | 0.8925 | 0.8919 | — | — |
| SVC | 0.8700 | 0.8701 | 0.8700 | 0.8699 | — | — |
| KNeighbors | 0.5150 | 0.5359 | 0.5150 | 0.5158 | — | — |

Best model by test accuracy: **Logistic Regression**. The majority-class baseline scores **0.25**. The RAM-only rule scores **0.7325** on the same test set — 24 points below the best model. K-Nearest Neighbours is far behind (0.5150), which is expected: with 20 scaled features and 1,600 training phones, distance-based voting is noisy.

### Cross-validation folds (Logistic Regression, 5-fold, accuracy)

| CV accuracy per fold | CV mean | CV std |
|---|---|---|
| 0.9438, 0.9438, 0.9719, 0.9500, 0.9781 | 0.9575 | 0.0146 |

### Classification report — LogisticRegression, test set (n = 400)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (low cost) | 0.9709 | 1.0000 | 0.9852 | 100 |
| 1 (medium) | 0.9697 | 0.9600 | 0.9648 | 100 |
| 2 (high) | 0.9694 | 0.9500 | 0.9596 | 100 |
| 3 (very high) | 0.9800 | 0.9800 | 0.9800 | 100 |
| **Accuracy** | | | **0.9725** | **400** |
| Macro avg | 0.9725 | 0.9725 | 0.9724 | 400 |
| Weighted avg | 0.9725 | 0.9725 | 0.9724 | 400 |

Confusion matrix (rows true, columns predicted): [[100, 0, 0, 0], [3, 96, 1, 0], [0, 3, 95, 2], [0, 0, 2, 98]] — 11 errors in total, all between neighbouring price bands. No phone is misclassified by more than one band.

![ROC curves one-vs-rest (LogisticRegression)](figures/roc-curves.png)

### Mean absolute coefficients (Logistic Regression, top 10)

| Feature | Mean \|coefficient\| |
|---|---|
| ram | 7.1607 |
| battery_power | 1.8027 |
| px_width | 1.0921 |
| px_height | 1.0173 |
| mobile_wt | 0.2698 |
| int_memory | 0.1129 |
| wifi | 0.0727 |
| sc_h | 0.0705 |
| touch_screen | 0.0668 |
| m_dep | 0.0652 |

RAM's coefficient (7.1607) is four times the next feature's — the model leans on RAM heavily, but the 24-point margin over the RAM-only rule shows the other features still matter.

![LogisticRegression top 10 mean absolute coefficient](figures/lr-coefficients.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 1,600 training phones only. Logistic Regression scores 0.9438, 0.9438, 0.9719, 0.9500, 0.9781 (mean 0.9575, std 0.0146). Test accuracy 0.9725 sits 0.0150 above the CV mean — slightly optimistic relative to CV, but within a plausible split-to-split range on n = 400.
- **Train/test gap:** Logistic Regression train accuracy 0.9788, test accuracy 0.9725, gap 0.0062. The learning curve's validation accuracy climbs steadily from 0.6788 (106 rows) to 0.9475 (1,066 rows) while training accuracy stays near 0.97 — the model keeps improving with more data and shows no train–validation divergence.
- **Overfit / underfit verdict:** neither. Train, CV and test accuracy are all within 0.02 of each other. (Random Forest, by contrast, trains at 1.0 and tests at 0.8925 — it memorises the training phones; the linear model is the better fit here.)
- **Honest reading of 0.9725:** the score is real on this 400-phone test set and its limits are the dataset's limits. The data are a synthetic teaching set with no source year or market, so the numbers do not transfer to real phone pricing; RAM dominates so heavily that accuracy would collapse on phones where RAM does not track price. This notebook must not be used to price phones or to make buying decisions.
- **Data quality:** 0 missing values, 0 duplicate rows; cleaning removed nothing.

![Learning curve (LogisticRegression)](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (LogisticRegression, test accuracy 0.9725) live on 3 randomly sampled held-out test phones (seed 42), with the true price range next to each prediction:

| Sample | RAM (MB) | Predicted price_range | True price_range | Verdict |
|---|---|---|---|---|
| 1 | 2,403 | 2 | 2 | CORRECT |
| 2 | 1,036 | 1 | 1 | CORRECT |
| 3 | 2,603 | 2 | 2 | CORRECT |

**Correct: 3 / 3.**

## 10. Future plan

1. **Stress-test the RAM dependence.** Evaluate on phones where RAM does not track price (different markets or years) and measure how far accuracy falls — that is the real generalisation test for this model.
2. **Regularise the forest.** Random Forest trains at 1.0 and tests at 0.8925; shallower trees or a minimum leaf size should be tested to close that gap.
3. **Add price-relevant features.** Brand, release year, camera quality scores and market segment are absent from the file; any of them would test whether the model can do more than read the spec sheet.
4. **Calibrate and threshold.** Report calibrated probabilities per price band so the output is a confidence, not just a hard label.
5. **Repeated splits.** Report the mean and spread over several 80/20 splits instead of a single split, since one split moves the numbers at n = 400.
6. **External test set.** Test on a separate phone population before any claim about real-world pricing.

## 11. References

- Mobile Price Classification Dataset — 2,000 phones with 20 hardware features and a price-range label; file `data_train.csv`. (Data provenance; the file is not shipped in this repository.)
- Scikit-learn — LogisticRegression, KNeighborsClassifier, SVC, RandomForestClassifier, GradientBoostingClassifier, StratifiedKFold cross-validation, learning curves, classification metrics.
- NumPy / pandas / Matplotlib — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `45-mobile-price-classification-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data file.
- **File needed in the same folder:** `data_train.csv` (2,000 rows, 21 columns). The notebook loads this local file only — no download step and no external data path. The file is not shipped in the repository.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, scikit-learn. Random seeds are fixed (`random_state=42`) for the split, the models and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** 80/20 stratified split (seed 42) → train 1,600 (400 per class), test 400 (100 per class).
- **Expected outputs:** Logistic Regression test accuracy 0.9725 with CV 0.9575; Gradient Boosting 0.9075; Random Forest 0.8925; SVC 0.8700; K-Nearest Neighbours 0.5150; RAM-only rule 0.7325; majority baseline 0.25; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
