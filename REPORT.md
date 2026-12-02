# Mobile Price Classification — Mobile Price Classification Dataset
## Complete Report
**Notebook:** `mobile-price-classification.ipynb` (41 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42 (Random Forest; the split itself uses seed 116, exactly as the baseline does)
**What changed in this rebuild:** training and results are identical to the checked baseline — same train/test files concatenated, same `id` drop and `dropna`, same 80/20 split with seed 116, same StandardScaler, same SVC defaults and same Random Forest (n_estimators=100). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. Two small fixes were needed to run the baseline code on current library versions: the `StandardScaler` import was moved into the split cell where it is used, and the Random Forest was given `random_state=42` because the baseline left it unset (its result then changed from run to run); the split, features and model settings are unchanged.
**No-markdown rebuild (user rule):** the notebook is 41 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end with no errors.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Mobile Price Classification — 2,000 phones with hardware specs and a price-range label |
| Models | Support Vector Classifier (SVC, defaults, RBF kernel) and Random Forest Classifier (n_estimators=100) |
| Target | `price_range`: 0 = low cost, 1 = medium cost, 2 = high cost, 3 = very high cost (500 phones each) |
| Features (20) | battery_power, blue, clock_speed, dual_sim, fc, four_g, int_memory, m_dep, mobile_wt, n_cores, pc, px_height, px_width, ram, sc_h, sc_w, talk_time, three_g, touch_screen, wifi |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports (pandas, numpy, matplotlib).
- **Cell 1:** loads train (2,000 rows) and test (1,000 rows, no price label) and concatenates them.
- **Cells 3–5:** drops `id`, drops rows without a price label (the 1,000 unlabelled test rows fall away, leaving 2,000 rows).
- **Cell 6:** value counts of `four_g`.
- **Cells 8–9:** pie chart of 4G share; scatter of RAM vs price_range.
- **Cells 11–12:** correlation matrix and heatmap.
- **Cell 13:** imports StandardScaler and train_test_split.
- **Cells 14–17:** features/target split, 80/20 split (`random_state=116`), StandardScaler fit/transform.
- **Cells 20–23:** SVC fit, train accuracy, test accuracy.
- **Cells 27–30:** Random Forest fit, train accuracy, test accuracy.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Mobile Price Classification |
| Local copy in this repo | `data/train.csv` (2,000 rows) and `data/test.csv` (1,000 rows, no price label) |
| Rows used | **2,000** (the 1,000 unlabelled test rows are dropped by the baseline's `dropna`, exactly as the baseline does) |
| Columns | **21** — 20 features + target `price_range` |
| Target | `price_range`: 0: **500 (25%)**, 1: **500 (25%)**, 2: **500 (25%)**, 3: **500 (25%)** — perfectly balanced |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** (after the unlabelled rows are dropped) |
| Train / test split | 80/20, seed 116 → train **1,600**, test **400** (test: 93 class 0, 104 class 1, 85 class 2, 118 class 3) |
### Features (20)
Battery power (mAh), Bluetooth (blue), clock speed (GHz), dual SIM, front camera MP (fc), 4G, internal memory (GB), mobile depth (cm), mobile weight (g), number of cores, primary camera MP (pc), pixel resolution height/width, RAM (MB), screen height/width (cm), talk time (hours), 3G, touch screen, WiFi.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Battery power | 1238.52 | 439.42 | 501 | 1226 | 1998 |
| Clock speed | 1.52 | 0.82 | 0.5 | 1.5 | 3.0 |
| Internal memory | 32.05 | 18.15 | 2 | 32 | 64 |
| Mobile weight | 140.25 | 35.40 | 80 | 141 | 200 |
| Pixel height | 645.11 | 443.78 | 0 | 564 | 1960 |
| RAM | 2124.21 | 1084.73 | 256 | 2146.5 | 3998 |
| Talk time | 11.01 | 5.46 | 2 | 11 | 20 |
RAM is the standout feature: mean RAM rises almost perfectly with price range (785 MB for class 0, 1,679 for class 1, 2,583 for class 2, 3,449 for class 3).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 2,000 rows × 21 columns; all numeric |
| 2 | First 10 rows | `head(10)` | Real phone records; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean RAM ≈ 2,124 MB, mean battery ≈ 1,239 mAh, mean clock speed ≈ 1.52 GHz |
| 5 | Target balance | Counts, % and bar chart | Perfectly balanced: 500 phones in each of the 4 price ranges |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs in every column; binary features have 981–1,023 zeros |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; RAM has 1,570 distinct values, clock speed 9 |
| 8 | Histograms of all features | 20 histograms | RAM and battery power spread wide; binary features are 0/1 spikes |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 20 boxplots | Almost no outliers (fc 18, px_height 2); three_g is binary so its 477 "outliers" are just the 1s |
| 10 | Correlation matrix (numbers) | Full correlation table | RAM–price_range +0.92 dominates; px_width–px_height +0.71 |
| 11 | Correlation heatmap | Heatmap of the same matrix | RAM row/column is the darkest region by far |
| 12 | RAM distribution by price range | Histograms by price range | The four classes separate cleanly along RAM |
| 13 | Battery power distribution by price range | Histograms by price range | Weak shift upward with price; heavy overlap |
| 14 | Clock speed distribution by price range | Histograms by price range | Almost no shift — clock speed says little |
| 15 | RAM vs price range | Scatter plot, coloured by price range | Near-linear ladder: price range rises with RAM |
| 16 | Battery power vs RAM by price range | Scatter plot, coloured by price range | Classes stack along the RAM axis; battery adds little |
| 17 | Boxplot — RAM by price range | Boxplot | Boxes barely overlap: medians 785 / 1,679 / 2,583 / 3,449 MB |
| 18 | Boxplot — battery power by price range | Boxplot | Boxes overlap heavily; medians rise only slightly |
| 19 | Group means by price range | Mean per feature, by price range | Biggest gaps: RAM +2,664 MB (class 3 vs 0), battery +296 mAh, px_width +373 px |
| 20 | Pair relationships | Pair plot (RAM, battery power, clock speed, px_height) | RAM separates the classes; the other three do not |
| 21 | 4G by price range | Crosstab + bar chart | 4G share is nearly flat across price ranges (49–55%) |
| 22 | Mean price range by 4G | Rate table and chart | 4G phones average 1.52 vs 1.48 without — no signal |
| 23 | Binary features by price range | Mean price range per binary value + chart | No binary feature moves the mean by more than 0.07 — none of them matter |
| 24 | RAM bands vs mean price range | Bands + rate table and chart | 0.08 (<1000 MB) → 0.85 (1000–2000) → 1.87 (2000–3000) → 2.82 (>3000) |
| 25 | Correlation of every feature with price range, ranked | Ranked table + bar chart | RAM +0.917, battery power +0.201, px_width +0.166, px_height +0.149; everything else below 0.05 |
| 26 | Battery power bands vs mean price range | Bands + rate table and chart | 1.27 (500–1000 mAh) → 1.45 (1000–1500) → 1.79 (1500–2000) — weak |
| 27 | Clock speed bands vs mean price range | Bands + rate table and chart | No monotone trend: 1.43 (0.5–1 GHz), 1.65 (1–1.5 GHz), 1.53 (1.5–2 GHz), 1.47 (2–3 GHz) |
| 28 | Pixel height bands vs mean price range | Bands + rate table and chart | 1.36 (<500) → 1.50 (500–1000) → 1.70 (1000–1500) → 2.07 (>1500) — weak |
| 29 | Internal memory bands vs mean price range | Bands + rate table and chart | Nearly flat: 1.46 (<16 GB), 1.42 (16–32 GB), 1.59 (32–48 GB), 1.54 (>48 GB) |
| 30 | Binary features by price range | Price-range rate per binary value + chart | Same story as EDA 23: binary features carry no signal |
**Main EDA conclusions:** RAM is the whole story — correlation +0.917 with price range, and the four classes separate almost cleanly along RAM alone (mean 785 / 1,679 / 2,583 / 3,449 MB). Battery power (+0.201) and screen resolution (+0.15–0.17) add a little; clock speed, cores, cameras, 3G/4G, Bluetooth, WiFi and touch screen carry essentially no signal. The balanced classes (500 each) mean plain accuracy is a fair metric here.
---
## 4. Models
| Step | Settings (exactly as the baseline) |
|---|---|
| Features | All 20 hardware features |
| Target | `price_range` (4 classes, 0–3) |
| Train / test split | 80/20, `random_state=116` → train 1,600, test 400 |
| Preprocessing | StandardScaler (fit on train, applied to test) |
| Model 1 | `SVC()` — defaults (RBF kernel, C=1.0) |
| Model 2 | `RandomForestClassifier(n_estimators=100)` — defaults otherwise; `random_state=42` added in this run because the baseline left it unset and the result changed between runs |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test set n=400, seed 116). The baseline notebook states no accuracy figure in its own text, so there is no claim to match — these are the verified numbers.
| Metric | SVM (verified) | Random Forest (verified) |
|---|---|---|
| Test accuracy | **0.8575 (343/400)** | **0.8475 (339/400)** |
| Train accuracy | 0.9856 | 1.0000 |
| Balanced accuracy | 0.8574 | 0.8476 |
| F1 (macro) | 0.8546 | 0.8434 |
| F1 (weighted) | 0.8590 | 0.8475 |
| ROC-AUC (macro, one-vs-rest) | — | 0.9726 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, SVM (test set, n=400):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = low cost | 0.90 | 0.90 | 0.90 | 93 |
| 1 = medium cost | 0.82 | 0.77 | 0.80 | 104 |
| 2 = high cost | 0.73 | 0.86 | 0.79 | 85 |
| 3 = very high cost | 0.96 | 0.90 | 0.93 | 118 |
Per-class results, Random Forest (test set, n=400):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = low cost | 0.87 | 0.96 | 0.91 | 93 |
| 1 = medium cost | 0.88 | 0.74 | 0.80 | 104 |
| 2 = high cost | 0.71 | 0.81 | 0.76 | 85 |
| 3 = very high cost | 0.92 | 0.88 | 0.90 | 118 |
Full table: `outputs/tables/classification_report.csv` (Random Forest).
The majority-class baseline (always predict the most common test class, 3) scores **0.2950** on the test set, so both models are far above chance. SVM beats Random Forest by 1 point (0.8575 vs 0.8475). Both models are weakest on the middle classes (1 and 2), where RAM ranges overlap most — class 2 precision is only 0.71–0.73 in both models.
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set, Random Forest)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_val_score` on the training set (n=1,600). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.8938 | 0.8844 | 0.8594 | 0.8875 | 0.8469 |
**Mean 0.8744, std 0.0180.** The CV mean (0.8744) sits above both test accuracies (0.8575 / 0.8475), so the test set was a slightly hard draw; ~0.87 is the more honest expectation for new phones.
### 6.2 Confusion matrix (test set, n=400; rows = true, columns = predicted)
SVM:
| | Pred 0 | Pred 1 | Pred 2 | Pred 3 |
|---|---|---|---|---|
| **True 0** | **84** | 9 | 0 | 0 |
| **True 1** | 9 | **80** | 15 | 0 |
| **True 2** | 0 | 8 | **73** | 4 |
| **True 3** | 0 | 0 | 12 | **106** |
Random Forest:
| | Pred 0 | Pred 1 | Pred 2 | Pred 3 |
|---|---|---|---|---|
| **True 0** | **89** | 4 | 0 | 0 |
| **True 1** | 13 | **77** | 14 | 0 |
| **True 2** | 0 | 7 | **69** | 9 |
| **True 3** | 0 | 0 | 14 | **104** |
Charts: `outputs/figures/confusion_matrix_svc.png`, `outputs/figures/confusion_matrix_rf.png`. Errors are almost all between neighbouring classes (0↔1, 1↔2, 2↔3) — no phone is ever misclassified by more than one price band, which fits a problem where the classes are ordered along RAM.
### 6.3 ROC-AUC (Random Forest, one-vs-rest, test set)
Macro ROC-AUC **0.9726**. Chart: `outputs/figures/roc_curve.png`. Clearly better than chance (0.5); the model ranks phones well in every class.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average F1 is 0.8546 for SVM and 0.8434 for Random Forest; weighted averages are 0.8590 and 0.8475.
### 6.5 Feature importance (Random Forest, impurity-based)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | RAM | 0.4653 |
| 2 | Battery power | 0.0739 |
| 3 | px_width | 0.0597 |
| 4 | px_height | 0.0561 |
| 5 | Mobile weight | 0.0403 |
RAM alone carries 47% of the total importance — nearly half the model is one feature. This agrees with EDA 25 (RAM correlation +0.917, everything else below +0.21).
### 6.6 Learning curve (Random Forest, F1 macro, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 106 | 1.0000 | 0.6867 |
| 346 | 1.0000 | 0.8138 |
| 586 | 1.0000 | 0.8446 |
| 826 | 1.0000 | 0.8620 |
| 1066 | 1.0000 | 0.8589 |
Training F1 is 1.0 at every size — the trees memorise the training data — while validation F1 rises from 0.69 to 0.86 and flattens after ~800 examples: more data of the same kind would add little. (This learning curve is extra validation added by this run; it does not change the model.)
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (29 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Price range bar chart (500 in each class) |
| `eda06_missing_values.png` | Missing values per column (none in any column) |
| `eda08_histograms.png` | Histograms of all 20 features |
| `eda09_boxplots.png` | Boxplots of all 20 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (21 × 21) |
| `eda12_ram_by_target.png` | RAM distribution by price range |
| `eda13_battery_power_by_target.png` | Battery power distribution by price range |
| `eda14_clock_speed_by_target.png` | Clock speed distribution by price range |
| `eda15_ram_vs_price_range.png` | RAM vs price range scatter |
| `eda16_battery_power_vs_ram.png` | Battery power vs RAM, coloured by price range |
| `eda17_ram_box_by_target.png` | Boxplot, RAM by price range |
| `eda18_battery_power_box_by_target.png` | Boxplot, battery power by price range |
| `eda20_pairplot.png` | Pair plot (RAM, battery power, clock speed, px_height) |
| `eda21_four_g_by_target.png` | Price range by 4G |
| `eda22_four_g_rate.png` | Mean price range by 4G |
| `eda23_binary_mean_price_range.png` | Mean price range by binary feature value |
| `eda24_ram_bands.png` | Mean price range by RAM band |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with price range |
| `eda26_battery_power_bands.png` | Mean price range by battery power band |
| `eda27_clock_speed_bands.png` | Mean price range by clock speed band |
| `eda28_px_height_bands.png` | Mean price range by pixel height band |
| `eda29_int_memory_bands.png` | Mean price range by internal memory band |
| `eda30_binary_by_target.png` | Price-range rate by binary feature value |
| `confusion_matrix.png` | Confusion matrix, Random Forest (test set, n=400) |
| `confusion_matrix_svc.png` | Confusion matrix, SVM (test set, n=400) |
| `confusion_matrix_rf.png` | Confusion matrix, Random Forest (test set, n=400) |
| `feature_importance.png` | Random Forest feature importance (top 20) |
| `roc_curve.png` | ROC curves, one-vs-rest, Random Forest (macro AUC 0.9726) |
| `learning_curve.png` | Learning curve, Random Forest (F1 macro) |
### Tables — `outputs/tables/` (23 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Price range counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_target.csv` | Mean per feature, by price range, with difference |
| `eda21_four_g_by_target.csv` | Crosstab of 4G × price range |
| `eda22_four_g_rate.csv` | Mean price range by 4G |
| `eda23_binary_mean_price_range.csv` | Mean price range by binary feature value |
| `eda24_ram_bands.csv` | Mean price range by RAM band |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with price range |
| `eda26_battery_power_bands.csv` | Mean price range by battery power band |
| `eda27_clock_speed_bands.csv` | Mean price range by clock speed band |
| `eda28_px_height_bands.csv` | Mean price range by pixel height band |
| `eda29_int_memory_bands.csv` | Mean price range by internal memory band |
| `eda30_binary_by_target.csv` | Price-range rate by binary feature value |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1 — both models |
| `cv_table.csv` | 5-fold CV accuracy per fold (training set, Random Forest) |
| `classification_report.csv` | Precision, recall, F1 per class (Random Forest) |
| `feature_importance.csv` | Random Forest feature importance |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `roc_auc.csv` | ROC-AUC (macro, one-vs-rest) for Random Forest |
| `unique_counts.csv` | Unique values per column |
### Other files in this folder
| File | Content |
|---|---|
| `mobile-price-classification.ipynb` | **The notebook** — 41 code cells, 0 markdown cells, executed, no errors |
| `data/train.csv`, `data/test.csv` | The dataset (2,000 labelled + 1,000 unlabelled rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **RAM dominates.** One feature carries 47% of the Random Forest importance and correlates +0.917 with the target — the model is close to a RAM lookup table, and its accuracy would collapse on phones where RAM does not track price (e.g. different markets or years).
2. **Random Forest seed was unset in the baseline.** The baseline called `RandomForestClassifier(n_estimators=100)` with no `random_state`, so its result changed between runs. This run fixes `random_state=42` to make the verified number stable; the model, features and split are otherwise identical.
3. **Single 400-row test set.** The CV mean (0.8744) sits above both test accuracies, so ~0.87 is the more honest expectation for new phones. A different 80/20 split changes the numbers.
4. **Overfitting.** Training accuracy is 1.0000 (Random Forest) and 0.9856 (SVM) while test accuracy is 0.85 — the models memorise the training phones. Regularisation or a simpler model was not tried, because the task was to verify the baseline, not improve it.
5. **The unlabelled test file is unused.** The baseline concatenates train and test, then drops the 1,000 unlabelled rows — the test file contributes nothing to the result. A real submission would need its labels.
6. **Synthetic, undated data.** The dataset is a synthetic teaching set with no source year or market, so the numbers do not transfer to real phone pricing.
7. **No calibration, no threshold tuning, no external test set.** No separate phone population was used to check the model.
8. **Not a pricing tool.** This is a learning / portfolio notebook. It must not be used to price phones or to make buying decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 45-mobile-price-classification
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
mobile-price-classification.ipynb \
--output mobile-price-classification.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/train.csv` and `data/test.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---
