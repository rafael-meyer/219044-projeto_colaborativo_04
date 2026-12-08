# TEST — incremental value of variable blocks

Data: `data/processed/data_clean.csv` · 302 people · seeds [11, 23, 37, 41, 53] · random-search candidates per split: 10

## Protocol
TEST — incremental value of variable blocks for predicting SRQ-20 and UCLA-BR.

Nested predictor sets (teste/blocos.csv):
  B1 = sociodemographic; B12 = B1 + objective habits; B123 = B12 + perceptions.
Targets:
  srq  -> classification, target_cmd (SRQ-20 >= 7); metrics ROC-AUC, balanced accuracy, F1, Brier;
  ucla -> regression, ucla_score (0-60); metrics R2, RMSE, MAE (no MAPE: the score has zeros).
Neither scale is ever a predictor.
Validation (same splits for every block, model and target):
  random: stratified 5-fold x 5 seeds (25 splits; stratified on target_cmd);
  state:  SP -> other states and the reverse; period: Mar-Apr 2020 -> May 2020+ and the reverse.
Baselines are tuned inside each training set only (randomized search, inner 3-fold).
Missing predictors are imputed with the training-fold median. Output: one JSON with splits,
predictions, true values and per-split metrics.

Blocks: B1 = 9 sociodemographic variables; B12 adds 20 objective habits; B123 adds 5 perceptions.

## SRQ-20 ≥ 7 (classification) — main metric: ROC-AUC

Mean ROC-AUC by block (rows: scenario and model):

|                            |    B1 |   B12 |   B123 |
|:---------------------------|------:|------:|-------:|
| ('period', 'CatBoost')     | 0.693 | 0.658 |  0.732 |
| ('period', 'LightGBM')     | 0.696 | 0.649 |  0.72  |
| ('period', 'Linear')       | 0.703 | 0.706 |  0.765 |
| ('period', 'MLP')          | 0.661 | 0.612 |  0.659 |
| ('period', 'RandomForest') | 0.677 | 0.704 |  0.747 |
| ('period', 'TabPFN')       | 0.72  | 0.709 |  0.742 |
| ('period', 'XGBoost')      | 0.698 | 0.67  |  0.722 |
| ('random', 'CatBoost')     | 0.672 | 0.671 |  0.753 |
| ('random', 'LightGBM')     | 0.657 | 0.655 |  0.749 |
| ('random', 'Linear')       | 0.703 | 0.706 |  0.785 |
| ('random', 'MLP')          | 0.662 | 0.656 |  0.738 |
| ('random', 'RandomForest') | 0.675 | 0.69  |  0.762 |
| ('random', 'TabPFN')       | 0.696 | 0.706 |  0.778 |
| ('random', 'XGBoost')      | 0.665 | 0.653 |  0.754 |
| ('state', 'CatBoost')      | 0.618 | 0.684 |  0.72  |
| ('state', 'LightGBM')      | 0.668 | 0.645 |  0.718 |
| ('state', 'Linear')        | 0.696 | 0.672 |  0.766 |
| ('state', 'MLP')           | 0.648 | 0.644 |  0.722 |
| ('state', 'RandomForest')  | 0.677 | 0.674 |  0.736 |
| ('state', 'TabPFN')        | 0.681 | 0.677 |  0.753 |
| ('state', 'XGBoost')       | 0.668 | 0.65  |  0.716 |

![ROC-AUC by block](../figures/teste/srq_by_block.png)

Gain of each step (difference in ROC-AUC, paired on the same splits; 95% bootstrap interval only for the 25 random splits):

| scenario   | model        | step               |   gain |   ci_low |   ci_high | splits_improved   |
|:-----------|:-------------|:-------------------|-------:|---------:|----------:|:------------------|
| period     | CatBoost     | + objective habits | -0.035 |  nan     |   nan     | 0/2               |
| period     | CatBoost     | + perceptions      |  0.075 |  nan     |   nan     | 2/2               |
| period     | LightGBM     | + objective habits | -0.047 |  nan     |   nan     | 0/2               |
| period     | LightGBM     | + perceptions      |  0.07  |  nan     |   nan     | 2/2               |
| period     | Linear       | + objective habits |  0.003 |  nan     |   nan     | 1/2               |
| period     | Linear       | + perceptions      |  0.059 |  nan     |   nan     | 2/2               |
| period     | MLP          | + objective habits | -0.049 |  nan     |   nan     | 1/2               |
| period     | MLP          | + perceptions      |  0.047 |  nan     |   nan     | 2/2               |
| period     | RandomForest | + objective habits |  0.027 |  nan     |   nan     | 1/2               |
| period     | RandomForest | + perceptions      |  0.043 |  nan     |   nan     | 2/2               |
| period     | TabPFN       | + objective habits | -0.011 |  nan     |   nan     | 0/2               |
| period     | TabPFN       | + perceptions      |  0.033 |  nan     |   nan     | 2/2               |
| period     | XGBoost      | + objective habits | -0.028 |  nan     |   nan     | 1/2               |
| period     | XGBoost      | + perceptions      |  0.052 |  nan     |   nan     | 2/2               |
| random     | CatBoost     | + objective habits | -0     |   -0.019 |     0.018 | 16/25             |
| random     | CatBoost     | + perceptions      |  0.081 |    0.06  |     0.102 | 23/25             |
| random     | LightGBM     | + objective habits | -0.002 |   -0.02  |     0.017 | 13/25             |
| random     | LightGBM     | + perceptions      |  0.094 |    0.073 |     0.116 | 24/25             |
| random     | Linear       | + objective habits |  0.003 |   -0.015 |     0.02  | 15/25             |
| random     | Linear       | + perceptions      |  0.079 |    0.062 |     0.095 | 23/25             |
| random     | MLP          | + objective habits | -0.007 |   -0.041 |     0.027 | 11/25             |
| random     | MLP          | + perceptions      |  0.082 |    0.051 |     0.112 | 22/25             |
| random     | RandomForest | + objective habits |  0.015 |    0.001 |     0.027 | 18/25             |
| random     | RandomForest | + perceptions      |  0.072 |    0.054 |     0.09  | 23/25             |
| random     | TabPFN       | + objective habits |  0.011 |   -0.003 |     0.022 | 17/25             |
| random     | TabPFN       | + perceptions      |  0.072 |    0.051 |     0.091 | 23/25             |
| random     | XGBoost      | + objective habits | -0.012 |   -0.029 |     0.006 | 10/25             |
| random     | XGBoost      | + perceptions      |  0.101 |    0.078 |     0.125 | 24/25             |
| state      | CatBoost     | + objective habits |  0.066 |  nan     |   nan     | 2/2               |
| state      | CatBoost     | + perceptions      |  0.036 |  nan     |   nan     | 2/2               |
| state      | LightGBM     | + objective habits | -0.024 |  nan     |   nan     | 0/2               |
| state      | LightGBM     | + perceptions      |  0.073 |  nan     |   nan     | 2/2               |
| state      | Linear       | + objective habits | -0.024 |  nan     |   nan     | 0/2               |
| state      | Linear       | + perceptions      |  0.094 |  nan     |   nan     | 2/2               |
| state      | MLP          | + objective habits | -0.004 |  nan     |   nan     | 0/2               |
| state      | MLP          | + perceptions      |  0.078 |  nan     |   nan     | 2/2               |
| state      | RandomForest | + objective habits | -0.002 |  nan     |   nan     | 1/2               |
| state      | RandomForest | + perceptions      |  0.062 |  nan     |   nan     | 2/2               |
| state      | TabPFN       | + objective habits | -0.004 |  nan     |   nan     | 1/2               |
| state      | TabPFN       | + perceptions      |  0.076 |  nan     |   nan     | 2/2               |
| state      | XGBoost      | + objective habits | -0.018 |  nan     |   nan     | 1/2               |
| state      | XGBoost      | + perceptions      |  0.066 |  nan     |   nan     | 2/2               |

### Model comparison on the full model (B123)

Friedman test across models (25 random splits, ROC-AUC): chi2 = 54.87, p = 0.0000. Best mean: **Linear**. Paired Wilcoxon, Holm-corrected:

| comparison             |   mean_diff |   wilcoxon_p |   holm_p |
|:-----------------------|------------:|-------------:|---------:|
| Linear vs CatBoost     |      0.0324 |       0      |   0      |
| Linear vs LightGBM     |      0.0361 |       0      |   0.0001 |
| Linear vs MLP          |      0.0474 |       0      |   0.0001 |
| Linear vs RandomForest |      0.0232 |       0.0001 |   0.0001 |
| Linear vs TabPFN       |      0.0074 |       0.3194 |   0.3194 |
| Linear vs XGBoost      |      0.0309 |       0      |   0.0001 |

Composite index (mean rank over roc_auc, balanced_accuracy, f1, brier; 1 = best):

| model        |   period |   random |   state |
|:-------------|---------:|---------:|--------:|
| CatBoost     |     3.75 |     4.75 |    5.5  |
| LightGBM     |     5.5  |     6    |    5.75 |
| Linear       |     1.75 |     3.25 |    1    |
| MLP          |     7    |     6.25 |    4.5  |
| RandomForest |     2.25 |     2.75 |    2.5  |
| TabPFN       |     2.25 |     1.5  |    3    |
| XGBoost      |     5.5  |     3.5  |    5.75 |

## UCLA-BR loneliness score (regression) — main metric: R²

Mean R² by block (rows: scenario and model):

|                            |     B1 |    B12 |   B123 |
|:---------------------------|-------:|-------:|-------:|
| ('period', 'CatBoost')     |  0.011 | -0.015 |  0.048 |
| ('period', 'LightGBM')     |  0.004 | -0.006 |  0.072 |
| ('period', 'Linear')       | -0.018 | -0.023 |  0.063 |
| ('period', 'MLP')          | -0.065 | -0.191 |  0.026 |
| ('period', 'RandomForest') |  0.023 |  0.011 |  0.078 |
| ('period', 'TabPFN')       |  0.003 | -0.014 |  0.097 |
| ('period', 'XGBoost')      | -0.001 | -0.014 |  0.088 |
| ('random', 'CatBoost')     | -0.005 | -0.011 |  0.112 |
| ('random', 'LightGBM')     | -0.012 | -0.027 |  0.102 |
| ('random', 'Linear')       | -0.012 | -0.011 |  0.103 |
| ('random', 'MLP')          | -0.072 | -0.148 |  0.022 |
| ('random', 'RandomForest') |  0.002 |  0.006 |  0.133 |
| ('random', 'TabPFN')       | -0.016 | -0.028 |  0.12  |
| ('random', 'XGBoost')      | -0.013 | -0.012 |  0.114 |
| ('state', 'CatBoost')      |  0.023 | -0.002 |  0.051 |
| ('state', 'LightGBM')      |  0.023 |  0.007 | -0.005 |
| ('state', 'Linear')        | -0.015 | -0.017 | -0.003 |
| ('state', 'MLP')           | -0.078 | -0.397 | -0.162 |
| ('state', 'RandomForest')  |  0.026 |  0.001 |  0.065 |
| ('state', 'TabPFN')        |  0.001 | -0.022 |  0.017 |
| ('state', 'XGBoost')       |  0.007 | -0.002 | -0.017 |

![R² by block](../figures/teste/ucla_by_block.png)

Gain of each step (difference in R², paired on the same splits; 95% bootstrap interval only for the 25 random splits):

| scenario   | model        | step               |   gain |   ci_low |   ci_high | splits_improved   |
|:-----------|:-------------|:-------------------|-------:|---------:|----------:|:------------------|
| period     | CatBoost     | + objective habits | -0.026 |  nan     |   nan     | 0/2               |
| period     | CatBoost     | + perceptions      |  0.063 |  nan     |   nan     | 2/2               |
| period     | LightGBM     | + objective habits | -0.01  |  nan     |   nan     | 1/2               |
| period     | LightGBM     | + perceptions      |  0.078 |  nan     |   nan     | 2/2               |
| period     | Linear       | + objective habits | -0.005 |  nan     |   nan     | 1/2               |
| period     | Linear       | + perceptions      |  0.086 |  nan     |   nan     | 2/2               |
| period     | MLP          | + objective habits | -0.126 |  nan     |   nan     | 0/2               |
| period     | MLP          | + perceptions      |  0.217 |  nan     |   nan     | 2/2               |
| period     | RandomForest | + objective habits | -0.012 |  nan     |   nan     | 0/2               |
| period     | RandomForest | + perceptions      |  0.067 |  nan     |   nan     | 2/2               |
| period     | TabPFN       | + objective habits | -0.017 |  nan     |   nan     | 0/2               |
| period     | TabPFN       | + perceptions      |  0.111 |  nan     |   nan     | 2/2               |
| period     | XGBoost      | + objective habits | -0.013 |  nan     |   nan     | 0/2               |
| period     | XGBoost      | + perceptions      |  0.102 |  nan     |   nan     | 2/2               |
| random     | CatBoost     | + objective habits | -0.006 |   -0.036 |     0.017 | 16/25             |
| random     | CatBoost     | + perceptions      |  0.123 |    0.105 |     0.141 | 25/25             |
| random     | LightGBM     | + objective habits | -0.015 |   -0.032 |     0.001 | 12/25             |
| random     | LightGBM     | + perceptions      |  0.129 |    0.1   |     0.156 | 24/25             |
| random     | Linear       | + objective habits |  0.001 |   -0.017 |     0.018 | 16/25             |
| random     | Linear       | + perceptions      |  0.114 |    0.081 |     0.139 | 23/25             |
| random     | MLP          | + objective habits | -0.076 |   -0.129 |    -0.02  | 6/25              |
| random     | MLP          | + perceptions      |  0.171 |    0.125 |     0.216 | 23/25             |
| random     | RandomForest | + objective habits |  0.003 |   -0.018 |     0.02  | 15/25             |
| random     | RandomForest | + perceptions      |  0.127 |    0.11  |     0.145 | 25/25             |
| random     | TabPFN       | + objective habits | -0.012 |   -0.024 |    -0.003 | 7/25              |
| random     | TabPFN       | + perceptions      |  0.148 |    0.121 |     0.175 | 24/25             |
| random     | XGBoost      | + objective habits |  0.001 |   -0.021 |     0.02  | 15/25             |
| random     | XGBoost      | + perceptions      |  0.126 |    0.107 |     0.146 | 25/25             |
| state      | CatBoost     | + objective habits | -0.025 |  nan     |   nan     | 0/2               |
| state      | CatBoost     | + perceptions      |  0.053 |  nan     |   nan     | 2/2               |
| state      | LightGBM     | + objective habits | -0.016 |  nan     |   nan     | 0/2               |
| state      | LightGBM     | + perceptions      | -0.011 |  nan     |   nan     | 1/2               |
| state      | Linear       | + objective habits | -0.002 |  nan     |   nan     | 1/2               |
| state      | Linear       | + perceptions      |  0.014 |  nan     |   nan     | 1/2               |
| state      | MLP          | + objective habits | -0.319 |  nan     |   nan     | 0/2               |
| state      | MLP          | + perceptions      |  0.235 |  nan     |   nan     | 2/2               |
| state      | RandomForest | + objective habits | -0.024 |  nan     |   nan     | 0/2               |
| state      | RandomForest | + perceptions      |  0.064 |  nan     |   nan     | 2/2               |
| state      | TabPFN       | + objective habits | -0.022 |  nan     |   nan     | 0/2               |
| state      | TabPFN       | + perceptions      |  0.039 |  nan     |   nan     | 2/2               |
| state      | XGBoost      | + objective habits | -0.01  |  nan     |   nan     | 1/2               |
| state      | XGBoost      | + perceptions      | -0.015 |  nan     |   nan     | 1/2               |

### Model comparison on the full model (B123)

Friedman test across models (25 random splits, R²): chi2 = 24.65, p = 0.0004. Best mean: **RandomForest**. Paired Wilcoxon, Holm-corrected:

| comparison               |   mean_diff |   wilcoxon_p |   holm_p |
|:-------------------------|------------:|-------------:|---------:|
| RandomForest vs CatBoost |      0.0209 |       0.0219 |   0.0657 |
| RandomForest vs LightGBM |      0.0307 |       0.0034 |   0.0171 |
| RandomForest vs Linear   |      0.0299 |       0.0626 |   0.1253 |
| RandomForest vs MLP      |      0.1105 |       0      |   0.0001 |
| RandomForest vs TabPFN   |      0.0127 |       0.2752 |   0.2752 |
| RandomForest vs XGBoost  |      0.0192 |       0.0038 |   0.0171 |

Composite index (mean rank over r2, rmse, mae; 1 = best):

| model        |   period |   random |   state |
|:-------------|---------:|---------:|--------:|
| CatBoost     |     6.33 |     3    |    2    |
| LightGBM     |     3.67 |     6    |    5.33 |
| Linear       |     5    |     5    |    3.67 |
| MLP          |     6.67 |     7    |    7    |
| RandomForest |     3.33 |     1    |    1    |
| TabPFN       |     1.33 |     2.67 |    3.33 |
| XGBoost      |     1.67 |     3.33 |    5.67 |

## How to read
- **Gain** is how much the main metric changes when a block is added, on the same test sets. A gain whose interval contains 0 is not distinguishable from no gain.
- **splits_improved** counts in how many test sets the larger model did better.
- **state** and **period** have only 2 splits each, so they show direction, not certainty.

## Foundation models
TabPFN v2 (official Prior-Labs weights, tabpfn 2.1.3) is included without tuning. TabICL and CARTE are not: their weights could not be downloaded in the execution environment, and CARTE relies on text embeddings of column names, which here are short codes with no free text. This is stated as a limitation.

## Caveats
- The 25 random splits overlap (repeated CV), so the bootstrap intervals are optimistic.
- Perceptions (dissatisfaction, anxiety when offline, sadness at the end of a series) are close to symptoms; a large gain from that block may partly reflect overlap with the outcome rather than predictive value of habits.
- Cross-sectional data: associations, not causes.
