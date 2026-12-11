# TEST — incremental value of variable blocks

Data: `data/processed/data_clean2_no_nan.csv` · 298 people · seeds [11, 23, 37, 41, 53] · random-search candidates per split: 10

## Protocol
TEST — incremental value of variable blocks for predicting SRQ-20 and UCLA-BR.

Nested predictor sets (src/teste/blocos.csv):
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

Blocks: B1 = 8 sociodemographic variables; B12 adds 20 objective habits; B123 adds 5 perceptions.

## SRQ-20 ≥ 7 (classification) — main metric: ROC-AUC

Mean ROC-AUC by block (rows: scenario and model):

|                            |    B1 |   B12 |   B123 |
|:---------------------------|------:|------:|-------:|
| ('period', 'CatBoost')     | 0.673 | 0.652 |  0.706 |
| ('period', 'LightGBM')     | 0.705 | 0.622 |  0.739 |
| ('period', 'Linear')       | 0.721 | 0.718 |  0.773 |
| ('period', 'MLP')          | 0.687 | 0.617 |  0.741 |
| ('period', 'RandomForest') | 0.707 | 0.676 |  0.753 |
| ('period', 'TabPFN')       | 0.706 | 0.719 |  0.762 |
| ('period', 'XGBoost')      | 0.713 | 0.642 |  0.716 |
| ('random', 'CatBoost')     | 0.664 | 0.662 |  0.75  |
| ('random', 'LightGBM')     | 0.657 | 0.638 |  0.746 |
| ('random', 'Linear')       | 0.703 | 0.709 |  0.782 |
| ('random', 'MLP')          | 0.639 | 0.654 |  0.734 |
| ('random', 'RandomForest') | 0.68  | 0.686 |  0.771 |
| ('random', 'TabPFN')       | 0.685 | 0.709 |  0.785 |
| ('random', 'XGBoost')      | 0.674 | 0.663 |  0.752 |
| ('state', 'CatBoost')      | 0.652 | 0.64  |  0.709 |
| ('state', 'LightGBM')      | 0.667 | 0.657 |  0.719 |
| ('state', 'Linear')        | 0.711 | 0.694 |  0.772 |
| ('state', 'MLP')           | 0.64  | 0.677 |  0.638 |
| ('state', 'RandomForest')  | 0.685 | 0.691 |  0.75  |
| ('state', 'TabPFN')        | 0.695 | 0.678 |  0.76  |
| ('state', 'XGBoost')       | 0.664 | 0.682 |  0.753 |

![ROC-AUC by block](../figures/base_nova/srq_by_block.png)

Gain of each step (difference in ROC-AUC, paired on the same splits; 95% bootstrap interval only for the 25 random splits):

| scenario   | model        | step               |   gain |   ci_low |   ci_high | splits_improved   |
|:-----------|:-------------|:-------------------|-------:|---------:|----------:|:------------------|
| period     | CatBoost     | + objective habits | -0.02  |  nan     |   nan     | 0/2               |
| period     | CatBoost     | + perceptions      |  0.054 |  nan     |   nan     | 2/2               |
| period     | LightGBM     | + objective habits | -0.083 |  nan     |   nan     | 0/2               |
| period     | LightGBM     | + perceptions      |  0.116 |  nan     |   nan     | 2/2               |
| period     | Linear       | + objective habits | -0.003 |  nan     |   nan     | 1/2               |
| period     | Linear       | + perceptions      |  0.056 |  nan     |   nan     | 2/2               |
| period     | MLP          | + objective habits | -0.071 |  nan     |   nan     | 0/2               |
| period     | MLP          | + perceptions      |  0.124 |  nan     |   nan     | 2/2               |
| period     | RandomForest | + objective habits | -0.031 |  nan     |   nan     | 0/2               |
| period     | RandomForest | + perceptions      |  0.077 |  nan     |   nan     | 2/2               |
| period     | TabPFN       | + objective habits |  0.013 |  nan     |   nan     | 1/2               |
| period     | TabPFN       | + perceptions      |  0.043 |  nan     |   nan     | 2/2               |
| period     | XGBoost      | + objective habits | -0.072 |  nan     |   nan     | 0/2               |
| period     | XGBoost      | + perceptions      |  0.075 |  nan     |   nan     | 2/2               |
| random     | CatBoost     | + objective habits | -0.002 |   -0.019 |     0.014 | 13/25             |
| random     | CatBoost     | + perceptions      |  0.088 |    0.066 |     0.11  | 23/25             |
| random     | LightGBM     | + objective habits | -0.019 |   -0.039 |     0.001 | 7/25              |
| random     | LightGBM     | + perceptions      |  0.108 |    0.083 |     0.131 | 24/25             |
| random     | Linear       | + objective habits |  0.005 |   -0.013 |     0.024 | 15/25             |
| random     | Linear       | + perceptions      |  0.073 |    0.057 |     0.088 | 23/25             |
| random     | MLP          | + objective habits |  0.015 |   -0.021 |     0.05  | 16/25             |
| random     | MLP          | + perceptions      |  0.08  |    0.039 |     0.123 | 19/25             |
| random     | RandomForest | + objective habits |  0.005 |   -0.008 |     0.02  | 15/25             |
| random     | RandomForest | + perceptions      |  0.085 |    0.071 |     0.098 | 24/25             |
| random     | TabPFN       | + objective habits |  0.023 |    0.006 |     0.042 | 18/25             |
| random     | TabPFN       | + perceptions      |  0.077 |    0.057 |     0.095 | 23/25             |
| random     | XGBoost      | + objective habits | -0.011 |   -0.027 |     0.005 | 10/25             |
| random     | XGBoost      | + perceptions      |  0.089 |    0.071 |     0.106 | 24/25             |
| state      | CatBoost     | + objective habits | -0.013 |  nan     |   nan     | 0/2               |
| state      | CatBoost     | + perceptions      |  0.069 |  nan     |   nan     | 2/2               |
| state      | LightGBM     | + objective habits | -0.01  |  nan     |   nan     | 1/2               |
| state      | LightGBM     | + perceptions      |  0.062 |  nan     |   nan     | 2/2               |
| state      | Linear       | + objective habits | -0.017 |  nan     |   nan     | 0/2               |
| state      | Linear       | + perceptions      |  0.079 |  nan     |   nan     | 2/2               |
| state      | MLP          | + objective habits |  0.037 |  nan     |   nan     | 1/2               |
| state      | MLP          | + perceptions      | -0.039 |  nan     |   nan     | 1/2               |
| state      | RandomForest | + objective habits |  0.006 |  nan     |   nan     | 1/2               |
| state      | RandomForest | + perceptions      |  0.059 |  nan     |   nan     | 2/2               |
| state      | TabPFN       | + objective habits | -0.017 |  nan     |   nan     | 1/2               |
| state      | TabPFN       | + perceptions      |  0.081 |  nan     |   nan     | 2/2               |
| state      | XGBoost      | + objective habits |  0.017 |  nan     |   nan     | 2/2               |
| state      | XGBoost      | + perceptions      |  0.071 |  nan     |   nan     | 2/2               |

### Model comparison on the full model (B123)

Friedman test across models (25 random splits, ROC-AUC): chi2 = 55.79, p = 0.0000. Best mean: **TabPFN**. Paired Wilcoxon, Holm-corrected:

| comparison             |   mean_diff |   wilcoxon_p |   holm_p |
|:-----------------------|------------:|-------------:|---------:|
| TabPFN vs CatBoost     |      0.0354 |       0      |   0      |
| TabPFN vs LightGBM     |      0.0395 |       0.0002 |   0.0007 |
| TabPFN vs Linear       |      0.0038 |       0.4195 |   0.4195 |
| TabPFN vs MLP          |      0.0517 |       0.0002 |   0.0007 |
| TabPFN vs RandomForest |      0.0145 |       0.0003 |   0.0007 |
| TabPFN vs XGBoost      |      0.0335 |       0      |   0      |

Composite index (mean rank over roc_auc, balanced_accuracy, f1, brier; 1 = best):

| model        |   period |   random |   state |
|:-------------|---------:|---------:|--------:|
| CatBoost     |     7    |     4.75 |    6.25 |
| LightGBM     |     4.75 |     5    |    5    |
| Linear       |     2.75 |     4.25 |    2.5  |
| MLP          |     4.75 |     6.5  |    6.75 |
| RandomForest |     2.75 |     2.5  |    3.25 |
| TabPFN       |     2.25 |     1    |    1.75 |
| XGBoost      |     3.75 |     4    |    2.5  |

## UCLA-BR loneliness score (regression) — main metric: R²

Mean R² by block (rows: scenario and model):

|                            |     B1 |    B12 |   B123 |
|:---------------------------|-------:|-------:|-------:|
| ('period', 'CatBoost')     |  0.038 | -0.049 |  0.067 |
| ('period', 'LightGBM')     |  0.028 | -0.009 |  0.066 |
| ('period', 'Linear')       |  0.002 |  0.009 |  0.056 |
| ('period', 'MLP')          | -0.036 | -0.235 | -0.1   |
| ('period', 'RandomForest') |  0.04  | -0.009 |  0.083 |
| ('period', 'TabPFN')       |  0.007 | -0.008 |  0.098 |
| ('period', 'XGBoost')      |  0.014 | -0.03  |  0.092 |
| ('random', 'CatBoost')     |  0.016 |  0.001 |  0.119 |
| ('random', 'LightGBM')     |  0.016 | -0.005 |  0.101 |
| ('random', 'Linear')       | -0     |  0     |  0.111 |
| ('random', 'MLP')          | -0.069 | -0.126 |  0.028 |
| ('random', 'RandomForest') |  0.024 |  0.019 |  0.127 |
| ('random', 'TabPFN')       | -0.011 | -0.022 |  0.113 |
| ('random', 'XGBoost')      |  0.011 |  0.004 |  0.113 |
| ('state', 'CatBoost')      |  0.038 | -0.042 |  0.039 |
| ('state', 'LightGBM')      |  0.019 | -0.001 |  0.015 |
| ('state', 'Linear')        | -0.007 | -0.013 |  0.008 |
| ('state', 'MLP')           | -0.056 | -0.269 | -0.156 |
| ('state', 'RandomForest')  |  0.04  |  0.016 |  0.072 |
| ('state', 'TabPFN')        |  0.007 | -0.003 |  0.046 |
| ('state', 'XGBoost')       |  0.04  |  0.021 |  0.061 |

![R² by block](../figures/base_nova/ucla_by_block.png)

Gain of each step (difference in R², paired on the same splits; 95% bootstrap interval only for the 25 random splits):

| scenario   | model        | step               |   gain |   ci_low |   ci_high | splits_improved   |
|:-----------|:-------------|:-------------------|-------:|---------:|----------:|:------------------|
| period     | CatBoost     | + objective habits | -0.087 |  nan     |   nan     | 0/2               |
| period     | CatBoost     | + perceptions      |  0.116 |  nan     |   nan     | 2/2               |
| period     | LightGBM     | + objective habits | -0.038 |  nan     |   nan     | 0/2               |
| period     | LightGBM     | + perceptions      |  0.076 |  nan     |   nan     | 2/2               |
| period     | Linear       | + objective habits |  0.007 |  nan     |   nan     | 2/2               |
| period     | Linear       | + perceptions      |  0.047 |  nan     |   nan     | 2/2               |
| period     | MLP          | + objective habits | -0.199 |  nan     |   nan     | 0/2               |
| period     | MLP          | + perceptions      |  0.135 |  nan     |   nan     | 1/2               |
| period     | RandomForest | + objective habits | -0.048 |  nan     |   nan     | 0/2               |
| period     | RandomForest | + perceptions      |  0.092 |  nan     |   nan     | 2/2               |
| period     | TabPFN       | + objective habits | -0.015 |  nan     |   nan     | 0/2               |
| period     | TabPFN       | + perceptions      |  0.107 |  nan     |   nan     | 2/2               |
| period     | XGBoost      | + objective habits | -0.044 |  nan     |   nan     | 0/2               |
| period     | XGBoost      | + perceptions      |  0.122 |  nan     |   nan     | 2/2               |
| random     | CatBoost     | + objective habits | -0.015 |   -0.036 |     0.006 | 9/25              |
| random     | CatBoost     | + perceptions      |  0.118 |    0.087 |     0.147 | 22/25             |
| random     | LightGBM     | + objective habits | -0.021 |   -0.037 |    -0.003 | 7/25              |
| random     | LightGBM     | + perceptions      |  0.106 |    0.065 |     0.145 | 21/25             |
| random     | Linear       | + objective habits |  0     |   -0.017 |     0.015 | 16/25             |
| random     | Linear       | + perceptions      |  0.11  |    0.087 |     0.132 | 24/25             |
| random     | MLP          | + objective habits | -0.057 |   -0.107 |    -0.008 | 9/25              |
| random     | MLP          | + perceptions      |  0.154 |    0.104 |     0.206 | 22/25             |
| random     | RandomForest | + objective habits | -0.005 |   -0.016 |     0.007 | 10/25             |
| random     | RandomForest | + perceptions      |  0.108 |    0.078 |     0.135 | 24/25             |
| random     | TabPFN       | + objective habits | -0.012 |   -0.019 |    -0.004 | 4/25              |
| random     | TabPFN       | + perceptions      |  0.135 |    0.096 |     0.173 | 22/25             |
| random     | XGBoost      | + objective habits | -0.007 |   -0.025 |     0.01  | 13/25             |
| random     | XGBoost      | + perceptions      |  0.109 |    0.077 |     0.141 | 23/25             |
| state      | CatBoost     | + objective habits | -0.08  |  nan     |   nan     | 0/2               |
| state      | CatBoost     | + perceptions      |  0.081 |  nan     |   nan     | 2/2               |
| state      | LightGBM     | + objective habits | -0.02  |  nan     |   nan     | 0/2               |
| state      | LightGBM     | + perceptions      |  0.016 |  nan     |   nan     | 1/2               |
| state      | Linear       | + objective habits | -0.006 |  nan     |   nan     | 1/2               |
| state      | Linear       | + perceptions      |  0.021 |  nan     |   nan     | 1/2               |
| state      | MLP          | + objective habits | -0.213 |  nan     |   nan     | 0/2               |
| state      | MLP          | + perceptions      |  0.113 |  nan     |   nan     | 2/2               |
| state      | RandomForest | + objective habits | -0.024 |  nan     |   nan     | 1/2               |
| state      | RandomForest | + perceptions      |  0.056 |  nan     |   nan     | 2/2               |
| state      | TabPFN       | + objective habits | -0.01  |  nan     |   nan     | 0/2               |
| state      | TabPFN       | + perceptions      |  0.05  |  nan     |   nan     | 2/2               |
| state      | XGBoost      | + objective habits | -0.019 |  nan     |   nan     | 0/2               |
| state      | XGBoost      | + perceptions      |  0.04  |  nan     |   nan     | 1/2               |

### Model comparison on the full model (B123)

Friedman test across models (25 random splits, R²): chi2 = 28.35, p = 0.0001. Best mean: **RandomForest**. Paired Wilcoxon, Holm-corrected:

| comparison               |   mean_diff |   wilcoxon_p |   holm_p |
|:-------------------------|------------:|-------------:|---------:|
| RandomForest vs CatBoost |      0.0076 |       0.173  |   0.5189 |
| RandomForest vs LightGBM |      0.0255 |       0.0626 |   0.2579 |
| RandomForest vs Linear   |      0.0162 |       0.173  |   0.5189 |
| RandomForest vs MLP      |      0.0988 |       0.0001 |   0.0005 |
| RandomForest vs TabPFN   |      0.0141 |       0.2411 |   0.5189 |
| RandomForest vs XGBoost  |      0.0138 |       0.0516 |   0.2579 |

Composite index (mean rank over r2, rmse, mae; 1 = best):

| model        |   period |   random |   state |
|:-------------|---------:|---------:|--------:|
| CatBoost     |     4    |     1.67 |    4    |
| LightGBM     |     5    |     5.67 |    5.33 |
| Linear       |     6    |     4.67 |    5.67 |
| MLP          |     7    |     7    |    7    |
| RandomForest |     3    |     1.33 |    1    |
| TabPFN       |     1.33 |     4.33 |    3    |
| XGBoost      |     1.67 |     3.33 |    2    |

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
