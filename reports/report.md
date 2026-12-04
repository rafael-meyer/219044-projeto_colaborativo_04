# Model comparison report

Data: `data/data.csv` · target: `target_cmd` · 302 rows · 35 predictors · seeds [11, 23, 37, 41, 53]

## Protocol
Run the model comparison protocol and save everything to JSON.

Protocol (classification, target = common mental disorder, SRQ-20 >= 7):
- random: stratified 5-fold CV with shuffling, repeated with five distinct seeds (25 test splits);
- state: train on Sao Paulo, test on other states, and the reverse (2 splits);
- period: train on Mar-Apr 2020, test on May 2020 onward, and the reverse (2 splits).
Baselines are tuned inside each training set only (randomized search, inner stratified 3-fold CV,
ROC-AUC). Missing predictor values are imputed with the training-fold median.
Foundation models (TabPFN v2, TabICL) run without tuning when installed (--foundation).
Metrics per split: ROC-AUC, balanced accuracy, F1, Brier score.

## Mean metrics by scenario
ROC-AUC, balanced accuracy and F1: higher is better. Brier score: lower is better.

|                            |   roc_auc |   balanced_accuracy |    f1 |   brier |
|:---------------------------|----------:|--------------------:|------:|--------:|
| ('period', 'CatBoost')     |     0.802 |               0.737 | 0.747 |   0.191 |
| ('period', 'LightGBM')     |     0.804 |               0.73  | 0.754 |   0.188 |
| ('period', 'LogReg')       |     0.808 |               0.721 | 0.742 |   0.178 |
| ('period', 'MLP')          |     0.771 |               0.678 | 0.697 |   0.198 |
| ('period', 'RandomForest') |     0.803 |               0.706 | 0.732 |   0.183 |
| ('period', 'XGBoost')      |     0.797 |               0.712 | 0.734 |   0.186 |
| ('random', 'CatBoost')     |     0.822 |               0.734 | 0.754 |   0.181 |
| ('random', 'LightGBM')     |     0.818 |               0.724 | 0.749 |   0.186 |
| ('random', 'LogReg')       |     0.838 |               0.717 | 0.76  |   0.189 |
| ('random', 'MLP')          |     0.776 |               0.675 | 0.715 |   0.204 |
| ('random', 'RandomForest') |     0.829 |               0.731 | 0.752 |   0.178 |
| ('random', 'XGBoost')      |     0.821 |               0.724 | 0.75  |   0.183 |
| ('state', 'CatBoost')      |     0.805 |               0.721 | 0.752 |   0.192 |
| ('state', 'LightGBM')      |     0.801 |               0.725 | 0.759 |   0.188 |
| ('state', 'LogReg')        |     0.817 |               0.719 | 0.765 |   0.185 |
| ('state', 'MLP')           |     0.724 |               0.632 | 0.699 |   0.217 |
| ('state', 'RandomForest')  |     0.81  |               0.715 | 0.747 |   0.181 |
| ('state', 'XGBoost')       |     0.795 |               0.728 | 0.752 |   0.184 |

![ROC-AUC by scenario](figures/auc_by_scenario.png)

## Composite index
Mean rank of each model over the four metrics within a scenario (1 = best). It summarises the table above; it is not a statistical test.

|                            |   composite_rank |
|:---------------------------|-----------------:|
| ('period', 'LogReg')       |             2    |
| ('period', 'LightGBM')     |             2.25 |
| ('period', 'CatBoost')     |             3    |
| ('period', 'RandomForest') |             3.75 |
| ('period', 'XGBoost')      |             4    |
| ('period', 'MLP')          |             6    |
| ('random', 'CatBoost')     |             2    |
| ('random', 'RandomForest') |             2    |
| ('random', 'LogReg')       |             3    |
| ('random', 'XGBoost')      |             3.5  |
| ('random', 'LightGBM')     |             4.5  |
| ('random', 'MLP')          |             6    |
| ('state', 'LogReg')        |             2.25 |
| ('state', 'XGBoost')       |             2.75 |
| ('state', 'LightGBM')      |             3    |
| ('state', 'RandomForest')  |             3.25 |
| ('state', 'CatBoost')      |             3.75 |
| ('state', 'MLP')           |             6    |

## Statistical tests (random scenario, ROC-AUC)
Friedman test across all models on the same 25 splits: chi2 = 32.99, p = 0.0000.
Paired Wilcoxon signed-rank tests of the best model (LogReg) against each other model, Holm-corrected:

| comparison             |   mean_diff_auc |   wilcoxon_p |   holm_p |
|:-----------------------|----------------:|-------------:|---------:|
| LogReg vs CatBoost     |          0.016  |       0.0321 |   0.0642 |
| LogReg vs LightGBM     |          0.0198 |       0.0031 |   0.0124 |
| LogReg vs MLP          |          0.0624 |       0      |   0      |
| LogReg vs RandomForest |          0.0092 |       0.2259 |   0.2259 |
| LogReg vs XGBoost      |          0.0176 |       0.016  |   0.0479 |

![ROC-AUC distribution](figures/auc_random_boxplot.png)

Note: the 25 splits come from 5 repetitions of 5-fold CV and are not independent, so these p-values are optimistic; treat them as descriptive.

## How to read the results
- The **random** scenario estimates performance on people like those in the sample.
- The **state** and **period** scenarios test generalisation outside the original slice (2 splits each, so no tests are run on them).
- A drop from random to state/period means patterns learned in one place or period transfer only partly.

## Limitations
Online convenience sample of 302 adults (young, mostly female, 58% from São Paulo), collected in 2020; results do not generalise to the Brazilian population. Small test sets make metrics noisy.

Versions: {'python': '3.13.18', 'sklearn': '1.9.1', 'pandas': '3.0.5', 'numpy': '2.5.3', 'xgboost': '3.4.1', 'lightgbm': '4.7.0', 'catboost': '1.2.10'}
