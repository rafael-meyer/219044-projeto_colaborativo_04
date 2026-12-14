# Relatório TMC

Alvo: SRQ-20 >= 7. Corte de decisão escolhido no treino (Youden). Valores: média das 25 divisões aleatórias.

## todos os blocos

| model        |   roc_auc |   roc_auc_ci_low |   roc_auc_ci_high |   balanced_accuracy |   sensitivity |   specificity |
|:-------------|----------:|-----------------:|------------------:|--------------------:|--------------:|--------------:|
| TabICL       |    0.7864 |           0.7591 |            0.8138 |              0.7073 |        0.6258 |        0.7889 |
| TabPFN       |    0.7849 |           0.7579 |            0.8119 |              0.7065 |        0.6168 |        0.7962 |
| Linear       |    0.7816 |           0.7551 |            0.8087 |              0.7126 |        0.65   |        0.7752 |
| RandomForest |    0.7701 |           0.7414 |            0.7986 |              0.6972 |        0.6147 |        0.7797 |
| XGBoost      |    0.7511 |           0.7192 |            0.7833 |              0.6805 |        0.6656 |        0.6954 |
| CatBoost     |    0.7456 |           0.7152 |            0.7754 |              0.6764 |        0.607  |        0.7459 |
| LightGBM     |    0.7455 |           0.7187 |            0.7707 |              0.6888 |        0.6541 |        0.7235 |
| MLP          |    0.7328 |           0.6971 |            0.7668 |              0.6697 |        0.6286 |        0.7108 |

![](../figures/tmc/models_B123.png)

## só digital (hábitos + percepções)

| model        |   roc_auc |   roc_auc_ci_low |   roc_auc_ci_high |   balanced_accuracy |   sensitivity |   specificity |
|:-------------|----------:|-----------------:|------------------:|--------------------:|--------------:|--------------:|
| Linear       |    0.764  |           0.7373 |            0.7917 |              0.722  |        0.6547 |        0.7893 |
| TabICL       |    0.7599 |           0.7344 |            0.7847 |              0.7184 |        0.603  |        0.8338 |
| TabPFN       |    0.7568 |           0.7307 |            0.7826 |              0.7032 |        0.6033 |        0.8032 |
| RandomForest |    0.756  |           0.7306 |            0.7799 |              0.7109 |        0.6204 |        0.8015 |
| CatBoost     |    0.7366 |           0.7117 |            0.7615 |              0.6941 |        0.566  |        0.8222 |
| XGBoost      |    0.7287 |           0.7022 |            0.7553 |              0.6806 |        0.5806 |        0.7807 |
| LightGBM     |    0.7199 |           0.6933 |            0.7458 |              0.6722 |        0.5389 |        0.8055 |
| MLP          |    0.7072 |           0.6801 |            0.7345 |              0.6361 |        0.5109 |        0.7613 |

![](../figures/tmc/models_B23.png)

## só digital + índice das percepções (modelo final)

| model        |   roc_auc |   roc_auc_ci_low |   roc_auc_ci_high |   balanced_accuracy |   sensitivity |   specificity |
|:-------------|----------:|-----------------:|------------------:|--------------------:|--------------:|--------------:|
| TabPFN       |    0.7749 |           0.7488 |            0.8002 |              0.7263 |        0.6302 |        0.8224 |
| Linear       |    0.7715 |           0.7441 |            0.7992 |              0.7379 |        0.6597 |        0.8161 |
| TabICL       |    0.7631 |           0.7364 |            0.789  |              0.7157 |        0.6104 |        0.8209 |
| RandomForest |    0.755  |           0.7303 |            0.7791 |              0.7134 |        0.6044 |        0.8223 |
| CatBoost     |    0.7421 |           0.7181 |            0.7665 |              0.7037 |        0.5957 |        0.8117 |
| XGBoost      |    0.7384 |           0.7127 |            0.7627 |              0.6926 |        0.5573 |        0.8279 |
| LightGBM     |    0.7281 |           0.7024 |            0.7525 |              0.6738 |        0.5414 |        0.8062 |
| MLP          |    0.7126 |           0.6706 |            0.7486 |              0.638  |        0.5602 |        0.7159 |

![](../figures/tmc/models_B23i.png)

## Testes estatísticos (corte ajustado)

| set   | metric            | test     | comparison             |   mean_diff |      p |   p_holm |
|:------|:------------------|:---------|:-----------------------|------------:|-------:|---------:|
| B123  | roc_auc           | Friedman | all models             |    nan      | 0      | nan      |
| B123  | roc_auc           | Wilcoxon | TabICL vs CatBoost     |      0.0409 | 0      |   0      |
| B123  | roc_auc           | Wilcoxon | TabICL vs LightGBM     |      0.0409 | 0      |   0      |
| B123  | roc_auc           | Wilcoxon | TabICL vs Linear       |      0.0048 | 0.2591 |   0.5181 |
| B123  | roc_auc           | Wilcoxon | TabICL vs MLP          |      0.0536 | 0.0001 |   0.0004 |
| B123  | roc_auc           | Wilcoxon | TabICL vs RandomForest |      0.0164 | 0.0001 |   0.0003 |
| B123  | roc_auc           | Wilcoxon | TabICL vs TabPFN       |      0.0016 | 0.893  |   0.893  |
| B123  | roc_auc           | Wilcoxon | TabICL vs XGBoost      |      0.0353 | 0      |   0.0001 |
| B123  | balanced_accuracy | Friedman | all models             |    nan      | 0.0026 | nan      |
| B123  | balanced_accuracy | Wilcoxon | Linear vs CatBoost     |      0.0362 | 0.0002 |   0.0015 |
| B123  | balanced_accuracy | Wilcoxon | Linear vs LightGBM     |      0.0238 | 0.0258 |   0.1033 |
| B123  | balanced_accuracy | Wilcoxon | Linear vs MLP          |      0.0429 | 0.009  |   0.0452 |
| B123  | balanced_accuracy | Wilcoxon | Linear vs RandomForest |      0.0154 | 0.1007 |   0.3021 |
| B123  | balanced_accuracy | Wilcoxon | Linear vs TabICL       |      0.0052 | 0.5296 |   0.9678 |
| B123  | balanced_accuracy | Wilcoxon | Linear vs TabPFN       |      0.0061 | 0.4839 |   0.9678 |
| B123  | balanced_accuracy | Wilcoxon | Linear vs XGBoost      |      0.032  | 0.0004 |   0.0026 |
| B23   | roc_auc           | Friedman | all models             |    nan      | 0      | nan      |
| B23   | roc_auc           | Wilcoxon | Linear vs CatBoost     |      0.0274 | 0.0001 |   0.0004 |
| B23   | roc_auc           | Wilcoxon | Linear vs LightGBM     |      0.0442 | 0      |   0.0002 |
| B23   | roc_auc           | Wilcoxon | Linear vs MLP          |      0.0569 | 0.0001 |   0.0004 |
| B23   | roc_auc           | Wilcoxon | Linear vs RandomForest |      0.008  | 0.0673 |   0.2018 |
| B23   | roc_auc           | Wilcoxon | Linear vs TabICL       |      0.0041 | 0.2641 |   0.5282 |
| B23   | roc_auc           | Wilcoxon | Linear vs TabPFN       |      0.0072 | 0.615  |   0.615  |
| B23   | roc_auc           | Wilcoxon | Linear vs XGBoost      |      0.0353 | 0.0002 |   0.0007 |
| B23   | balanced_accuracy | Friedman | all models             |    nan      | 0      | nan      |
| B23   | balanced_accuracy | Wilcoxon | Linear vs CatBoost     |      0.0279 | 0.0094 |   0.0377 |
| B23   | balanced_accuracy | Wilcoxon | Linear vs LightGBM     |      0.0498 | 0.0012 |   0.0069 |
| B23   | balanced_accuracy | Wilcoxon | Linear vs MLP          |      0.0859 | 0.0002 |   0.0014 |
| B23   | balanced_accuracy | Wilcoxon | Linear vs RandomForest |      0.011  | 0.2591 |   0.5181 |
| B23   | balanced_accuracy | Wilcoxon | Linear vs TabICL       |      0.0036 | 0.6281 |   0.6281 |
| B23   | balanced_accuracy | Wilcoxon | Linear vs TabPFN       |      0.0187 | 0.1199 |   0.3598 |
| B23   | balanced_accuracy | Wilcoxon | Linear vs XGBoost      |      0.0413 | 0.0024 |   0.0118 |
| B23i  | roc_auc           | Friedman | all models             |    nan      | 0      | nan      |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs CatBoost     |      0.0329 | 0      |   0.0001 |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs LightGBM     |      0.0469 | 0      |   0      |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs Linear       |      0.0035 | 0.5249 |   0.5249 |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs MLP          |      0.0623 | 0.0001 |   0.0003 |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs RandomForest |      0.0199 | 0.0001 |   0.0003 |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs TabICL       |      0.0119 | 0.0002 |   0.0003 |
| B23i  | roc_auc           | Wilcoxon | TabPFN vs XGBoost      |      0.0365 | 0      |   0.0002 |
| B23i  | balanced_accuracy | Friedman | all models             |    nan      | 0      | nan      |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs CatBoost     |      0.0342 | 0.0005 |   0.0023 |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs LightGBM     |      0.0641 | 0      |   0.0001 |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs MLP          |      0.0999 | 0      |   0.0002 |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs RandomForest |      0.0246 | 0.0299 |   0.0598 |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs TabICL       |      0.0223 | 0.0021 |   0.0062 |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs TabPFN       |      0.0116 | 0.0553 |   0.0598 |
| B23i  | balanced_accuracy | Wilcoxon | Linear vs XGBoost      |      0.0453 | 0.0009 |   0.0037 |

## Generalização (estado e período, corte ajustado)

| model        |   ('B123', 'period') |   ('B123', 'state') |   ('B23', 'period') |   ('B23', 'state') |   ('B23i', 'period') |   ('B23i', 'state') |
|:-------------|---------------------:|--------------------:|--------------------:|-------------------:|---------------------:|--------------------:|
| CatBoost     |                0.706 |               0.709 |               0.656 |              0.715 |                0.713 |               0.748 |
| LightGBM     |                0.738 |               0.719 |               0.635 |              0.706 |                0.704 |               0.725 |
| Linear       |                0.774 |               0.772 |               0.746 |              0.745 |                0.758 |               0.754 |
| MLP          |                0.741 |               0.638 |               0.669 |              0.666 |                0.698 |               0.683 |
| RandomForest |                0.753 |               0.75  |               0.722 |              0.744 |                0.724 |               0.758 |
| TabICL       |                0.758 |               0.766 |               0.712 |              0.749 |                0.721 |               0.762 |
| TabPFN       |                0.762 |               0.76  |               0.711 |              0.748 |                0.737 |               0.78  |
| XGBoost      |                0.716 |               0.753 |               0.658 |              0.729 |                0.721 |               0.736 |

## Modelo final: logística, só digital + índice das percepções (modelo final)

C escolhido: 0.001833. Participação do SHAP por bloco: {'habits': 0.456, 'perceptions': 0.544}.

| variable           | block       |   std_coef |   odds_ratio_per_sd |
|:-------------------|:------------|-----------:|--------------------:|
| perc_count         | perceptions |      0.087 |               1.09  |
| dissatisfied_self  | perceptions |      0.069 |               1.071 |
| appearance_concern | perceptions |      0.055 |               1.057 |
| anxious_offline    | perceptions |      0.053 |               1.055 |
| uses_twitter       | habits      |      0.047 |               1.049 |
| parasocial_bond    | perceptions |      0.042 |               1.043 |
| sad_series_end     | perceptions |      0.035 |               1.035 |
| g_scifi            | habits      |      0.03  |               1.031 |
| g_reality          | habits      |      0.027 |               1.027 |
| uses_dating_apps   | habits      |      0.025 |               1.026 |

![](../figures/tmc/final_model_shap.png)
