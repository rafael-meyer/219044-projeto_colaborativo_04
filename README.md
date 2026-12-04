# Social media, streaming and mental health — tabular ML project

Final project for *Introdução à Ciência de Dados* (219044, PGMC/UFJF).

**Question:** can common mental disorder (SRQ-20 ≥ 7) be predicted from social media and streaming habits, loneliness and sociodemographic data, and do tabular foundation models (TabPFN v2, TabICL) beat tuned classical baselines, including outside the original sample (by state and by collection period)?

## Run in Google Colab

| Step | Notebook | |
|---|---|---|
| 1. Cleaning | `notebooks/01_limpeza.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafael-meyer/219044-projeto_colaborativo_04/blob/main/notebooks/01_limpeza.ipynb) |
| 2. Modelling | `notebooks/02_modelagem.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafael-meyer/219044-projeto_colaborativo_04/blob/main/notebooks/02_modelagem.ipynb) |

The notebooks download their inputs from this repository (`data/raw/` and `data/processed/`). If the repository is private, upload the files when the notebook asks. To save changes back: *File → Save a copy in GitHub*.

## Data

- **Source:** Oliveira AS, Pedrollo LFS, Vedana KGG, Silva AC. *Social media and streaming services: a cross-sectional study on factors associated with mental health.* SciELO Data, 2025. DOI: [10.48331/SCIELODATA.F7C0LM](https://doi.org/10.48331/SCIELODATA.F7C0LM). License: CC BY 4.0. The original files are redistributed unchanged in `data/raw/` under that license.
- **Sample:** 319 adults, online survey, 2020 (318 after cleaning).
- **Instruments:** SRQ-20 (common mental disorder), UCLA-BR (loneliness), habits of social media and streaming use.

## Repository layout

```
data/raw/          original SciELO Data package (CSV + codebook PDFs + README)
data/processed/    data_clean.csv, data_dictionary.csv, cleaning_log.csv, run_config.json (SHA-256 of every file)
notebooks/         01_limpeza.ipynb, 02_modelagem.ipynb
results/           outputs of notebook 2 (metrics, figures, SHAP, sensitivity)
docs/              supporting material (dataset comparison)
```

## Pipeline

1. **Cleaning** (`01_limpeza`): English column names, Yes/No → 1/0, impossible values → missing (e.g. streaming > 24 h/day), invalid birth dates → missing, under-18 respondent removed. Every change is listed in `cleaning_log.csv`; every decision is a parameter in the first cell.
2. **Validation:** repeated stratified 5-fold CV (5×5); state split (São Paulo ↔ other states); temporal split (Mar–Apr 2020 ↔ May 2020 onward).
3. **Models:** tuned Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP (nested random search) vs TabPFN v2 and TabICL.
4. **Explanation and robustness:** SHAP on the best tree model; sensitivity to SRQ cut-off (8), removing loneliness, and valid ages only.

## Reproducibility

Seed 42. Input and output hashes in `data/processed/run_config.json` and `results/model_run_config.json`. Python packages in `requirements.txt`.

## Limitations

Online convenience sample, young (median age ≈ 24), ~70 % female, 58 % from São Paulo, collected during the COVID-19 pandemic; results do not generalise to the Brazilian population.
