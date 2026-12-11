# Social media, streaming and mental health — tabular ML project

Final project for *Introdução à Ciência de Dados* (219044, PGMC/UFJF).

**Question:** can common mental disorder (SRQ-20 ≥ 7) be predicted from social media and streaming habits, loneliness and sociodemographic data, and do tabular foundation models (TabPFN v2, TabICL) beat tuned classical baselines, including outside the original sample (by state and by collection period)?

## Team

- Igor Lima
- Rafael Meyer
- Luciana Fernandes

## Requirements and installation

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

TabPFN v2 needs its weight files in `~/.cache/tabpfn/` (downloaded on first use, or copied there by hand).

## How to run (course protocol)

```bash
python read_data.py            # load and validate data/data.csv (--build rebuilds it from data/processed/)
python run_models.py           # train and evaluate the models (--task chooses the step)
python analyze_results.py      # tables, figures, statistical tests and report (--task chooses the step)
python -m pytest tests         # simple checks
```

Every script explains its options with `--help`. `run_models.py` and `analyze_results.py` call the code kept in `src/`; the options after `--task` are passed on to that code.

**Difference from the course example:** the example is a regression (R², RMSE, MAPE). Here the main target is binary (common mental disorder), so the metrics are ROC-AUC, balanced accuracy, F1 and Brier score; the validation keeps the same 5-fold × 5-seed design and adds state and period splits. `read_data.py` keeps the same checks but allows missing predictor values, which are imputed inside each training fold.

## Run in Google Colab (explained step by step)

| Step | Notebook | |
|---|---|---|
| 1. Cleaning | `notebooks/01_limpeza.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafael-meyer/219044-projeto_colaborativo_04/blob/main/notebooks/01_limpeza.ipynb) |

The notebook downloads their inputs from this repository (`data/raw/` and `data/processed/`). If the repository is private, upload the files when the notebook asks. To save changes back: *File → Save a copy in GitHub*.

## Data

- **Source:** Oliveira AS, Pedrollo LFS, Vedana KGG, Silva AC. *Social media and streaming services: a cross-sectional study on factors associated with mental health.* SciELO Data, 2025. DOI: [10.48331/SCIELODATA.F7C0LM](https://doi.org/10.48331/SCIELODATA.F7C0LM). License: CC BY 4.0. The original files are redistributed unchanged in `data/raw/` under that license.
- **Sample:** 319 adults, online survey, 2020 (302 after cleaning; 16 repeated submissions and 1 minor removed).
- **Instruments:** SRQ-20 (common mental disorder), UCLA-BR (loneliness), habits of social media and streaming use.

## Repository layout

```
README.md, requirements.txt
read_data.py          load and validate the data (optionally rebuild data/data.csv)
run_models.py         train and evaluate the models
analyze_results.py    summarise and compare results; tables and figures
data/data.csv         numeric predictors + target_cmd + group columns
data/raw/             original SciELO Data package, unchanged (CSV + codebook PDFs + README)
data/processed/       data_clean2_no_nan.csv (main base, 298 people), data_dictionary.csv, cleaning_log.csv, run_config.json
data/processed/old/   earlier bases kept for reference (data_clean.csv, data_clean_no_nan.csv, old/teste/)
notebooks/            01_limpeza.ipynb (cleaning, explained step by step)
src/                  reusable code: make_data_csv.py, group drafts (train_ml*.py)
results/              outputs: figures/, tables/
tests/                simple checks (pytest)
docs/                 supporting material
```

Everything in a `teste/` subfolder (`src/teste/`, `results/teste/`, `results/tables/teste/`, `results/figures/teste/`, `data/processed/old/teste/`, `docs/teste/`) is test work, not yet adopted as the group's official version: the incremental-blocks experiment, data-quality report, SHAP, replication of the authors' model and sensitivity analyses. See `docs/teste/README_teste.md`.

## Pipeline

1. **Cleaning** (`01_limpeza`): English column names, Yes/No → 1/0, impossible values → missing (e.g. streaming > 24 h/day), invalid birth dates → missing, under-18 respondent removed. Every change is listed in `cleaning_log.csv`; every decision is a parameter in the first cell.
2. **Validation:** repeated stratified 5-fold CV (5×5); state split (São Paulo ↔ other states); temporal split (Mar–Apr 2020 ↔ May 2020 onward).
3. **Models:** tuned Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP (nested random search) vs TabPFN v2 and TabICL.
4. **Explanation and robustness:** SHAP on the best tree model; sensitivity to SRQ cut-off (8), removing loneliness, and valid ages only.

## Reproducibility

Input and output hashes in `data/processed/run_config.json`. Python packages in `requirements.txt`.

## Limitations

Online convenience sample with some repeated form submissions (removed), young (median age ≈ 24), ~70 % female, 58 % from São Paulo, collected during the COVID-19 pandemic; results do not generalise to the Brazilian population.

> Modelling code is in `src/teste/` as test work (see above) until the group adopts it.
