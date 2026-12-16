# TRIPOD+AI checklist (Collins et al., BMJ 2024) — status of the draft

Use this to fill the TODOs before submission. "Where" = section of main.tex.

| Item | Topic | Where | Status |
|---|---|---|---|
| 1 | Title identifies a prediction-model study, population and outcome | Title | OK |
| 2 | Structured abstract | Abstract | OK |
| 3 | Background, rationale and health-care context | Introduction | TODO: expand with literature |
| 4 | Objectives (development / evaluation) | Introduction, "Aim" | OK |
| 5 | Data source, dates | Methods 2.1 | OK |
| 6 | Participants, eligibility, setting | Methods 2.1 | TODO: list manual cleaning rules (supplementary table) |
| 7 | Data preparation and cleaning | Methods 2.1 | TODO: same as above |
| 8 | Outcome definition and blinding | Methods 2.2 | OK (no blinding: self-report survey) |
| 9 | Predictors: definition, timing | Methods 2.3 | OK; consider a supplementary table with all 26 predictors |
| 10 | Sample size | Methods / Limitations | TODO: justify n = 298 (fixed open dataset; events = 162) |
| 11 | Missing data | Methods 2.4 | OK (median imputation inside folds) |
| 12 | Analytical methods: models, tuning, internal validation | Methods 2.4–2.6 | OK |
| 13 | Class imbalance | Methods | OK (balanced: 54% prevalence; threshold by Youden) |
| 14 | Fairness / subgroups | — | TODO: optional, e.g. performance by sex |
| 15 | Model output and decision threshold | Methods 2.5 | OK |
| 16 | Training vs evaluation differences | Methods 2.5 (state/period) | OK |
| 17 | Ethics | — | TODO: secondary analysis of an open, anonymised dataset (cite original approval) |
| 18 | Funding | — | TODO |
| 19 | Conflicts of interest | Declarations | OK |
| 20 | Protocol / registration | — | TODO: state "not registered" |
| 21 | Data sharing | Data and code availability | TODO: repository URL |
| 22 | Code sharing | Data and code availability | TODO: repository URL |
| 23 | Patient and public involvement | — | TODO: state "none" |
| 24 | Participants: flow, characteristics | Results | TODO: add Table 1 (descriptive statistics) and a flow diagram (319 → 298) |
| 25 | Model performance with CIs | Results 3.2 | OK |
| 26 | Model specification (to allow use) | Results 3.3 / supplementary | TODO: supplementary table with coefficients (results/tables/tmc/final_model_coefficients.csv) |
| 27 | Interpretation, limitations | Discussion | OK; expand |
