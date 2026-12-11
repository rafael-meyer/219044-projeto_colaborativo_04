"""TEST — does each data-treatment option (methodology comparison, docs/teste) change prediction?

Every variant starts from data_clean.csv (302 people: repeats, the minor and impossible values already
handled). The same 25 random splits (stratified 5-fold x 5 seeds) are used for all variants. A variant can
change the predictors, which rows may be used for training, which rows are scored, the imputer, or impute
before splitting. Each variant is compared with the current cleaning ("main") scored on exactly the same
test people, so differences are paired.

Variants:
  main               current cleaning; median imputation inside each fold
  filter_rule        0 streaming days -> stream_h_day and episodes_in_row = 0; neither studies nor works ->
                     study_work_h_week = 0 (genres untouched)
  hours_log          study_work_h_week -> log(1 + x)
  drop_hours         study_work_h_week removed from the predictors
  hours_x5           study_work_h_week x5 for the 37 NumIDs listed in the group's treatment report
  impute_indicator   median imputation + missing-value indicators, inside each fold
  impute_mice        iterative imputation (MICE), inside each fold
  drop_report_ids    NumIDs 55, 84, 28, 248 removed (not trained on, not scored)
  complete_cases     rows with any missing predictor removed (not trained on, not scored)
  report_full        group report as written: drop the 4 NumIDs, x5, filter rule also zeroing genres,
                     median/mode imputation on the whole base BEFORE splitting (leaks test information)
  proposal_full      proposal: filter_rule + hours_log + impute_indicator
Predictors: blocks 1+2+3 (B123). Models: Linear (logistic / Ridge, C/alpha tuned in inner 3-fold) and
Random Forest (300 trees, min_samples_leaf=5, max_features=0.3). Targets: SRQ-20 >= 7 (ROC-AUC) and UCLA (R2).
Outputs: results/tables/teste/treatment_per_split.csv and treatment_summary.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_blocks import load, splits  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]
X5_IDS = [4, 11, 12, 13, 21, 26, 29, 38, 53, 61, 66, 73, 74, 76, 77, 87, 88, 94, 101, 102, 129, 151, 163, 164,
          172, 173, 175, 177, 186, 205, 246, 250, 262, 276, 281, 291, 314]
REPORT_DROP_IDS = [55, 84, 28, 248]
GENRES = ["g_comedy", "g_drama", "g_scifi", "g_action", "g_mystery", "g_reality", "g_romance", "g_documentary", "g_horror"]
VARIANTS = ["main", "filter_rule", "hours_log", "drop_hours", "hours_x5", "impute_indicator", "impute_mice",
            "drop_report_ids", "complete_cases", "report_full", "proposal_full"]


def imputer(kind):
    if kind == "mice":
        return IterativeImputer(max_iter=10, random_state=0)
    return SimpleImputer(strategy="median", add_indicator=(kind == "indicator"))


def model(name, task, imp):
    if name == "Linear":
        if task == "srq":
            return GridSearchCV(make_pipeline(imputer(imp), StandardScaler(), LogisticRegression(max_iter=3000)),
                                {"logisticregression__C": list(np.logspace(-3, 2, 12))}, scoring="roc_auc",
                                cv=StratifiedKFold(3, shuffle=True, random_state=0))
        return GridSearchCV(make_pipeline(imputer(imp), StandardScaler(), Ridge()),
                            {"ridge__alpha": list(np.logspace(-2, 3, 12))},
                            scoring="neg_root_mean_squared_error", cv=KFold(3, shuffle=True, random_state=0))
    kw = dict(n_estimators=300, min_samples_leaf=5, max_features=0.3, random_state=0, n_jobs=-1)
    return make_pipeline(imputer(imp), RandomForestClassifier(**kw) if task == "srq" else RandomForestRegressor(**kw))


def filter_rule(X, ids, genres=False):
    X = X.copy()
    no_stream = X.stream_days_week == 0
    X.loc[no_stream, ["stream_h_day", "episodes_in_row"]] = 0
    if genres:
        X.loc[no_stream, GENRES] = 0
    X.loc[(X.studies == 0) & (X.works == 0), "study_work_h_week"] = 0
    return X


def make_variant(name, X, ids):
    """Return predictors, rows usable for training/scoring, imputer kind, impute-before-split flag."""
    X = X.copy()
    keep = np.ones(len(X), bool)
    imp, global_impute = "median", False
    if name in ("filter_rule", "proposal_full"):
        X = filter_rule(X, ids)
    if name in ("hours_log", "proposal_full"):
        X["study_work_h_week"] = np.log1p(X.study_work_h_week)
    if name == "drop_hours":
        X = X.drop(columns="study_work_h_week")
    if name in ("hours_x5", "report_full"):
        X.loc[ids.isin(X5_IDS).to_numpy(), "study_work_h_week"] *= 5
    if name == "report_full":
        X = filter_rule(X, ids, genres=True)
        binary = [c for c in X.columns if set(X[c].dropna().unique()) <= {0, 1}]
        for c in X.columns:
            X[c] = X[c].fillna(X[c].mode()[0] if c in binary else X[c].median())
        global_impute = True
    if name in ("drop_report_ids", "report_full"):
        keep &= ~ids.isin(REPORT_DROP_IDS).to_numpy()
    if name == "complete_cases":
        keep &= X.notna().all(axis=1).to_numpy()
    if name in ("impute_indicator", "proposal_full"):
        imp = "indicator"
    if name == "impute_mice":
        imp = "mice"
    return X, keep, imp, global_impute


def score(task, y, p):
    return roc_auc_score(y, p) if task == "srq" else r2_score(y, p)


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(n, len(x))).mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/old/data_clean.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--out", default="results/tables/teste")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--suffix", default="", help="added to the output file names")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    X0, targets, groups, cols = load(a.data, a.blocks)
    X0 = X0[cols["B123"]]
    ids = pd.read_csv(a.data).id
    sp = [s for s in splits(targets["srq"], groups, SEEDS) if s["scenario"] == "random"]
    variants = ["main"] + [v for v in a.variants if v != "main"]

    preds = {}   # (variant, task, model, split) -> array of test predictions (NaN where not scored)
    for var in variants:
        t0 = time.time()
        X, keep, imp, _ = make_variant(var, X0, ids)
        for task in ["srq", "ucla"]:
            y = targets[task]
            for mname in ["Linear", "RandomForest"]:
                for s in sp:
                    tr = np.array([i for i in s["train"] if keep[i]])
                    te = np.array(s["test"])
                    p = np.full(len(te), np.nan)
                    ok = keep[te]
                    m = model(mname, task, imp).fit(X.iloc[tr], y[tr])
                    Xt = X.iloc[te[ok]]
                    p[ok] = m.predict_proba(Xt)[:, 1] if task == "srq" else m.predict(Xt)
                    preds[(var, task, mname, f"{s['seed']}_{s['fold']}")] = (te, p)
        print(f"{var}: trained on up to {keep.sum()} people, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for (var, task, mname, split), (te, p) in preds.items():
        _, pm = preds[("main", task, mname, split)]
        ok = ~np.isnan(p)
        y = targets[task][te][ok]
        rows.append(dict(variant=var, target=task, model=mname, split=split, n_scored=int(ok.sum()),
                         metric="roc_auc" if task == "srq" else "r2",
                         value=score(task, y, p[ok]), main_same_people=score(task, y, pm[ok])))
    d = pd.DataFrame(rows)
    d["diff_vs_main"] = d.value - d.main_same_people
    d.to_csv(out / f"treatment_per_split{a.suffix}.csv", index=False)

    summ = []
    for (var, task, mname), g in d.groupby(["variant", "target", "model"], sort=False):
        lo, hi = boot_ci(g.diff_vs_main.to_numpy()) if var != "main" else (0.0, 0.0)
        summ.append(dict(variant=var, target=task, model=mname, metric=g.metric.iloc[0],
                         n_scored_per_fold=round(g.n_scored.mean(), 1), value=g.value.mean(),
                         main_same_people=g.main_same_people.mean(), diff_vs_main=g.diff_vs_main.mean(),
                         ci_low=lo, ci_high=hi, share_splits_better=(g.diff_vs_main > 0).mean()))
    s = pd.DataFrame(summ).round(4)
    s.to_csv(out / f"treatment_summary{a.suffix}.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
