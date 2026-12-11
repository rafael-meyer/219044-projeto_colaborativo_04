"""TEST — group classification script (src/train_ml_classification.py) run on both bases, same people, same splits.

Target: target_cmd (SRQ-20 >= 7). Predictors, preprocessing, models and search grids are copied from
src/train_ml_classification.py (17 predictors, without study_work_h_week; LogisticRegression saga/elastic net,
RandomForest, HistGradientBoosting; RandomizedSearchCV on ROC-AUC). Two changes, applied to both bases alike:
  * median imputation is added inside each fold (the current base has gaps; the group base has almost none);
  * the search is lighter so it runs here: --n-iter (default 15, script: 60), --inner (default 3, script: 5),
    outer stratified 5-fold x --repeats (default 5, script: 10).
Both bases are restricted to the people they share (298); each trains on its own values and both are scored on
the same test people.
Outputs: results/tables/teste/clean2_cls_per_split.csv and clean2_cls_summary.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from treatment_variants import boot_ci  # noqa: E402

CORE = ["sex", "age", "studies", "works", "physical_activity", "has_partner", "social_min_day", "uses_twitter",
        "uses_instagram", "uses_dating_apps", "compares_others", "dissatisfied_self", "appearance_concern",
        "anxious_offline", "stream_h_day", "parasocial_bond", "sad_series_end"]
NUM = ["age", "social_min_day", "stream_h_day"]
OTHER = [c for c in CORE if c not in NUM + ["sex"]]


def spaces():
    return {
        "LogisticRegression": (LogisticRegression(solver="saga", max_iter=3000, random_state=42), {
            "clf__C": np.logspace(-3, 2, 15), "clf__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
            "clf__class_weight": [None, "balanced"]}),
        "RandomForestClassifier": (RandomForestClassifier(random_state=42, n_jobs=1), {
            "clf__n_estimators": [200, 400], "clf__max_depth": [3, 4, 6, None], "clf__min_samples_leaf": [4, 8, 15],
            "clf__max_features": ["sqrt", 0.5], "clf__class_weight": [None, "balanced"]}),
        "HistGradientBoosting": (HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.15,
                                                                n_iter_no_change=15, random_state=42), {
            "clf__learning_rate": [0.02, 0.05, 0.1], "clf__max_iter": [100, 250], "clf__max_leaf_nodes": [7, 15, 31],
            "clf__max_depth": [2, 3, 4], "clf__min_samples_leaf": [10, 20, 30], "clf__l2_regularization": [0.0, 1.0, 5.0],
            "clf__class_weight": [None, "balanced"]}),
    }


def prep():
    med = SimpleImputer(strategy="median")
    return ColumnTransformer([
        ("num", Pipeline([("imp", med), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(drop="first", handle_unknown="ignore"))]), ["sex"]),
        ("rest", SimpleImputer(strategy="median"), OTHER),
    ], sparse_threshold=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--current", default="data/processed/old/data_clean.csv")
    ap.add_argument("--group", default="data/processed/data_clean2_no_nan.csv")
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results/tables/teste")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    c, g = pd.read_csv(a.current).set_index("id"), pd.read_csv(a.group).set_index("id")
    shared = sorted(set(c.index) & set(g.index))
    c, g = c.loc[shared], g.loc[shared]
    y = c.target_cmd.astype(int).to_numpy()
    assert (y == g.target_cmd.astype(int).to_numpy()).all()
    bases = {"current": c[CORE], "group": g[CORE]}
    print(f"shared people: {len(shared)}; missing cells in predictors: current {int(c[CORE].isna().sum().sum())}, "
          f"group {int(g[CORE].isna().sum().sum())}", flush=True)

    outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=42).split(c[CORE], y))
    rows = []
    for name, (est, grid) in spaces().items():
        t0 = time.time()
        for k, (tr, te) in enumerate(outer):
            rec = dict(model=name, split=k)
            for lab, X in bases.items():
                tuner = RandomizedSearchCV(Pipeline([("prep", prep()), ("clf", est)]), grid, n_iter=a.n_iter,
                                           cv=StratifiedKFold(a.inner, shuffle=True, random_state=42),
                                           scoring="roc_auc", random_state=42, n_jobs=-1, refit=True)
                tuner.fit(X.iloc[tr], y[tr])
                p = tuner.predict_proba(X.iloc[te])[:, 1]
                rec[f"{lab}_roc_auc"] = roc_auc_score(y[te], p)
                rec[f"{lab}_accuracy"] = accuracy_score(y[te], p >= .5)
                rec[f"{lab}_f1"] = f1_score(y[te], p >= .5)
                rec[f"{lab}_recall"] = recall_score(y[te], p >= .5)
            rows.append(rec)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "clean2_cls_per_split.csv", index=False)

    summ = []
    for name, gr in d.groupby("model", sort=False):
        for met in ["roc_auc", "accuracy", "f1", "recall"]:
            diff = (gr[f"group_{met}"] - gr[f"current_{met}"]).to_numpy()
            lo, hi = boot_ci(diff)
            summ.append(dict(model=name, metric=met, current=gr[f"current_{met}"].mean(), group=gr[f"group_{met}"].mean(),
                             diff_group_minus_current=diff.mean(), ci_low=lo, ci_high=hi,
                             share_splits_group_better=(diff > 0).mean()))
    s = pd.DataFrame(summ).round(4)
    s.to_csv(out / "clean2_cls_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
