"""TMC classification pipeline (target: SRQ-20 >= 7, column target_cmd).

Used by run_models.py (--task tmc) and analyze_results.py (--task tmc).

Design
  Data      data/processed/data_clean2_no_nan.csv (298 people), predictors from a blocks file
            (default src/teste/blocos_sem_horas.csv, 33 predictors without study/work hours).
  Sets      B23 = digital only (habits + perceptions, research question); B123 = all blocks;
            B23i = B23 + perception count (sum of the 5 binary perceptions, 0-5; built row by row, no leakage).
            B23i is the final set (src/teste/tmc/features_tmc.py: the count improved the logistic model).
  Splits    25 random (stratified 5-fold x seeds 11, 23, 37, 41, 53) + state (SP <-> other states)
            + period (Mar-Apr 2020 <-> May 2020 on), the same as src/teste/run_blocks.py.
  Models    Linear (logistic), RandomForest, XGBoost, LightGBM, CatBoost, MLP: hyper-parameters tuned by
            RandomizedSearchCV (--n-iter, inner stratified 3-fold, ROC-AUC) on the training fold only.
            TabPFN v2 and TabICL: no tuning; each runs only if its weights are available offline.
            Median imputation fitted on the training fold in every model.
  Threshold For each model, out-of-fold probabilities inside the training fold (inner stratified 5-fold,
            same pipeline) give the threshold that maximises Youden's J; it is applied to the test fold.
            The 0.5 threshold is reported too. The test fold is never used to choose anything.
Outputs
  results/tmc/predictions_<set>.jsonl   per split: test indices, y_true, probabilities, thresholds
  results/tables/tmc/metrics_per_split.csv
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "teste"))
from run_blocks import load, models as tuned_models, splits  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]
SETS = {"B23": [2, 3], "B123": [1, 2, 3], "B23i": [2, 3]}  # B23i = B23 + perception count
PERC = ["dissatisfied_self", "appearance_concern", "anxious_offline", "parasocial_bond", "sad_series_end"]
TUNED = ["Linear", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "MLP"]
FOUNDATION = ["TabPFN", "TabICL"]


class Tuned:
    def __init__(self, name, seed, n_iter):
        self.name, self.seed, self.n_iter = name, seed, n_iter

    def fit(self, X, y):
        est, grid = tuned_models("srq", self.seed)[self.name]
        self.m = RandomizedSearchCV(est, grid, n_iter=self.n_iter, random_state=self.seed, n_jobs=-1,
                                    cv=StratifiedKFold(3, shuffle=True, random_state=self.seed), scoring="roc_auc")
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class Foundation:
    tabicl_path = None

    def __init__(self, name, seed):
        self.name, self.seed = name, seed

    def fit(self, X, y):
        self.imp = SimpleImputer(strategy="median").fit(X)
        if self.name == "TabPFN":
            from tabpfn import TabPFNClassifier
            self.m = TabPFNClassifier(random_state=self.seed)
        else:
            from tabicl import TabICLClassifier
            self.m = TabICLClassifier(random_state=self.seed, model_path=self.tabicl_path, allow_auto_download=False)
        self.m.fit(self.imp.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.imp.transform(X))


def make(name, seed, n_iter):
    return Foundation(name, seed) if name in FOUNDATION else Tuned(name, seed, n_iter)


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 0, 1))


def scores(y, p, t):
    yhat = (p >= t).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), balanced_accuracy=balanced_accuracy_score(y, yhat),
                sensitivity=recall_score(y, yhat), specificity=recall_score(y, yhat, pos_label=0),
                f1=f1_score(y, yhat), brier=brier_score_loss(y, p))


def available(name):
    """Check a foundation model can fit offline (weights present)."""
    try:
        Foundation(name, 0).fit(np.random.rand(40, 3), np.r_[np.zeros(20), np.ones(20)].astype(int))
        return True
    except Exception as e:
        print(f"{name} skipped: {type(e).__name__}: {str(e)[:150]}", flush=True)
        return False


def run(data, blocks, sets, model_names, n_iter, scenarios, tabicl_path, out_dir="results"):
    Foundation.tabicl_path = tabicl_path
    model_names = [m for m in model_names if m not in FOUNDATION or available(m)]
    X0, targets, groups, _ = load(data, blocks)
    bl = pd.read_csv(blocks)
    y = targets["srq"].astype(int)
    sp = [s for s in splits(targets["srq"], groups, SEEDS) if s["scenario"] in scenarios]
    pdir, tdir = Path(out_dir) / "tmc", Path(out_dir) / "tables" / "tmc"
    pdir.mkdir(parents=True, exist_ok=True); tdir.mkdir(parents=True, exist_ok=True)
    recs = []
    for st in sets:
        cols = [v for v, b in zip(bl.iloc[:, 0], bl.iloc[:, 1]) if b in SETS[st] and v in X0.columns]
        X = X0[cols].copy()
        if st == "B23i":
            X["perc_count"] = X[PERC].sum(axis=1)
        print(f"set {st}: {X.shape[1]} predictors, {len(X)} people, {len(sp)} splits, models {model_names}", flush=True)
        t0 = time.time()
        with open(pdir / f"predictions_{st}.jsonl", "w") as f:
            for k, s in enumerate(sp):
                tr, te = np.array(s["train"]), np.array(s["test"])
                seed = s["seed"] or SEEDS[0]
                probs, thr = {}, {}
                for m in model_names:
                    oof = np.zeros(len(tr))
                    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(X.iloc[tr], y[tr]):
                        oof[ite] = make(m, seed, n_iter).fit(X.iloc[tr[itr]], y[tr[itr]]).predict_proba(X.iloc[tr[ite]])[:, 1]
                    thr[m] = youden(y[tr], oof)
                    probs[m] = make(m, seed, n_iter).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
                    for rule, t in [("0.5", 0.5), ("youden", thr[m])]:
                        recs.append(dict(set=st, model=m, scenario=s["scenario"], seed=s["seed"], fold=s["fold"],
                                         split=f"{s['seed']}_{s['fold']}", threshold_rule=rule, threshold=t,
                                         n_test=len(te), **scores(y[te], probs[m], t)))
                f.write(json.dumps(dict(scenario=s["scenario"], seed=s["seed"], fold=s["fold"], test=te.tolist(),
                                        y_true=y[te].tolist(), threshold=thr,
                                        prob={m: np.round(p, 6).tolist() for m, p in probs.items()})) + "\n")
                print(f"  {st} split {k + 1}/{len(sp)} {s['scenario']} {time.time() - t0:.0f}s", flush=True)
        save(pd.DataFrame(recs), tdir / "metrics_per_split.csv")  # after each set; other sets already saved are kept
    print("saved", tdir / "metrics_per_split.csv")


def save(new, path):
    if Path(path).exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.set.isin(new.set.unique())], new], ignore_index=True)
    new.to_csv(path, index=False)
