"""TEST — improving TMC (SRQ-20 >= 7) classification: decision threshold + ensemble.

Predictors: a variable set from the blocks file (default B23 = digital only: habits + perceptions).
Splits: the same as src/teste/run_blocks.py (25 random = stratified 5-fold x 5 seeds, plus state and period).
Base models, all with median imputation fitted on the training fold:
  Linear        logistic regression, C tuned by inner stratified 3-fold (ROC-AUC)
  RandomForest  RandomizedSearchCV, --n-iter combinations, inner 3-fold
  TabPFN        TabPFN v2 classifier, no tuning (weights must be available offline)
  TabICL        TabICL classifier (checkpoint tabicl-classifier-v2-20260212.ckpt, --tabicl-path), no tuning
Ensemble: mean of the three predicted probabilities (soft voting); "Ensemble_LR_TabPFN" = mean of Linear and TabPFN.
Decision threshold: for every model, out-of-fold probabilities inside the training fold (inner stratified 5-fold,
same pipeline) give the threshold that maximises Youden's J (sensitivity + specificity - 1); that threshold is
applied to the test fold. The 0.5 threshold is reported too. The test fold is never used to choose anything.
Output: results/tmc/<name>.json (per split: y_true, probabilities, thresholds) and
results/tables/tmc/<name>_per_split.csv, <name>_summary.csv, <name>_vs_linear.csv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_blocks import BLOCKS, load, splits  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]


def linear(seed):
    return GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000)),
                        {"logisticregression__C": list(np.logspace(-3, 2, 20))}, scoring="roc_auc",
                        cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=-1)


def forest(seed, n_iter):
    return RandomizedSearchCV(
        make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=seed, n_jobs=1)),
        {"randomforestclassifier__n_estimators": [200, 400], "randomforestclassifier__max_depth": [3, 5, 8, None],
         "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10], "randomforestclassifier__max_features": ["sqrt", 0.3, 0.5]},
        n_iter=n_iter, scoring="roc_auc", cv=StratifiedKFold(3, shuffle=True, random_state=seed), random_state=seed, n_jobs=-1)


class TabPFNPipe:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        from tabpfn import TabPFNClassifier
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.m = TabPFNClassifier(random_state=self.seed).fit(self.imp.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.imp.transform(X))


class TabICLPipe:
    path = None  # set from --tabicl-path

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        from tabicl import TabICLClassifier
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.m = TabICLClassifier(random_state=self.seed, model_path=self.path,
                                  allow_auto_download=False).fit(self.imp.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.imp.transform(X))


def make(name, seed, n_iter):
    return {"Linear": lambda: linear(seed), "RandomForest": lambda: forest(seed, n_iter),
            "TabPFN": lambda: TabPFNPipe(seed), "TabICL": lambda: TabICLPipe(seed)}[name]()


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(np.clip(thr[int(np.argmax(j))], 0, 1))


def scores(y, p, t):
    yhat = (p >= t).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), balanced_accuracy=balanced_accuracy_score(y, yhat),
                sensitivity=recall_score(y, yhat), specificity=recall_score(y, yhat, pos_label=0),
                f1=f1_score(y, yhat), brier=brier_score_loss(y, p))


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(n, len(x))).mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/data_clean2_no_nan.csv")
    ap.add_argument("--blocks", default="src/teste/blocos_sem_horas.csv")
    ap.add_argument("--set", default="B23", choices=list(BLOCKS), help="variable set (default B23 = digital only)")
    ap.add_argument("--models", nargs="+", default=["Linear", "RandomForest", "TabPFN"])
    ap.add_argument("--n-iter", type=int, default=10, help="random-forest search size")
    ap.add_argument("--scenarios", nargs="+", default=["random", "state", "period"])
    ap.add_argument("--name", default="tmc_threshold_ensemble")
    ap.add_argument("--tabicl-path", default=str(Path.home() / ".cache/tabicl/tabicl-classifier-v2-20260212.ckpt"))
    a = ap.parse_args()
    TabICLPipe.path = a.tabicl_path
    Path("results/tmc").mkdir(parents=True, exist_ok=True)
    tdir = Path("results/tables/tmc"); tdir.mkdir(parents=True, exist_ok=True)

    X, targets, groups, cols = load(a.data, a.blocks)
    X = X[cols[a.set]]
    y = targets["srq"].astype(int)
    sp = [s for s in splits(targets["srq"], groups, SEEDS) if s["scenario"] in a.scenarios]
    print(f"{len(X)} people, {X.shape[1]} predictors ({a.set}), {len(sp)} splits, models {a.models}", flush=True)

    recs, t0 = [], time.time()
    for k, s in enumerate(sp):
        tr, te = np.array(s["train"]), np.array(s["test"])
        seed = s["seed"] or SEEDS[0]
        inner = StratifiedKFold(5, shuffle=True, random_state=seed)
        probs, thr = {}, {}
        oof = {m: np.zeros(len(tr)) for m in a.models}
        for itr, ite in inner.split(X.iloc[tr], y[tr]):
            for m in a.models:
                est = make(m, seed, a.n_iter).fit(X.iloc[tr[itr]], y[tr[itr]])
                oof[m][ite] = est.predict_proba(X.iloc[tr[ite]])[:, 1]
        for m in a.models:
            est = make(m, seed, a.n_iter).fit(X.iloc[tr], y[tr])
            probs[m] = est.predict_proba(X.iloc[te])[:, 1]
            thr[m] = youden(y[tr], oof[m])
        ens = {"Ensemble": [m for m in ["Linear", "RandomForest", "TabPFN"] if m in a.models],
               "Ensemble_LR_TabPFN": [m for m in ["Linear", "TabPFN"] if m in a.models]}
        for e, members in ens.items():
            if len(members) >= 2:
                probs[e] = np.mean([probs[m] for m in members], axis=0)
                thr[e] = youden(y[tr], np.mean([oof[m] for m in members], axis=0))
        for m, p in probs.items():
            for rule, t in [("0.5", 0.5), ("youden", thr[m])]:
                recs.append(dict(model=m, scenario=s["scenario"], split=f"{s['seed']}_{s['fold']}", threshold_rule=rule,
                                 threshold=t, **scores(y[te], p, t)))
        json_split = dict(scenario=s["scenario"], seed=s["seed"], fold=s["fold"], test=te.tolist(), y_true=y[te].tolist(),
                          prob={m: np.round(p, 6).tolist() for m, p in probs.items()}, threshold=thr)
        with open(f"results/tmc/{a.name}.jsonl", "a" if k else "w") as f:
            f.write(json.dumps(json_split) + "\n")
        print(f"split {k + 1}/{len(sp)} ({s['scenario']}) {time.time() - t0:.0f}s", flush=True)

    d = pd.DataFrame(recs).drop(columns="_y", errors="ignore")
    d.to_csv(tdir / f"{a.name}_per_split.csv", index=False)
    mets = ["roc_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "brier", "threshold"]
    s = d.groupby(["scenario", "model", "threshold_rule"])[mets].mean().round(4).reset_index()
    s.to_csv(tdir / f"{a.name}_summary.csv", index=False)

    comp = []
    for (sc, rule), g in d.groupby(["scenario", "threshold_rule"]):
        base = g[g.model == "Linear"].set_index("split")
        for m, gm in g.groupby("model"):
            if m == "Linear":
                continue
            gm = gm.set_index("split")
            for met in ["roc_auc", "balanced_accuracy", "sensitivity", "specificity"]:
                diff = (gm[met] - base[met]).dropna().to_numpy()
                lo, hi = boot_ci(diff) if sc == "random" else (np.nan, np.nan)
                comp.append(dict(scenario=sc, threshold_rule=rule, model=m, metric=met, diff_vs_linear=diff.mean(),
                                 ci_low=lo, ci_high=hi))
    # threshold effect within each model (youden - 0.5), random splits
    for m, g in d[d.scenario == "random"].groupby("model"):
        w = g.pivot(index="split", columns="threshold_rule", values="balanced_accuracy")
        diff = (w["youden"] - w["0.5"]).to_numpy()
        lo, hi = boot_ci(diff)
        comp.append(dict(scenario="random", threshold_rule="youden - 0.5", model=m, metric="balanced_accuracy",
                         diff_vs_linear=diff.mean(), ci_low=lo, ci_high=hi))
    c = pd.DataFrame(comp).round(4)
    c.to_csv(tdir / f"{a.name}_vs_linear.csv", index=False)
    print(s[s.scenario == "random"].to_string(index=False))
    print(c[(c.scenario == "random")].to_string(index=False))
    print(s[s.scenario != "random"][["scenario", "model", "threshold_rule", "roc_auc", "balanced_accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
