"""TEST — feature engineering and variable selection for TMC (SRQ-20 >= 7), digital-only set.

The 5 perceptions are binary (0/1). Variants (all built row by row, so no information crosses folds):
  base           B23 (habits + perceptions, 25 predictors)
  index          base + perception count (0-5)
  subindices     base + self-image (dissatisfied_self + appearance_concern) and emotional media relation
                 (anxious_offline + parasocial_bond + sad_series_end)
  interactions   base + the 10 pairwise products of the perceptions
  l1_selection   base, but a L1 logistic regression (C=0.1, liblinear) inside the pipeline keeps only the
                 predictors with non-zero weight, fitted on the training fold
  perc_index     perceptions + perception count only (no habits)
Models: Linear (logistic, C tuned by inner stratified 3-fold) and RandomForest (RandomizedSearchCV, 10 combinations).
Same splits as the rest of the project (25 random + state + period); decision threshold chosen in the training fold
(Youden on inner 5-fold out-of-fold probabilities). Each variant is compared with "base" on the same splits.
Outputs: results/tables/tmc/features_per_split.csv, features_summary.csv, features_vs_base.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_blocks import load, splits  # noqa: E402
from improve_tmc import boot_ci, scores, youden  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]
PERC = ["dissatisfied_self", "appearance_concern", "anxious_offline", "parasocial_bond", "sad_series_end"]
VARIANTS = ["base", "index", "subindices", "interactions", "l1_selection", "perc_index"]


def build(X, variant):
    X = X.copy()
    if variant in ("index", "perc_index"):
        X["perc_count"] = X[PERC].sum(axis=1)
    if variant == "subindices":
        X["self_image"] = X.dissatisfied_self + X.appearance_concern
        X["media_emotion"] = X.anxious_offline + X.parasocial_bond + X.sad_series_end
    if variant == "interactions":
        for i, a in enumerate(PERC):
            for b in PERC[i + 1:]:
                X[f"{a}*{b}"] = X[a] * X[b]
    if variant == "perc_index":
        X = X[PERC + ["perc_count"]]
    return X


def make(model, variant, seed):
    sel = [SelectFromModel(LogisticRegression(penalty="l1", C=0.1, solver="liblinear"))] if variant == "l1_selection" else []
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    if model == "Linear":
        return GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *sel,
                                          LogisticRegression(max_iter=3000)),
                            {"logisticregression__C": list(np.logspace(-3, 2, 20))}, scoring="roc_auc", cv=cv, n_jobs=-1)
    return RandomizedSearchCV(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *sel, RandomForestClassifier(random_state=seed, n_jobs=1)),
        {"randomforestclassifier__n_estimators": [200, 400], "randomforestclassifier__max_depth": [3, 5, 8, None],
         "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10], "randomforestclassifier__max_features": ["sqrt", 0.3, 0.5]},
        n_iter=10, scoring="roc_auc", cv=cv, random_state=seed, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/data_clean2_no_nan.csv")
    ap.add_argument("--blocks", default="src/teste/blocos_sem_horas.csv")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--models", nargs="+", default=["Linear", "RandomForest"])
    ap.add_argument("--out", default="results/tables/tmc")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X0, targets, groups, cols = load(a.data, a.blocks)
    X0 = X0[cols["B123"]]
    bl = pd.read_csv(a.blocks)
    digital = [v for v, b in zip(bl.iloc[:, 0], bl.iloc[:, 1]) if b in (2, 3) and v in X0.columns]
    y = targets["srq"].astype(int)
    sp = splits(targets["srq"], groups, SEEDS)
    recs = []
    for v in ["base"] + [x for x in a.variants if x != "base"]:
        X = build(X0[digital], v)
        for m in a.models:
            for s in sp:
                tr, te = np.array(s["train"]), np.array(s["test"])
                seed = s["seed"] or SEEDS[0]
                oof = np.zeros(len(tr))
                for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(X.iloc[tr], y[tr]):
                    oof[ite] = make(m, v, seed).fit(X.iloc[tr[itr]], y[tr[itr]]).predict_proba(X.iloc[tr[ite]])[:, 1]
                t = youden(y[tr], oof)
                p = make(m, v, seed).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
                recs.append(dict(variant=v, model=m, scenario=s["scenario"], split=f"{s['seed']}_{s['fold']}",
                                 n_predictors=X.shape[1], threshold=t, **scores(y[te], p, t)))
            print(f"{v} {m} done ({X.shape[1]} predictors)", flush=True)
        pd.DataFrame(recs).to_csv(out / "features_per_split.csv", index=False)
    d = pd.DataFrame(recs)
    s = d.groupby(["scenario", "variant", "model"])[["roc_auc", "balanced_accuracy", "sensitivity", "specificity"]].mean().round(4)
    s.reset_index().to_csv(out / "features_summary.csv", index=False)
    comp = []
    r = d[d.scenario == "random"]
    for (v, m), g in r.groupby(["variant", "model"]):
        if v == "base":
            continue
        b = r[(r.variant == "base") & (r.model == m)].set_index("split")
        g = g.set_index("split")
        for met in ["roc_auc", "balanced_accuracy"]:
            diff = (g[met] - b[met]).to_numpy()
            lo, hi = boot_ci(diff)
            comp.append(dict(variant=v, model=m, metric=met, diff_vs_base=diff.mean(), ci_low=lo, ci_high=hi,
                             splits_better=f"{int((diff > 0).sum())}/{len(diff)}"))
    c = pd.DataFrame(comp).round(4)
    c.to_csv(out / "features_vs_base.csv", index=False)
    print(s.loc["random"].to_string()); print(c.to_string(index=False))
    print(s.drop("random").reset_index().pivot_table(index=["variant"], columns=["model", "scenario"], values="roc_auc").round(3).to_string())


if __name__ == "__main__":
    main()
