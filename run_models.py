"""Run the model comparison protocol and save everything to JSON.

Protocol (classification, target = common mental disorder, SRQ-20 >= 7):
- random: stratified 5-fold CV with shuffling, repeated with five distinct seeds (25 test splits);
- state: train on Sao Paulo, test on other states, and the reverse (2 splits);
- period: train on Mar-Apr 2020, test on May 2020 onward, and the reverse (2 splits).
Baselines are tuned inside each training set only (randomized search, inner stratified 3-fold CV,
ROC-AUC). Missing predictor values are imputed with the training-fold median.
Foundation models (TabPFN v2, TabICL) run without tuning when installed (--foundation).
Metrics per split: ROC-AUC, balanced accuracy, F1, Brier score.
"""
import argparse
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from read_data import read_data


def build_models(seed):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "LogReg": (make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=2000)),
                   {"logisticregression__C": list(np.logspace(-3, 2, 20))}),
        "RandomForest": (make_pipeline(imp(), RandomForestClassifier(random_state=seed, n_jobs=1)),
                         {"randomforestclassifier__n_estimators": [200, 400],
                          "randomforestclassifier__max_depth": [3, 5, 8, None],
                          "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10],
                          "randomforestclassifier__max_features": ["sqrt", 0.3, 0.5]}),
        "XGBoost": (make_pipeline(imp(), XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1)),
                    {"xgbclassifier__n_estimators": [100, 200, 400], "xgbclassifier__max_depth": [2, 3, 4],
                     "xgbclassifier__learning_rate": [0.01, 0.03, 0.1], "xgbclassifier__subsample": [0.7, 1.0],
                     "xgbclassifier__colsample_bytree": [0.5, 0.8, 1.0], "xgbclassifier__min_child_weight": [1, 5]}),
        "LightGBM": (make_pipeline(imp(), LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1)),
                     {"lgbmclassifier__n_estimators": [100, 200, 400], "lgbmclassifier__num_leaves": [4, 8, 16],
                      "lgbmclassifier__learning_rate": [0.01, 0.03, 0.1], "lgbmclassifier__min_child_samples": [5, 10, 20],
                      "lgbmclassifier__colsample_bytree": [0.5, 0.8, 1.0]}),
        "CatBoost": (make_pipeline(imp(), CatBoostClassifier(random_seed=seed, verbose=0, thread_count=1)),
                     {"catboostclassifier__iterations": [200, 500], "catboostclassifier__depth": [3, 4, 6],
                      "catboostclassifier__learning_rate": [0.01, 0.03, 0.1], "catboostclassifier__l2_leaf_reg": [1, 3, 10]}),
        "MLP": (make_pipeline(imp(), StandardScaler(), MLPClassifier(max_iter=2000, early_stopping=True, random_state=seed)),
                {"mlpclassifier__hidden_layer_sizes": [(16,), (32,), (32, 16)],
                 "mlpclassifier__alpha": list(np.logspace(-4, 1, 10)),
                 "mlpclassifier__learning_rate_init": [1e-3, 3e-3, 1e-2]}),
    }


def build_foundation(seed):
    out = {}
    try:
        from tabpfn import TabPFNClassifier
        out["TabPFN"] = lambda: TabPFNClassifier(random_state=seed)
    except Exception as e:
        print("TabPFN unavailable:", e)
    try:
        from tabicl import TabICLClassifier
        out["TabICL"] = lambda: TabICLClassifier(random_state=seed)
    except Exception as e:
        print("TabICL unavailable:", e)
    return out


def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p >= 0.5),
            "f1": f1_score(y, p >= 0.5), "brier": brier_score_loss(y, p)}


def make_splits(y, groups, seeds):
    splits = []
    for s in seeds:
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y)):
            splits.append({"scenario": "random", "seed": s, "fold": k, "train": tr.tolist(), "test": te.tolist()})
    for col, name, a, b in [("group_state_sp", "state", "SP", "other"), ("group_period_early", "period", "early", "late")]:
        g = groups[col].to_numpy()
        ia, ib = np.where(g == 1)[0], np.where(g == 0)[0]   # rows with missing group are left out
        splits.append({"scenario": name, "seed": None, "fold": f"{a}->{b}", "train": ia.tolist(), "test": ib.tolist()})
        splits.append({"scenario": name, "seed": None, "fold": f"{b}->{a}", "train": ib.tolist(), "test": ia.tolist()})
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/data.csv")
    ap.add_argument("--output", default="results/model_results.json")
    ap.add_argument("--target", default="target_cmd")
    ap.add_argument("--seeds", type=int, nargs=5, default=[11, 23, 37, 41, 53])
    ap.add_argument("--n-iter", type=int, default=15, help="random-search candidates per split")
    ap.add_argument("--foundation", action="store_true", help="also run TabPFN and TabICL if installed")
    a = ap.parse_args()
    if len(set(a.seeds)) != 5:
        raise ValueError("Give five distinct seeds.")

    X, y, groups = read_data(a.data, a.target)
    yv = y.to_numpy()
    splits = make_splits(yv, groups, a.seeds)
    models = build_models(a.seeds[0])
    foundation = build_foundation(a.seeds[0]) if a.foundation else {}
    records = []
    for name, (est, grid) in models.items():
        t0 = time.time()
        for sp in splits:
            tr, te = np.array(sp["train"]), np.array(sp["test"])
            rs = sp["seed"] if sp["seed"] is not None else a.seeds[0]
            search = RandomizedSearchCV(est, grid, n_iter=a.n_iter, scoring="roc_auc", random_state=rs, n_jobs=-1,
                                        cv=StratifiedKFold(3, shuffle=True, random_state=rs))
            search.fit(X.iloc[tr], yv[tr])
            p = search.predict_proba(X.iloc[te])[:, 1]
            records.append({"model": name, "family": "baseline", "scenario": sp["scenario"], "seed": sp["seed"],
                            "fold": sp["fold"], "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                                                                for k, v in search.best_params_.items()},
                            "y_true": yv[te].tolist(), "y_prob": p.round(6).tolist(), "metrics": metrics(yv[te], p)})
        print(f"{name}: {time.time() - t0:.0f}s")
    for name, make in foundation.items():
        t0 = time.time()
        for sp in splits:
            tr, te = np.array(sp["train"]), np.array(sp["test"])
            imp = SimpleImputer(strategy="median").fit(X.iloc[tr])
            p = make().fit(imp.transform(X.iloc[tr]), yv[tr]).predict_proba(imp.transform(X.iloc[te]))[:, 1]
            records.append({"model": name, "family": "foundation", "scenario": sp["scenario"], "seed": sp["seed"],
                            "fold": sp["fold"], "best_params": None, "y_true": yv[te].tolist(),
                            "y_prob": p.round(6).tolist(), "metrics": metrics(yv[te], p)})
        print(f"{name}: {time.time() - t0:.0f}s")

    summary = {}
    for r in records:
        summary.setdefault(r["model"], {}).setdefault(r["scenario"], []).append(r["metrics"])
    summary = {m: {s: {k: {"mean": float(np.mean([x[k] for x in v])), "std": float(np.std([x[k] for x in v], ddof=1))}
                       for k in v[0]} for s, v in d.items()} for m, d in summary.items()}

    import pandas, xgboost, lightgbm, catboost
    out = {"created_utc": datetime.now(timezone.utc).isoformat(), "data": a.data, "target": a.target,
           "predictors": list(X.columns), "n_rows": len(X), "seeds": a.seeds, "n_iter": a.n_iter,
           "protocol": __doc__.strip(), "splits": splits, "results": records, "summary": summary,
           "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pandas.__version__,
                        "numpy": np.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                        "catboost": catboost.__version__}}
    from pathlib import Path
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.output, "w"), indent=1)
    print("saved", a.output)


if __name__ == "__main__":
    main()
