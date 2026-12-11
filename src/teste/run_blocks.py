"""TEST — incremental value of variable blocks for predicting SRQ-20 and UCLA-BR.

Nested predictor sets (src/teste/blocos.csv):
  B1 = sociodemographic; B12 = B1 + objective habits; B123 = B12 + perceptions.
Targets:
  srq  -> classification, target_cmd (SRQ-20 >= 7); metrics ROC-AUC, balanced accuracy, F1, Brier;
  ucla -> regression, ucla_score (0-60); metrics R2, RMSE, MAE (no MAPE: the score has zeros).
Neither scale is ever a predictor.
Validation (same splits for every block, model and target):
  random: stratified 5-fold x 5 seeds (25 splits; stratified on target_cmd);
  state:  SP -> other states and the reverse; period: Mar-Apr 2020 -> May 2020+ and the reverse.
Baselines are tuned inside each training set only (randomized search, inner 3-fold).
Missing predictors are imputed with the training-fold median. Output: one JSON with splits,
predictions, true values and per-split metrics.
"""
import argparse, json, platform, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score, mean_absolute_error,
                             r2_score, roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BLOCKS = {"B1": [1], "B12": [1, 2], "B123": [1, 2, 3], "B2": [2], "B3": [3], "B23": [2, 3]}
DEFAULT_SETS = ["B1", "B12", "B123"]


def load(clean, blocks_csv):
    df = pd.read_csv(clean)
    bl = pd.read_csv(blocks_csv)
    X = df[bl.variable].copy()
    X["sex"] = X["sex"].map({"female": 1, "male": 0})
    X = X.astype(float)
    groups = pd.DataFrame({"state_sp": df.region_group.map({"SP": 1, "other": 0}),
                           "period_early": (df.collection_period == "Mar-Apr 2020").astype(int)})
    targets = {"srq": df.target_cmd.astype(int).to_numpy(), "ucla": df.ucla_score.astype(float).to_numpy()}
    cols = {k: bl[bl.block.isin(v)].variable.tolist() for k, v in BLOCKS.items()}
    return X, targets, groups, cols


def splits(y_cls, groups, seeds):
    out = []
    for s in seeds:
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y_cls)), y_cls)):
            out.append(dict(scenario="random", seed=s, fold=str(k), train=tr.tolist(), test=te.tolist()))
    for col, name, a, b in [("state_sp", "state", "SP", "other"), ("period_early", "period", "early", "late")]:
        g = groups[col].to_numpy()
        ia, ib = np.where(g == 1)[0], np.where(g == 0)[0]
        out += [dict(scenario=name, seed=None, fold=f"{a}->{b}", train=ia.tolist(), test=ib.tolist()),
                dict(scenario=name, seed=None, fold=f"{b}->{a}", train=ib.tolist(), test=ia.tolist())]
    return out


def models(task, seed):
    from catboost import CatBoostClassifier, CatBoostRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor
    from xgboost import XGBClassifier, XGBRegressor
    imp = lambda: SimpleImputer(strategy="median")
    c = task == "srq"
    p = lambda n: lambda d: {f"{n}__{k}": v for k, v in d.items()}
    rf, xg, lg, cb, ml = (p("randomforest" + ("classifier" if c else "regressor")), p("xgb" + ("classifier" if c else "regressor")),
                          p("lgbm" + ("classifier" if c else "regressor")), p("catboost" + ("classifier" if c else "regressor")),
                          p("mlp" + ("classifier" if c else "regressor")))
    lin = (make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=2000)), {"logisticregression__C": list(np.logspace(-3, 2, 20))}) if c else \
          (make_pipeline(imp(), StandardScaler(), Ridge()), {"ridge__alpha": list(np.logspace(-2, 3, 20))})
    return {
        "Linear": lin,
        "RandomForest": (make_pipeline(imp(), (RandomForestClassifier if c else RandomForestRegressor)(random_state=seed, n_jobs=1)),
                         rf({"n_estimators": [200, 400], "max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5, 10],
                             "max_features": ["sqrt", 0.3, 0.5]})),
        "XGBoost": (make_pipeline(imp(), XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1) if c else XGBRegressor(random_state=seed, n_jobs=1)),
                    xg({"n_estimators": [100, 200, 400], "max_depth": [2, 3, 4], "learning_rate": [0.01, 0.03, 0.1],
                        "subsample": [0.7, 1.0], "colsample_bytree": [0.5, 0.8, 1.0], "min_child_weight": [1, 5]})),
        "LightGBM": (make_pipeline(imp(), (LGBMClassifier if c else LGBMRegressor)(random_state=seed, verbose=-1, n_jobs=1)),
                     lg({"n_estimators": [100, 200, 400], "num_leaves": [4, 8, 16], "learning_rate": [0.01, 0.03, 0.1],
                         "min_child_samples": [5, 10, 20], "colsample_bytree": [0.5, 0.8, 1.0]})),
        "CatBoost": (make_pipeline(imp(), (CatBoostClassifier if c else CatBoostRegressor)(random_seed=seed, verbose=0, thread_count=1,
                                                                                            train_dir="/tmp/catboost_info")),
                     cb({"iterations": [200, 500], "depth": [3, 4, 6], "learning_rate": [0.01, 0.03, 0.1], "l2_leaf_reg": [1, 3, 10]})),
        "MLP": (make_pipeline(imp(), StandardScaler(), (MLPClassifier if c else MLPRegressor)(max_iter=2000, early_stopping=True, random_state=seed)),
                ml({"hidden_layer_sizes": [(16,), (32,), (32, 16)], "alpha": list(np.logspace(-4, 1, 10)),
                    "learning_rate_init": [1e-3, 3e-3, 1e-2]})),
    }


def foundation(task, seed):
    out = {}
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        out["TabPFN"] = (lambda: TabPFNClassifier(random_state=seed)) if task == "srq" else (lambda: TabPFNRegressor(random_state=seed))
    except Exception as e:
        print("TabPFN unavailable:", e)
    try:
        from tabicl import TabICLClassifier
        if task == "srq":
            out["TabICL"] = lambda: TabICLClassifier(random_state=seed)
    except Exception as e:
        print("TabICL unavailable:", e)
    return out


def metrics(task, y, p):
    if task == "srq":
        return dict(roc_auc=roc_auc_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p >= .5),
                    f1=f1_score(y, p >= .5), brier=brier_score_loss(y, p))
    return dict(r2=r2_score(y, p), rmse=root_mean_squared_error(y, p), mae=mean_absolute_error(y, p))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/processed/old/data_clean.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--output", default="results/teste/blocks_results.json")
    ap.add_argument("--targets", nargs="+", default=["srq", "ucla"], choices=["srq", "ucla"])
    ap.add_argument("--seeds", type=int, nargs=5, default=[11, 23, 37, 41, 53])
    ap.add_argument("--n-iter", type=int, default=10)
    ap.add_argument("--foundation", action="store_true")
    ap.add_argument("--foundation-models", nargs="+", default=["TabPFN"], choices=["TabPFN", "TabICL"],
                    help="foundation models to run with --foundation (each needs its weights available offline)")
    ap.add_argument("--block-sets", nargs="+", default=DEFAULT_SETS, choices=list(BLOCKS),
                    help="variable sets to fit (B2 = habits only, B3 = perceptions only, B23 = digital only)")
    a = ap.parse_args()
    X, targets, groups, cols = load(a.data, a.blocks)
    cols = {k: v for k, v in cols.items() if k in a.block_sets}
    sp = splits(targets["srq"], groups, a.seeds)
    recs = []
    for task in a.targets:
        y = targets[task]
        for name, (est, grid) in models(task, a.seeds[0]).items():
            t0 = time.time()
            for blk, cl in cols.items():
                for s in sp:
                    tr, te = np.array(s["train"]), np.array(s["test"])
                    rs = s["seed"] or a.seeds[0]
                    inner = StratifiedKFold(3, shuffle=True, random_state=rs) if task == "srq" else KFold(3, shuffle=True, random_state=rs)
                    search = RandomizedSearchCV(est, grid, n_iter=a.n_iter, random_state=rs, n_jobs=-1, cv=inner,
                                                scoring="roc_auc" if task == "srq" else "neg_root_mean_squared_error")
                    search.fit(X.iloc[tr][cl], y[tr])
                    p = search.predict_proba(X.iloc[te][cl])[:, 1] if task == "srq" else search.predict(X.iloc[te][cl])
                    recs.append(dict(target=task, model=name, family="baseline", block=blk, scenario=s["scenario"], seed=s["seed"],
                                     fold=s["fold"], y_true=y[te].tolist(), y_pred=np.round(p, 6).tolist(), metrics=metrics(task, y[te], p)))
            print(f"{task} {name}: {time.time() - t0:.0f}s", flush=True)
        if a.foundation:
            for name, make in foundation(task, a.seeds[0]).items():
                if name not in a.foundation_models:
                    continue
                try:
                    new = []
                    for blk, cl in cols.items():
                        for s in sp:
                            tr, te = np.array(s["train"]), np.array(s["test"])
                            imp = SimpleImputer(strategy="median").fit(X.iloc[tr][cl])
                            m = make().fit(imp.transform(X.iloc[tr][cl]), y[tr])
                            p = m.predict_proba(imp.transform(X.iloc[te][cl]))[:, 1] if task == "srq" else m.predict(imp.transform(X.iloc[te][cl]))
                            new.append(dict(target=task, model=name, family="foundation", block=blk, scenario=s["scenario"], seed=s["seed"],
                                            fold=s["fold"], y_true=y[te].tolist(), y_pred=np.round(p, 6).tolist(), metrics=metrics(task, y[te], p)))
                    recs += new
                    print(f"{task} {name} done", flush=True)
                except Exception as e:  # e.g. weights not available offline: skip this model, keep the rest
                    print(f"{task} {name} skipped: {type(e).__name__}: {str(e)[:200]}", flush=True)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(), protocol=__doc__.strip(), data=a.data, seeds=a.seeds,
                   n_iter=a.n_iter, blocks=cols, n_rows=len(X), splits=sp, results=recs,
                   versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__)),
              open(a.output, "w"))
    print("saved", a.output)


if __name__ == "__main__":
    main()
