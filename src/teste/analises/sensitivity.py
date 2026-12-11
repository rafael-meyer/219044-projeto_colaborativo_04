"""TEST — cleaning effect and sensitivity analyses for the block experiment (plan section 5, items 5-6).

Variants:
  main            data_clean.csv (302: repeats and the minor removed)
  with_duplicates same cleaning but keeping the 16 repeated submissions (318)
  complete_cases  main without rows that have any missing predictor
  valid_age_only  main without the 12 rows whose birth date is a typo
  srq_cutoff_8    main, SRQ target = SRQ-20 >= 8 (SRQ only)
Models: Linear (logistic/Ridge, C/alpha tuned in inner 3-fold) and Random Forest with fixed parameters
(300 trees, min_samples_leaf=5, max_features=0.3) to keep the run short.
Validation: stratified 5-fold x 5 seeds, plus SP<->other states and Mar-Apr<->May+ 2020 (as in run_blocks.py).
Outputs: results/tables/teste/sensitivity_per_split.csv and sensitivity_summary.csv.
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_blocks import load, metrics, splits  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(n, len(x))).mean(1), [2.5, 97.5])


def model(name, task):
    imp = SimpleImputer(strategy="median")
    if name == "Linear":
        if task == "srq":
            return GridSearchCV(make_pipeline(imp, StandardScaler(), LogisticRegression(max_iter=2000)),
                                {"logisticregression__C": list(np.logspace(-3, 2, 12))}, scoring="roc_auc",
                                cv=StratifiedKFold(3, shuffle=True, random_state=0))
        return GridSearchCV(make_pipeline(imp, StandardScaler(), Ridge()), {"ridge__alpha": list(np.logspace(-2, 3, 12))},
                            scoring="neg_root_mean_squared_error", cv=KFold(3, shuffle=True, random_state=0))
    kw = dict(n_estimators=300, min_samples_leaf=5, max_features=0.3, random_state=0, n_jobs=-1)
    return make_pipeline(imp, RandomForestClassifier(**kw) if task == "srq" else RandomForestRegressor(**kw))


def variant_data(name, args):
    path = args.with_dups if name == "with_duplicates" else args.data
    X, targets, groups, cols = load(path, args.blocks)
    df = pd.read_csv(path)
    keep = np.ones(len(X), bool)
    if name == "complete_cases":
        keep = X.notna().all(axis=1).to_numpy()
    if name == "valid_age_only":
        keep = X["age"].notna().to_numpy()
    if name == "srq_cutoff_8":
        targets["srq"] = (df.srq_score >= 8).astype(int).to_numpy()
    X = X[keep].reset_index(drop=True)
    targets = {k: v[keep] for k, v in targets.items()}
    groups = groups[keep].reset_index(drop=True)
    return X, targets, groups, cols


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/processed/old/data_clean.csv")
    ap.add_argument("--with-dups", default="data/processed/old/teste/data_clean_with_duplicates.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--out", default="results/tables/teste")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for var in ["main", "with_duplicates", "complete_cases", "valid_age_only", "srq_cutoff_8"]:
        X, targets, groups, cols = variant_data(var, a)
        sp = splits(targets["srq"], groups, SEEDS)
        t0 = time.time()
        for task in (["srq"] if var == "srq_cutoff_8" else ["srq", "ucla"]):
            y = targets[task]
            for mname in ["Linear", "RandomForest"]:
                for blk, cl in cols.items():
                    for s in sp:
                        tr, te = np.array(s["train"]), np.array(s["test"])
                        m = model(mname, task).fit(X.iloc[tr][cl], y[tr])
                        p = m.predict_proba(X.iloc[te][cl])[:, 1] if task == "srq" else m.predict(X.iloc[te][cl])
                        rows.append(dict(variant=var, n=len(X), prevalence=float(targets["srq"].mean()), target=task, model=mname,
                                         block=blk, scenario=s["scenario"], split=f"{s['seed']}_{s['fold']}", **metrics(task, y[te], p)))
        print(f"{var}: n={len(X)} {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows); d.to_csv(out / "sensitivity_per_split.csv", index=False)

    summ = []
    for (var, task, mname, scen), g in d.groupby(["variant", "target", "model", "scenario"]):
        met = "roc_auc" if task == "srq" else "r2"
        w = g.pivot_table(index="split", columns="block", values=met)
        rec = dict(variant=var, n=g.n.iloc[0], target=task, model=mname, scenario=scen, metric=met,
                   B1=w.B1.mean(), B12=w.B12.mean(), B123=w.B123.mean())
        for b0, b1, lab in [("B1", "B12", "gain_habits"), ("B12", "B123", "gain_perceptions")]:
            diff = (w[b1] - w[b0]).to_numpy()
            rec[lab] = diff.mean()
            lo, hi = boot_ci(diff) if scen == "random" else (np.nan, np.nan)
            rec[lab + "_ci"] = f"[{lo:.3f}, {hi:.3f}]" if scen == "random" else ""
        summ.append(rec)
    s = pd.DataFrame(summ).round(3)
    s.to_csv(out / "sensitivity_summary.csv", index=False)
    print(s[s.scenario == "random"].drop(columns=["scenario", "metric"]).to_string(index=False))


if __name__ == "__main__":
    main()
