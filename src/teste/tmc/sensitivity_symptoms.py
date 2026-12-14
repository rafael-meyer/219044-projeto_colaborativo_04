"""TEST — sensitivity: does the digital model still discriminate TMC without the perceptions closest to symptoms?

anxious_offline ("anxious when offline") and dissatisfied_self ("dissatisfied with oneself") resemble SRQ-20
symptoms (nervousness, feeling worthless). If the model relied only on them, part of the prediction could be the
same construct measured twice. Variants (digital-only set, blocks 2 + 3):
  final            habits + 5 perceptions + perception count (0-5)          [final model]
  no_symptom_like  habits + 3 perceptions (appearance_concern, parasocial_bond, sad_series_end) + their count (0-3)
  no_symptom_noidx habits + the same 3 perceptions, no count
  habits_only      habits only (no perception)
Models: Linear (logistic, C tuned in inner 3-fold) and RandomForest (10-combination random search), as in
src/teste/tmc/features_tmc.py. Same splits (25 random + state + period), Youden threshold chosen in the training fold.
Outputs: results/tables/tmc/symptoms_per_split.csv, symptoms_summary.csv, symptoms_vs_final.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_blocks import load, splits  # noqa: E402
from improve_tmc import boot_ci, scores, youden  # noqa: E402
from features_tmc import make  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]
PERC = ["dissatisfied_self", "appearance_concern", "anxious_offline", "parasocial_bond", "sad_series_end"]
SYMPTOM_LIKE = ["anxious_offline", "dissatisfied_self"]
KEEP = [p for p in PERC if p not in SYMPTOM_LIKE]


def build(X, habits, v):
    if v == "final":
        X = X[habits + PERC].copy(); X["perc_count"] = X[PERC].sum(axis=1)
    elif v == "no_symptom_like":
        X = X[habits + KEEP].copy(); X["perc_count"] = X[KEEP].sum(axis=1)
    elif v == "no_symptom_noidx":
        X = X[habits + KEEP].copy()
    else:
        X = X[habits].copy()
    return X


def main(data="data/processed/data_clean2_no_nan.csv", blocks="src/teste/blocos_sem_horas.csv", out="results/tables/tmc"):
    X0, targets, groups, cols = load(data, blocks)
    bl = pd.read_csv(blocks)
    habits = [v for v, b in zip(bl.iloc[:, 0], bl.iloc[:, 1]) if b == 2 and v in X0.columns]
    y = targets["srq"].astype(int)
    sp = splits(targets["srq"], groups, SEEDS)
    recs = []
    for v in ["final", "no_symptom_like", "no_symptom_noidx", "habits_only"]:
        X = build(X0, habits, v)
        for m in ["Linear", "RandomForest"]:
            for s in sp:
                tr, te = np.array(s["train"]), np.array(s["test"])
                seed = s["seed"] or SEEDS[0]
                oof = np.zeros(len(tr))
                for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(X.iloc[tr], y[tr]):
                    oof[ite] = make(m, "base", seed).fit(X.iloc[tr[itr]], y[tr[itr]]).predict_proba(X.iloc[tr[ite]])[:, 1]
                t = youden(y[tr], oof)
                p = make(m, "base", seed).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
                recs.append(dict(variant=v, model=m, scenario=s["scenario"], split=f"{s['seed']}_{s['fold']}",
                                 n_predictors=X.shape[1], threshold=t, **scores(y[te], p, t)))
            print(f"{v} {m} done ({X.shape[1]} predictors)", flush=True)
    d = pd.DataFrame(recs)
    Path(out).mkdir(parents=True, exist_ok=True)
    d.to_csv(Path(out) / "symptoms_per_split.csv", index=False)
    rows = []
    for (sc, v, m), g in d.groupby(["scenario", "variant", "model"]):
        r = dict(scenario=sc, variant=v, model=m)
        for met in ["roc_auc", "balanced_accuracy", "sensitivity", "specificity"]:
            r[met] = g[met].mean()
            if sc == "random":
                r[met + "_ci_low"], r[met + "_ci_high"] = boot_ci(g[met].to_numpy())
        rows.append(r)
    s = pd.DataFrame(rows).round(4)
    s.to_csv(Path(out) / "symptoms_summary.csv", index=False)
    comp = []
    r = d[d.scenario == "random"]
    for (v, m), g in r.groupby(["variant", "model"]):
        if v == "final":
            continue
        b = r[(r.variant == "final") & (r.model == m)].set_index("split")
        g = g.set_index("split")
        for met in ["roc_auc", "balanced_accuracy"]:
            diff = (g[met] - b[met]).to_numpy(); lo, hi = boot_ci(diff)
            comp.append(dict(variant=v, model=m, metric=met, diff_vs_final=diff.mean(), ci_low=lo, ci_high=hi))
    c = pd.DataFrame(comp).round(4)
    c.to_csv(Path(out) / "symptoms_vs_final.csv", index=False)
    print(s[s.scenario == "random"][["variant", "model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high",
                                     "balanced_accuracy", "balanced_accuracy_ci_low", "balanced_accuracy_ci_high"]].to_string(index=False))
    print(c.to_string(index=False))
    print(s[s.scenario != "random"].pivot_table(index=["variant"], columns=["model", "scenario"], values="roc_auc").round(3).to_string())


if __name__ == "__main__":
    main()
