"""TEST — group base data_clean2_no_nan.csv vs current base data_clean.csv, both without study_work_h_week.

1. Writes data/processed/old/teste/data_clean2_no_nan_sem_horas.csv (the group's file minus study_work_h_week;
   the original file is not changed).
2. Cell-by-cell comparison of the two bases on the people they share (by id).
3. Prediction: blocks 1+2+3 without study_work_h_week; Linear (logistic / Ridge, tuned in inner 3-fold) and
   Random Forest (300 trees, min_samples_leaf=5, max_features=0.3); median imputation inside each fold
   (the group base has almost no gaps, so this barely acts on it). The same 25 splits (stratified 5-fold x 5 seeds)
   over the shared people; each base trains on its own values and both are scored on the same test people.
Outputs: results/tables/teste/clean2_cell_differences.csv, clean2_vs_current_per_split.csv, clean2_vs_current_summary.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_blocks import load  # noqa: E402
from treatment_variants import boot_ci, model, score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

SEEDS = [11, 23, 37, 41, 53]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--current", default="data/processed/old/data_clean.csv")
    ap.add_argument("--group", default="data/processed/data_clean2_no_nan.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--out", default="results/tables/teste")
    ap.add_argument("--data-out", default="data/processed/old/teste/data_clean2_no_nan_sem_horas.csv")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    g = pd.read_csv(a.group)
    Path(a.data_out).parent.mkdir(parents=True, exist_ok=True)
    g.drop(columns="study_work_h_week").to_csv(a.data_out, index=False)
    print(f"written {a.data_out}: {g.shape[0]} rows, {g.shape[1] - 1} columns")

    Xc, tc, gc, cols = load(a.current, a.blocks)
    Xg, tg, gg, _ = load(a.group, a.blocks)
    feats = [c for c in cols["B123"] if c != "study_work_h_week"]
    idc, idg = pd.read_csv(a.current).id, g.id
    shared = sorted(set(idc) & set(idg))
    print(f"current: {len(idc)} people; group: {len(idg)}; shared: {len(shared)}; "
          f"only in current: {sorted(set(idc) - set(idg))}")
    Xc = Xc.set_index(idc).loc[shared, feats]
    Xg = Xg.set_index(idg).loc[shared, feats]
    yc = {k: pd.Series(v, index=idc).loc[shared].to_numpy() for k, v in tc.items()}
    yg = {k: pd.Series(v, index=idg).loc[shared].to_numpy() for k, v in tg.items()}
    for k in yc:
        print(f"target {k}: identical in both bases for shared people: {np.allclose(yc[k], yg[k], equal_nan=True)}")

    diff = []
    for c in feats:
        a_, b_ = Xc[c], Xg[c]
        both_nan = a_.isna() & b_.isna()
        changed = ~(np.isclose(a_.fillna(-9e9), b_.fillna(-9e9)) | both_nan)
        diff.append(dict(variable=c, missing_current=int(a_.isna().sum()), missing_group=int(b_.isna().sum()),
                         cells_different=int(changed.sum()),
                         filled_in_group=int((a_.isna() & b_.notna()).sum()),
                         value_changed=int((a_.notna() & b_.notna() & changed).sum())))
    dd = pd.DataFrame(diff)
    dd.to_csv(out / "clean2_cell_differences.csv", index=False)
    print(dd[dd.cells_different > 0].to_string(index=False))
    print(f"total cells different: {dd.cells_different.sum()} of {len(shared) * len(feats)}")

    rows = []
    for task in ["srq", "ucla"]:
        y = yc[task]
        for mname in ["Linear", "RandomForest"]:
            for s in SEEDS:
                for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(Xc, yc["srq"])):
                    rec = dict(target=task, model=mname, split=f"{s}_{k}", metric="roc_auc" if task == "srq" else "r2")
                    for lab, X in [("current", Xc), ("group", Xg)]:
                        m = model(mname, task, "median").fit(X.iloc[tr], y[tr])
                        p = m.predict_proba(X.iloc[te])[:, 1] if task == "srq" else m.predict(X.iloc[te])
                        rec[lab] = score(task, y[te], p)
                    rows.append(rec)
    d = pd.DataFrame(rows)
    d["diff_group_minus_current"] = d.group - d.current
    d.to_csv(out / "clean2_vs_current_per_split.csv", index=False)
    summ = []
    for (task, mname), gr in d.groupby(["target", "model"], sort=False):
        lo, hi = boot_ci(gr.diff_group_minus_current.to_numpy())
        summ.append(dict(target=task, model=mname, metric=gr.metric.iloc[0], current=gr.current.mean(),
                         group=gr.group.mean(), diff_group_minus_current=gr.diff_group_minus_current.mean(),
                         ci_low=lo, ci_high=hi, share_splits_group_better=(gr.diff_group_minus_current > 0).mean()))
    s = pd.DataFrame(summ).round(4)
    s.to_csv(out / "clean2_vs_current_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
