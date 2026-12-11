"""TEST — explain the full models (B123) with SHAP and standardised linear coefficients.

For each target (SRQ-20 >= 7 classification; UCLA score regression):
- Random Forest (the tree model with the best mean main metric in B123 for both targets), tuned once on all data
  with the same grid and inner CV as run_blocks.py, then TreeSHAP on all 302 people;
- Linear model (logistic / Ridge), tuned the same way; coefficients on standardised predictors.
Importance is also summed by block. SHAP shows how the fitted model uses each variable, not causal effects.
Outputs in results/tables/teste/ and results/figures/teste/.
"""
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_blocks import load, models  # noqa: E402

BLOCK_NAME = {1: "sociodemographic", 2: "objective habits", 3: "perceptions"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/processed/old/data_clean.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--tables", default="results/tables/teste")
    ap.add_argument("--figures", default="results/figures/teste")
    a = ap.parse_args()
    res_dir, fig_dir = Path(a.tables), Path(a.figures)
    res_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    X, targets, _, cols = load(a.data, a.blocks)
    bl = pd.read_csv(a.blocks).set_index("variable")
    cl = cols["B123"]
    tables = []
    for task in ["srq", "ucla"]:
        y = targets[task]
        cv = StratifiedKFold(3, shuffle=True, random_state=11) if task == "srq" else KFold(3, shuffle=True, random_state=11)
        score = "roc_auc" if task == "srq" else "neg_root_mean_squared_error"
        ms = models(task, 11)
        fitted = {}
        for name in ["RandomForest", "Linear"]:
            est, grid = ms[name]
            s = RandomizedSearchCV(est, grid, n_iter=20, scoring=score, cv=cv, random_state=11, n_jobs=-1).fit(X[cl], y)
            fitted[name] = s.best_estimator_
        rf = fitted["RandomForest"]
        Xi = pd.DataFrame(rf[0].transform(X[cl]), columns=cl)
        sv = shap.TreeExplainer(rf[-1]).shap_values(Xi)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
        lin = fitted["Linear"][-1]
        coef = lin.coef_.ravel()
        t = pd.DataFrame({"variable": cl, "block": [BLOCK_NAME[bl.loc[c, "block"]] for c in cl],
                          "mean_abs_shap_rf": np.abs(sv).mean(0), "std_coef_linear": coef}).sort_values("mean_abs_shap_rf", ascending=False)
        t["share_of_shap"] = t.mean_abs_shap_rf / t.mean_abs_shap_rf.sum()
        t.insert(0, "target", task); tables.append(t)
        plt.figure()
        shap.summary_plot(sv, Xi, max_display=15, show=False, plot_size=(6.5, 7))
        plt.title("SRQ-20 ≥ 7 (Random Forest, B123)" if task == "srq" else "UCLA loneliness score (Random Forest, B123)", fontsize=10)
        plt.tight_layout()
        for ext in ("png", "pdf"):
            plt.savefig(fig_dir / f"shap_{task}_beeswarm.{ext}", dpi=200)
        plt.close("all")
    T = pd.concat(tables).round(4)
    T.to_csv(res_dir / "shap_importance.csv", index=False)
    by_block = T.groupby(["target", "block"]).share_of_shap.sum().unstack().round(3)
    by_block.to_csv(res_dir / "shap_share_by_block.csv")
    print(by_block)
    for task in ["srq", "ucla"]:
        print(task); print(T[T.target == task].head(10)[["variable", "block", "mean_abs_shap_rf", "share_of_shap", "std_coef_linear"]].to_string(index=False))


if __name__ == "__main__":
    main()
