"""TEST — research question: can models trained only on digital indicators (media-use habits, self-image,
parasocial bonds; no sociodemographic data) discriminate people screening positive for common mental disorder?

Reads the TMC (SRQ-20 >= 7) results of results/base_nova/digital_only.json (sets B2 = habits only,
B3 = perceptions only, B23 = digital only) and results/base_nova/blocks_results.json (B1 = sociodemographic,
B123 = all). Both were run with the same splits (same seeds and data), so differences are paired by split.
Writes results/tables/base_nova/digital_only_auc.csv (mean AUC with 95% bootstrap CI per model, set and scenario),
digital_only_vs_full.csv (B23 - B123 and B23 - B1, paired) and results/figures/base_nova/digital_only_auc.png/pdf.
Reference bands for AUC (Hosmer & Lemeshow): 0.5 chance; 0.7-0.8 acceptable; 0.8-0.9 excellent.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABELS = {"B1": "Sociodemográfico", "B2": "Só hábitos", "B3": "Só percepções",
          "B23": "Só digital\n(hábitos + percepções)", "B123": "Todos os blocos"}


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(n, len(x))).mean(1), [2.5, 97.5])


def rows(path):
    d = json.load(open(path))
    return [dict(model=r["model"], block=r["block"], scenario=r["scenario"],
                 split=f"{r['seed']}_{r['fold']}", auc=r["metrics"]["roc_auc"],
                 bal_acc=r["metrics"]["balanced_accuracy"])
            for r in d["results"] if r["target"] == "srq"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--digital", default="results/base_nova/digital_only.json")
    ap.add_argument("--full", default="results/base_nova/blocks_results.json")
    ap.add_argument("--tables", default="results/tables/base_nova")
    ap.add_argument("--figures", default="results/figures/base_nova")
    a = ap.parse_args()
    tdir, fdir = Path(a.tables), Path(a.figures)
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)

    d = pd.DataFrame(rows(a.digital) + [r for r in rows(a.full) if r["block"] in ("B1", "B123")])

    summ = []
    for (m, b, sc), g in d.groupby(["model", "block", "scenario"]):
        lo, hi = boot_ci(g.auc.to_numpy()) if sc == "random" else (np.nan, np.nan)
        summ.append(dict(model=m, block=b, scenario=sc, auc=g.auc.mean(), ci_low=lo, ci_high=hi,
                         balanced_accuracy=g.bal_acc.mean(), n_splits=len(g)))
    s = pd.DataFrame(summ).round(4)
    s.to_csv(tdir / "digital_only_auc.csv", index=False)

    w = d.pivot_table(index=["model", "scenario", "split"], columns="block", values="auc").reset_index()
    comp = []
    for (m, sc), g in w.groupby(["model", "scenario"]):
        for ref in ["B123", "B1"]:
            diff = (g["B23"] - g[ref]).to_numpy()
            lo, hi = boot_ci(diff) if sc == "random" else (np.nan, np.nan)
            comp.append(dict(model=m, scenario=sc, comparison=f"B23 - {ref}", diff=diff.mean(), ci_low=lo, ci_high=hi,
                             splits_B23_better=f"{int((diff > 0).sum())}/{len(diff)}"))
    c = pd.DataFrame(comp).round(4)
    c.to_csv(tdir / "digital_only_vs_full.csv", index=False)

    r = s[s.scenario == "random"]
    print(r.pivot_table(index="model", columns="block", values="auc")[["B1", "B2", "B3", "B23", "B123"]]
          .sort_values("B23", ascending=False).round(3).to_string())
    print(r[r.block == "B23"][["model", "auc", "ci_low", "ci_high", "balanced_accuracy"]].sort_values("auc", ascending=False).to_string(index=False))
    print(c[c.scenario == "random"].to_string(index=False))
    o = s[(s.scenario != "random") & (s.block.isin(["B23", "B123"]))]
    print(o.pivot_table(index="model", columns=["scenario", "block"], values="auc").round(3).to_string())

    # Methods:
    # 1. TMC = SRQ-20 >= 7 in the final base (298 people, no study/work hours column).
    # 2. Each model is tuned and scored on 25 random splits (stratified 5-fold x 5 seeds); TabPFN is not tuned.
    # 3. Variable sets: sociodemographic, habits only, perceptions only, digital only (habits + perceptions), all.
    # 4. Bars show the mean test AUC; error bars are 95% bootstrap intervals of the mean over the 25 splits.
    # 5. Dashed lines: 0.5 (chance) and 0.7 (lower bound of acceptable discrimination, Hosmer & Lemeshow).
    order = ["B1", "B2", "B3", "B23", "B123"]
    models = r[r.block == "B23"].sort_values("auc", ascending=False).model.tolist()
    fig, ax = plt.subplots(figsize=(6.3, 7))
    width = 0.8 / len(models)
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(models):
        sub = r[r.model == m].set_index("block").loc[order]
        x = np.arange(len(order)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, sub.auc, width, color=cmap(i), label=m,
               yerr=[sub.auc - sub.ci_low, sub.ci_high - sub.auc], capsize=1.5, error_kw=dict(lw=0.7))
    ax.axhline(0.5, ls="--", c="grey", lw=1); ax.axhline(0.7, ls=":", c="black", lw=1)
    ax.text(len(order) - 0.45, 0.505, "acaso", fontsize=8, ha="right", va="bottom", color="grey")
    ax.text(len(order) - 0.45, 0.705, "aceitável (0,7)", fontsize=8, ha="right", va="bottom")
    ax.set_xticks(range(len(order))); ax.set_xticklabels([LABELS[b] for b in order], fontsize=8)
    ax.set_ylim(0.45, 0.85); ax.set_ylabel("ROC-AUC (TMC, teste)")
    ax.set_title("Capacidade de discriminar TMC por conjunto de variáveis", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"digital_only_auc.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
