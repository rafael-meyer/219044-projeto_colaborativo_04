"""TEST — report on the incremental value of variable blocks (reads results/teste/blocks_results.json)."""
import argparse, json
from pathlib import Path

from scipy.stats import friedmanchisquare, wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAIN = {"srq": ("roc_auc", "ROC-AUC", True), "ucla": ("r2", "R²", True)}
ALL = {"srq": ["roc_auc", "balanced_accuracy", "f1", "brier"], "ucla": ["r2", "rmse", "mae"]}
HIGHER = {"roc_auc": True, "balanced_accuracy": True, "f1": True, "brier": False, "r2": True, "rmse": False, "mae": False}
STEPS = [("B1", "B12", "+ objective habits"), ("B12", "B123", "+ perceptions")]


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="results/teste/blocks_results.json")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--sub", default="teste",
                    help="subfolder name: results/<sub>/, results/tables/<sub>/, results/figures/<sub>/")
    a = ap.parse_args()
    res = json.load(open(a.input))
    out = Path(a.output_dir)
    for d in (f"tables/{a.sub}", f"figures/{a.sub}", a.sub): (out / d).mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: r[k] for k in ("target", "model", "family", "block", "scenario", "seed", "fold")} | r["metrics"]
                       for r in res["results"]])
    df["split"] = df.seed.fillna(-1).astype(int).astype(str) + "_" + df.fold.astype(str)
    df.to_csv(out / f"tables/{a.sub}/metrics_per_split.csv", index=False)

    md = [f"# TEST — incremental value of variable blocks\n\nData: `{res['data']}` · {res['n_rows']} people · seeds {res['seeds']} · "
          f"random-search candidates per split: {res['n_iter']}\n\n## Protocol\n{res['protocol']}\n\n"
          f"Blocks: B1 = {len(res['blocks']['B1'])} sociodemographic variables; B12 adds {len(res['blocks']['B12']) - len(res['blocks']['B1'])} "
          f"objective habits; B123 adds {len(res['blocks']['B123']) - len(res['blocks']['B12'])} perceptions.\n"]
    gains_all = []
    for task, (met, label, hb) in MAIN.items():
        d = df[df.target == task]
        if d.empty:
            continue
        summ = d.groupby(["scenario", "model", "block"])[ALL[task]].mean().round(3)
        summ.to_csv(out / f"tables/{a.sub}/{task}_summary.csv")
        piv = d.pivot_table(index=["scenario", "model"], columns="block", values=met).round(3)[["B1", "B12", "B123"]]
        # gain per step, paired on the same splits
        rows = []
        for (scen, model), g in d.groupby(["scenario", "model"]):
            w = g.pivot_table(index="split", columns="block", values=met)
            for b0, b1, lab in STEPS:
                diff = (w[b1] - w[b0]).dropna().to_numpy()
                lo, hi = boot_ci(diff) if scen == "random" else (np.nan, np.nan)
                rows.append(dict(target=task, scenario=scen, model=model, step=lab, gain=diff.mean(), ci_low=lo, ci_high=hi,
                                 splits_improved=f"{(diff > 0).sum()}/{len(diff)}"))
        gains = pd.DataFrame(rows).round(3); gains_all.append(gains)
        # figure: mean metric per block, random scenario, one line per model
        r = d[d.scenario == "random"].groupby(["model", "block"])[met].mean().unstack()[["B1", "B12", "B123"]]
        fig, ax = plt.subplots(figsize=(5.4, 6))
        for m in r.index:
            ax.plot(["B1\nsociodem.", "B12\n+ habits", "B123\n+ perceptions"], r.loc[m], marker="o", label=m)
        ax.set_ylabel(f"Mean {label} (25 random splits)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"figures/{a.sub}/{task}_by_block.{ext}", dpi=200)
        plt.close(fig)
        name = "SRQ-20 ≥ 7 (classification)" if task == "srq" else "UCLA-BR loneliness score (regression)"
        md.append(f"\n## {name} — main metric: {label}\n\nMean {label} by block (rows: scenario and model):\n\n{piv.to_markdown()}\n\n"
                  f"![{label} by block]({f'../figures/{a.sub}/' + task + '_by_block.png'})\n\n"
                  f"Gain of each step (difference in {label}, paired on the same splits; 95% bootstrap interval only for the "
                  f"25 random splits):\n\n{gains[['scenario', 'model', 'step', 'gain', 'ci_low', 'ci_high', 'splits_improved']].to_markdown(index=False)}\n")
        # model comparison on the full model (B123)
        full = d[d.block == "B123"]
        comp = []
        for scen, g in full.groupby("scenario"):
            means = g.groupby("model")[ALL[task]].mean()
            ranks = pd.DataFrame({m: means[m].rank(ascending=not HIGHER[m]) for m in ALL[task]})
            comp.append(pd.DataFrame({"scenario": scen, "composite_rank": ranks.mean(axis=1).round(2)}).reset_index())
        comp = pd.concat(comp).sort_values(["scenario", "composite_rank"])
        comp.to_csv(out / f"tables/{a.sub}/{task}_composite_index_B123.csv", index=False)
        piv_r = full[full.scenario == "random"].pivot_table(index="split", columns="model", values=met)
        fr = friedmanchisquare(*[piv_r[c] for c in piv_r.columns])
        best = piv_r.mean().idxmax() if hb else piv_r.mean().idxmin()
        pw = pd.DataFrame([{"comparison": f"{best} vs {m}", "mean_diff": piv_r[best].mean() - piv_r[m].mean(),
                            "wilcoxon_p": wilcoxon(piv_r[best], piv_r[m]).pvalue} for m in piv_r.columns if m != best])
        order = np.argsort(pw.wilcoxon_p.values)
        adj = np.minimum(1, np.maximum.accumulate(pw.wilcoxon_p.values[order] * np.arange(len(pw), 0, -1)))
        pw["holm_p"] = adj[np.argsort(order)]
        pw = pw.round(4); pw.to_csv(out / f"tables/{a.sub}/{task}_pairwise_tests_B123.csv", index=False)
        md.append(f"\n### Model comparison on the full model (B123)\n\nFriedman test across models (25 random splits, {label}): "
                  f"chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.4f}. Best mean: **{best}**. Paired Wilcoxon, Holm-corrected:\n\n"
                  f"{pw.to_markdown(index=False)}\n\nComposite index (mean rank over {', '.join(ALL[task])}; 1 = best):\n\n"
                  f"{comp.pivot(index='model', columns='scenario', values='composite_rank').to_markdown()}\n")
    pd.concat(gains_all).to_csv(out / f"tables/{a.sub}/block_gains.csv", index=False)
    md.append("""
## How to read
- **Gain** is how much the main metric changes when a block is added, on the same test sets. A gain whose interval contains 0 is not distinguishable from no gain.
- **splits_improved** counts in how many test sets the larger model did better.
- **state** and **period** have only 2 splits each, so they show direction, not certainty.

## Foundation models
TabPFN v2 (official Prior-Labs weights, tabpfn 2.1.3) is included without tuning. TabICL and CARTE are not: their weights could not be downloaded in the execution environment, and CARTE relies on text embeddings of column names, which here are short codes with no free text. This is stated as a limitation.

## Caveats
- The 25 random splits overlap (repeated CV), so the bootstrap intervals are optimistic.
- Perceptions (dissatisfaction, anxiety when offline, sadness at the end of a series) are close to symptoms; a large gain from that block may partly reflect overlap with the outcome rather than predictive value of habits.
- Cross-sectional data: associations, not causes.
""")
    (out / a.sub / "report_blocks.md").write_text("".join(md), encoding="utf-8")
    print("written", out / a.sub / "report_blocks.md")


if __name__ == "__main__":
    main()
