"""TEST — report on the incremental value of variable blocks (reads teste/results/blocks_results.json)."""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAIN = {"srq": ("roc_auc", "ROC-AUC", True), "ucla": ("r2", "R²", True)}
ALL = {"srq": ["roc_auc", "balanced_accuracy", "f1", "brier"], "ucla": ["r2", "rmse", "mae"]}
STEPS = [("B1", "B12", "+ objective habits"), ("B12", "B123", "+ perceptions")]


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="teste/results/blocks_results.json")
    ap.add_argument("--output-dir", default="teste/reports")
    a = ap.parse_args()
    res = json.load(open(a.input))
    out = Path(a.output_dir); (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    df = pd.DataFrame([{k: r[k] for k in ("target", "model", "family", "block", "scenario", "seed", "fold")} | r["metrics"]
                       for r in res["results"]])
    df["split"] = df.seed.fillna(-1).astype(int).astype(str) + "_" + df.fold.astype(str)
    df.to_csv(out / "tables/metrics_per_split.csv", index=False)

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
        summ.to_csv(out / f"tables/{task}_summary.csv")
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
            fig.savefig(out / f"figures/{task}_by_block.{ext}", dpi=200)
        plt.close(fig)
        name = "SRQ-20 ≥ 7 (classification)" if task == "srq" else "UCLA-BR loneliness score (regression)"
        md.append(f"\n## {name} — main metric: {label}\n\nMean {label} by block (rows: scenario and model):\n\n{piv.to_markdown()}\n\n"
                  f"![{label} by block]({'figures/' + task + '_by_block.png'})\n\n"
                  f"Gain of each step (difference in {label}, paired on the same splits; 95% bootstrap interval only for the "
                  f"25 random splits):\n\n{gains[['scenario', 'model', 'step', 'gain', 'ci_low', 'ci_high', 'splits_improved']].to_markdown(index=False)}\n")
    pd.concat(gains_all).to_csv(out / "tables/block_gains.csv", index=False)
    md.append("""
## How to read
- **Gain** is how much the main metric changes when a block is added, on the same test sets. A gain whose interval contains 0 is not distinguishable from no gain.
- **splits_improved** counts in how many test sets the larger model did better.
- **state** and **period** have only 2 splits each, so they show direction, not certainty.

## Caveats
- The 25 random splits overlap (repeated CV), so the bootstrap intervals are optimistic.
- Perceptions (dissatisfaction, anxiety when offline, sadness at the end of a series) are close to symptoms; a large gain from that block may partly reflect overlap with the outcome rather than predictive value of habits.
- Cross-sectional data: associations, not causes.
""")
    (out / "report_blocks.md").write_text("".join(md), encoding="utf-8")
    print("written", out / "report_blocks.md")


if __name__ == "__main__":
    main()
