"""Generate a comparative Markdown report (tables, figures, statistical tests, composite index)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

HIGHER_BETTER = {"roc_auc": True, "balanced_accuracy": True, "f1": True, "brier": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="results/model_results.json")
    ap.add_argument("--output-dir", default="reports")
    a = ap.parse_args()
    res = json.load(open(a.input))
    out = Path(a.output_dir); (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)

    df = pd.DataFrame([{"model": r["model"], "family": r["family"], "scenario": r["scenario"], "seed": r["seed"],
                        "fold": str(r["fold"]), **r["metrics"]} for r in res["results"]])
    df.to_csv(out / "tables/metrics_per_split.csv", index=False)
    mets = list(HIGHER_BETTER)

    summ = df.groupby(["scenario", "model"])[mets].agg(["mean", "std"]).round(3)
    summ.to_csv(out / "tables/summary_by_scenario.csv")

    # composite index: mean rank of each model across the four metrics, within each scenario (1 = best)
    comp = []
    for scen, d in df.groupby("scenario"):
        means = d.groupby("model")[mets].mean()
        ranks = pd.DataFrame({m: means[m].rank(ascending=not HIGHER_BETTER[m]) for m in mets})
        comp.append(pd.DataFrame({"scenario": scen, "composite_rank": ranks.mean(axis=1)}).reset_index())
    comp = pd.concat(comp).sort_values(["scenario", "composite_rank"])
    comp.to_csv(out / "tables/composite_index.csv", index=False)

    # statistical tests on the 25 random splits (same splits for every model)
    rnd = df[df.scenario == "random"].copy()
    rnd["split"] = rnd.seed.astype(str) + "_" + rnd.fold
    piv = rnd.pivot_table(index="split", columns="model", values="roc_auc")
    fr = friedmanchisquare(*[piv[c] for c in piv.columns])
    best = piv.mean().idxmax()
    others = [c for c in piv.columns if c != best]
    pw = pd.DataFrame([{"comparison": f"{best} vs {m}", "mean_diff_auc": piv[best].mean() - piv[m].mean(),
                        "wilcoxon_p": wilcoxon(piv[best], piv[m]).pvalue} for m in others])
    pw["holm_p"] = np.minimum(1, np.maximum.accumulate((pw.wilcoxon_p.sort_values() * np.arange(len(pw), 0, -1)).values))[
        np.argsort(np.argsort(pw.wilcoxon_p.values))]
    pw = pw.round(4); pw.to_csv(out / "tables/pairwise_tests.csv", index=False)

    # figures (PNG + PDF)
    order = piv.mean().sort_values().index
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot([piv[m] for m in order], vert=False, tick_labels=list(order))
    ax.axvline(0.5, ls="--", c="gray", lw=0.8); ax.set_xlabel("ROC-AUC (25 random splits)")
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(out / f"figures/auc_random_boxplot.{ext}", dpi=200)
    plt.close(fig)
    m = df.groupby(["model", "scenario"]).roc_auc.mean().unstack()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    m.loc[order].plot.barh(ax=ax); ax.set_xlim(0.4, 1); ax.set_xlabel("Mean ROC-AUC"); ax.legend(title="Scenario")
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(out / f"figures/auc_by_scenario.{ext}", dpi=200)
    plt.close(fig)

    fmt = lambda s: s.to_markdown() if hasattr(s, "to_markdown") else s.to_string()
    tbl = df.groupby(["scenario", "model"])[mets].mean().round(3)
    md = f"""# Model comparison report

Data: `{res['data']}` · target: `{res['target']}` · {res['n_rows']} rows · {len(res['predictors'])} predictors · seeds {res['seeds']}

## Protocol
{res['protocol']}

## Mean metrics by scenario
ROC-AUC, balanced accuracy and F1: higher is better. Brier score: lower is better.

{fmt(tbl)}

![ROC-AUC by scenario](figures/auc_by_scenario.png)

## Composite index
Mean rank of each model over the four metrics within a scenario (1 = best). It summarises the table above; it is not a statistical test.

{fmt(comp.set_index(['scenario', 'model']).round(2))}

## Statistical tests (random scenario, ROC-AUC)
Friedman test across all models on the same 25 splits: chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.4f}.
Paired Wilcoxon signed-rank tests of the best model ({best}) against each other model, Holm-corrected:

{fmt(pw.set_index('comparison'))}

![ROC-AUC distribution](figures/auc_random_boxplot.png)

Note: the 25 splits come from 5 repetitions of 5-fold CV and are not independent, so these p-values are optimistic; treat them as descriptive.

## How to read the results
- The **random** scenario estimates performance on people like those in the sample.
- The **state** and **period** scenarios test generalisation outside the original slice (2 splits each, so no tests are run on them).
- A drop from random to state/period means patterns learned in one place or period transfer only partly.

## Limitations
Online convenience sample of 302 adults (young, mostly female, 58% from São Paulo), collected in 2020; results do not generalise to the Brazilian population. Small test sets make metrics noisy.

Versions: {res['versions']}
"""
    (out / "report.md").write_text(md, encoding="utf-8")
    print("report written to", out / "report.md")


if __name__ == "__main__":
    main()
