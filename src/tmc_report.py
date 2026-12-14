"""TMC report: summaries, statistical tests, figures and explanation of the final model.

Reads results/tables/tmc/metrics_per_split.csv (written by src/tmc.py) and writes
  results/tables/tmc/summary.csv            mean per set, model, threshold rule and scenario (+95% bootstrap CI, random)
  results/tables/tmc/tests.csv              Friedman across models and Wilcoxon (Holm) vs the best model, random splits
  results/tables/tmc/final_model_coefficients.csv   standardized logistic coefficients (final model, all data)
  results/tables/tmc/final_model_shap.csv           mean |SHAP| per predictor (final model)
  results/figures/tmc/models_<set>.png/pdf, final_model_shap.png/pdf
  results/tmc/report_tmc.md
"""
import sys
from itertools import combinations  # noqa: F401
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare, wilcoxon  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "teste"))
from tmc import PERC, SETS  # noqa: E402
from run_blocks import load  # noqa: E402

METRICS = ["roc_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "brier"]
SET_LABEL = {"B23": "só digital (hábitos + percepções)", "B123": "todos os blocos",
             "B23i": "só digital + índice das percepções (modelo final)"}


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(n, len(x))).mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def main(data, blocks, final_set="B23i", out_dir="results"):
    tdir, fdir, rdir = Path(out_dir) / "tables/tmc", Path(out_dir) / "figures/tmc", Path(out_dir) / "tmc"
    fdir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(tdir / "metrics_per_split.csv")

    rows = []
    for (st, m, rule, sc), g in d.groupby(["set", "model", "threshold_rule", "scenario"]):
        r = dict(set=st, model=m, threshold_rule=rule, scenario=sc, n_splits=len(g))
        for met in METRICS:
            r[met] = g[met].mean()
            if sc == "random":
                r[met + "_ci_low"], r[met + "_ci_high"] = boot_ci(g[met].to_numpy())
        rows.append(r)
    s = pd.DataFrame(rows).round(4)
    s.to_csv(tdir / "summary.csv", index=False)

    tests = []
    rnd = d[(d.scenario == "random") & (d.threshold_rule == "youden")]
    for st, g in rnd.groupby("set"):
        for met in ["roc_auc", "balanced_accuracy"]:
            w = g.pivot(index="split", columns="model", values=met).dropna(axis=1)
            fr = friedmanchisquare(*[w[c] for c in w.columns])
            best = w.mean().idxmax()
            others = [c for c in w.columns if c != best]
            ps = [wilcoxon(w[best], w[c]).pvalue for c in others]
            tests.append(dict(set=st, metric=met, test="Friedman", comparison="all models", mean_diff=np.nan,
                              p=fr.pvalue, p_holm=np.nan))
            for c, p, ph in zip(others, ps, holm(ps)):
                tests.append(dict(set=st, metric=met, test="Wilcoxon", comparison=f"{best} vs {c}",
                                  mean_diff=(w[best] - w[c]).mean(), p=p, p_holm=ph))
    t = pd.DataFrame(tests).round(4)
    t.to_csv(tdir / "tests.csv", index=False)

    # Methods:
    # 1. TMC = SRQ-20 >= 7; 298 people; predictors from one variable set (digital only or all blocks).
    # 2. Each model is evaluated on 25 random splits (stratified 5-fold x 5 seeds); tuned models are tuned inside the training fold.
    # 3. The decision threshold of each model is chosen in the training fold (Youden's J on inner out-of-fold probabilities).
    # 4. Bars: mean test ROC-AUC and balanced accuracy at that threshold; error bars: 95% bootstrap intervals of the mean.
    for st in sorted(rnd.set.unique()):
        ss = s[(s.set == st) & (s.scenario == "random") & (s.threshold_rule == "youden")].sort_values("roc_auc", ascending=False)
        fig, ax = plt.subplots(figsize=(6.3, 7))
        x = np.arange(len(ss)); w = 0.38
        for k, (met, lab, col) in enumerate([("roc_auc", "ROC-AUC", "#1f4e79"), ("balanced_accuracy", "Acurácia balanceada (corte ajustado)", "#7fb3d5")]):
            ax.bar(x + (k - 0.5) * w, ss[met], w, color=col, label=lab,
                   yerr=[ss[met] - ss[met + "_ci_low"], ss[met + "_ci_high"] - ss[met]], capsize=2, error_kw=dict(lw=0.8))
        ax.axhline(0.5, ls="--", c="grey", lw=1); ax.axhline(0.7, ls=":", c="black", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(ss.model, rotation=35, ha="right", fontsize=9)
        ax.set_ylim(0.45, 0.85); ax.set_ylabel("Valor no teste (média de 25 divisões)")
        ax.set_title(f"TMC — {SET_LABEL.get(st, st)}", fontsize=10)
        ax.legend(fontsize=8, loc="upper right", frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(fdir / f"models_{st}.{ext}", dpi=200)
        plt.close(fig)

    # final model: logistic regression on the final set, fitted on all data, C tuned by stratified 5-fold
    X0, targets, _, _ = load(data, blocks)
    bl = pd.read_csv(blocks)
    cols = [v for v, b in zip(bl.iloc[:, 0], bl.iloc[:, 1]) if b in SETS[final_set] and v in X0.columns]
    X, y = X0[cols].copy(), targets["srq"].astype(int)
    if final_set == "B23i":
        X["perc_count"] = X[PERC].sum(axis=1)
        cols = cols + ["perc_count"]
    gs = GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000)),
                      {"logisticregression__C": list(np.logspace(-3, 2, 20))}, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=11)).fit(X, y)
    pipe = gs.best_estimator_
    coef = pipe[-1].coef_[0]
    block_of = dict(zip(bl.iloc[:, 0], bl.iloc[:, 1]))
    block_of["perc_count"] = 3
    cdf = pd.DataFrame(dict(variable=cols, block=[{1: "sociodemographic", 2: "habits", 3: "perceptions"}[block_of[c]] for c in cols],
                            std_coef=coef, odds_ratio_per_sd=np.exp(coef))).sort_values("std_coef", key=abs, ascending=False)
    cdf.round(4).to_csv(tdir / "final_model_coefficients.csv", index=False)
    Z = pipe[:-1].transform(X)
    shap_vals = (Z - Z.mean(0)) * coef  # exact SHAP values of a linear model in log-odds (independent features)
    sh = pd.DataFrame(dict(variable=cols, mean_abs_shap=np.abs(shap_vals).mean(0))).sort_values("mean_abs_shap", ascending=False)
    sh["share"] = sh.mean_abs_shap / sh.mean_abs_shap.sum()
    sh["block"] = sh.variable.map(lambda c: {1: "sociodemographic", 2: "habits", 3: "perceptions"}[block_of[c]])
    sh.round(4).to_csv(tdir / "final_model_shap.csv", index=False)
    share_block = sh.groupby("block").share.sum().round(3).to_dict()

    # Methods:
    # 1. Final model: logistic regression on the digital-only set plus the perception count, fitted on all 298 people (C chosen by stratified 5-fold CV).
    # 2. Predictors standardized after median imputation; SHAP values of a linear model = coefficient x (value - mean), in log-odds.
    # 3. Bars: mean |SHAP| per predictor (top 15), coloured by block.
    top = sh.head(15).iloc[::-1]
    colors = top.block.map({"perceptions": "#c0392b", "habits": "#2e86c1", "sociodemographic": "#7f8c8d"})
    fig, ax = plt.subplots(figsize=(6.3, 7))
    ax.barh(top.variable, top.mean_abs_shap, color=colors)
    ax.set_xlabel("|SHAP| médio (log-odds)")
    ax.set_title("Modelo final (logística, só digital): importância", fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#c0392b", label="percepções"), Patch(color="#2e86c1", label="hábitos")],
              fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"final_model_shap.{ext}", dpi=200)
    plt.close(fig)

    md = ["# Relatório TMC", "",
          "Alvo: SRQ-20 >= 7. Corte de decisão escolhido no treino (Youden). Valores: média das 25 divisões aleatórias.", ""]
    for st in sorted(rnd.set.unique()):
        ss = s[(s.set == st) & (s.scenario == "random") & (s.threshold_rule == "youden")].sort_values("roc_auc", ascending=False)
        md += [f"## {SET_LABEL.get(st, st)}", "",
               ss[["model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "balanced_accuracy", "sensitivity", "specificity"]]
               .to_markdown(index=False), "", f"![](../figures/tmc/models_{st}.png)", ""]
    md += ["## Testes estatísticos (corte ajustado)", "", t.to_markdown(index=False), "",
           "## Generalização (estado e período, corte ajustado)", "",
           s[(s.scenario != "random") & (s.threshold_rule == "youden")]
           .pivot_table(index="model", columns=["set", "scenario"], values="roc_auc").round(3).to_markdown(), "",
           f"## Modelo final: logística, {SET_LABEL[final_set]}", "",
           f"C escolhido: {gs.best_params_['logisticregression__C']:.4g}. Participação do SHAP por bloco: {share_block}.", "",
           cdf.head(10).round(3).to_markdown(index=False), "", "![](../figures/tmc/final_model_shap.png)", ""]
    (rdir / "report_tmc.md").write_text("\n".join(md))
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main("data/processed/data_clean2_no_nan.csv", "src/teste/blocos_sem_horas.csv")
