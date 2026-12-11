"""TEST — replicate the authors' model for common mental disorder (Table 2 of Oliveira et al., 2025) and test it out of sample.

Authors' final model (binomial GAMLSS, logit link = logistic regression) with 8 predictors:
has_partner, religious_belief, physical_activity, uses_twitter, dissatisfied_self, anxious_offline, g_scifi, ucla_score.
1) Odds ratios with 95% CI (statsmodels Logit) in:
   - raw_318: original file minus the under-18 participant, repeats KEPT (what the article most likely analysed);
   - clean_302: our cleaned data (repeats and the minor removed);
   for SRQ-20 >= 7 and >= 8 (the article does not report the cut-off).
2) Stability: 1000 bootstrap resamples of clean_302 (SRQ>=7); share of resamples in which each OR's 95% CI excludes 1
   on the same side as the article.
3) Out-of-sample ROC-AUC (same splits as run_blocks.py) of: the authors' 8-variable model (unpenalised logistic);
   the same without the loneliness score; our Linear B123 model (34 predictors, no loneliness score, from the
   blocks results); and our B123 + loneliness score (logistic, C=1).
Outputs in results/tables/teste/: authors_or.csv, authors_bootstrap.csv, authors_oos.csv.
"""
import argparse, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_blocks import load, splits  # noqa: E402

warnings.filterwarnings("ignore")
VARS = ["has_partner", "religious_belief", "physical_activity", "uses_twitter", "dissatisfied_self", "anxious_offline", "g_scifi", "ucla_score"]
ARTICLE_OR = {"has_partner": 0.3702, "religious_belief": 0.3697, "physical_activity": 0.4527, "uses_twitter": 2.16,
              "dissatisfied_self": 2.8916, "anxious_offline": 1.9459, "g_scifi": 2.3365, "ucla_score": 1.0922}


def fit_or(df, cutoff):
    d = df[VARS + ["srq_score"]].dropna()
    y = (d.srq_score >= cutoff).astype(int)
    m = sm.Logit(y, sm.add_constant(d[VARS].astype(float))).fit(disp=0)
    ci = np.exp(m.conf_int())
    return pd.DataFrame({"OR": np.exp(m.params), "ci_low": ci[0], "ci_high": ci[1], "p": m.pvalues}).drop("const"), len(d), int(y.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clean", default="data/processed/old/data_clean.csv")
    ap.add_argument("--with-dups", default="data/processed/old/teste/data_clean_with_duplicates.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--blocks-results", default="results/teste/blocks_results.json")
    ap.add_argument("--out", default="results/tables/teste")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = {"raw_318": pd.read_csv(a.with_dups), "clean_302": pd.read_csv(a.clean)}

    rows = []
    for dname, df in data.items():
        for cut in (7, 8):
            t, n, cases = fit_or(df, cut)
            for v, r in t.iterrows():
                rows.append(dict(data=dname, cutoff=cut, n=n, cases=cases, variable=v, article_OR=ARTICLE_OR[v], OR=r.OR,
                                 ci_low=r.ci_low, ci_high=r.ci_high, p=r.p,
                                 same_direction=np.sign(np.log(r.OR)) == np.sign(np.log(ARTICLE_OR[v])),
                                 ci_excludes_1=(r.ci_low > 1) or (r.ci_high < 1)))
    ors = pd.DataFrame(rows).round(4); ors.to_csv(out / "authors_or.csv", index=False)

    df = data["clean_302"]; d = df[VARS + ["srq_score"]].dropna().reset_index(drop=True)
    rng = np.random.default_rng(0); hits = {v: 0 for v in VARS}; ok = 0
    for _ in range(1000):
        b = d.iloc[rng.integers(0, len(d), len(d))]
        try:
            m = sm.Logit((b.srq_score >= 7).astype(int), sm.add_constant(b[VARS].astype(float))).fit(disp=0)
        except Exception:
            continue
        ok += 1; ci = m.conf_int()
        for v in VARS:
            hits[v] += (ci.loc[v, 0] > 0) if ARTICLE_OR[v] > 1 else (ci.loc[v, 1] < 0)
    boot = pd.DataFrame({"variable": VARS, "share_significant_same_side": [round(hits[v] / ok, 3) for v in VARS], "n_boot": ok})
    boot.to_csv(out / "authors_bootstrap.csv", index=False)

    X, targets, groups, _ = load(a.clean, a.blocks)
    Xa = X.copy(); Xa["ucla_score"] = df.ucla_score.astype(float).values
    y = targets["srq"]; res = json.load(open(a.blocks_results))
    sp = res["splits"]
    b123 = [c for c in X.columns]
    sets = {"auc_authors_model": (VARS, 1e6), "auc_authors_without_ucla": ([v for v in VARS if v != "ucla_score"], 1e6),
            "auc_ours_B123_plus_ucla": (b123 + ["ucla_score"], 1.0)}
    oos = []
    for s in sp:
        tr, te = np.array(s["train"]), np.array(s["test"])
        rec = dict(scenario=s["scenario"], split=f"{s['seed']}_{s['fold']}")
        for k, (cols, C) in sets.items():
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
            rec[k] = roc_auc_score(y[te], m.fit(Xa.iloc[tr][cols], y[tr]).predict_proba(Xa.iloc[te][cols])[:, 1])
        oos.append(rec)
    oos = pd.DataFrame(oos)
    ours = pd.DataFrame([dict(scenario=r["scenario"], split=f"{r['seed']}_{r['fold']}", auc_linear_B123=r["metrics"]["roc_auc"])
                         for r in res["results"] if r["target"] == "srq" and r["model"] == "Linear" and r["block"] == "B123"])
    oos = oos.merge(ours, on=["scenario", "split"]); oos.to_csv(out / "authors_oos.csv", index=False)

    print(ors[ors.cutoff == 7][["data", "variable", "article_OR", "OR", "ci_low", "ci_high", "ci_excludes_1", "same_direction"]].to_string(index=False))
    print(boot.to_string(index=False))
    print(oos.groupby("scenario")[[c for c in oos.columns if c.startswith("auc")]].mean().round(3).T)
    print(ors[ors.cutoff == 8][["data", "variable", "OR", "ci_low", "ci_high", "ci_excludes_1"]].to_string(index=False))


if __name__ == "__main__":
    main()
