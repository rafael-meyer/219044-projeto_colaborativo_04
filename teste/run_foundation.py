"""TEST — add TabPFN v2 (classification, SRQ-20 >= 7) to an existing blocks_results.json.

Uses exactly the same splits and blocks already stored in the JSON. No tuning (in-context learning).
Missing predictors are imputed with the training-fold median. Weights: Prior-Labs/TabPFN-v2-clf,
file tabpfn-v2-classifier-finetuned-zk73skhh.ckpt (29,009,539 bytes), tabpfn==2.1.3.
"""
import argparse, json, time

import numpy as np
from sklearn.impute import SimpleImputer

from run_blocks import load, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/processed/data_clean.csv")
    ap.add_argument("--blocks", default="teste/blocos.csv")
    ap.add_argument("--results", default="teste/results/blocks_results.json")
    a = ap.parse_args()
    from tabpfn import TabPFNClassifier, __version__ as v
    res = json.load(open(a.results))
    res["results"] = [r for r in res["results"] if r["model"] != "TabPFN"]
    X, targets, _, cols = load(a.data, a.blocks)
    y = targets["srq"]
    t0 = time.time()
    for blk, cl in cols.items():
        for s in res["splits"]:
            tr, te = np.array(s["train"]), np.array(s["test"])
            imp = SimpleImputer(strategy="median").fit(X.iloc[tr][cl])
            m = TabPFNClassifier(random_state=res["seeds"][0], device="cpu").fit(imp.transform(X.iloc[tr][cl]), y[tr])
            p = m.predict_proba(imp.transform(X.iloc[te][cl]))[:, 1]
            res["results"].append(dict(target="srq", model="TabPFN", family="foundation", block=blk, scenario=s["scenario"],
                                       seed=s["seed"], fold=s["fold"], y_true=y[te].tolist(), y_pred=np.round(p, 6).tolist(),
                                       metrics=metrics("srq", y[te], p)))
        print(blk, f"{time.time() - t0:.0f}s", flush=True)
    res.setdefault("versions", {})["tabpfn"] = v
    json.dump(res, open(a.results, "w"))
    print("updated", a.results)


if __name__ == "__main__":
    main()
