"""TEST — add TabPFN v2 to an existing blocks_results.json (SRQ classification and/or UCLA regression).

Uses exactly the same splits and blocks already stored in the JSON. No tuning (in-context learning).
Missing predictors are imputed with the training-fold median. Weights: Prior-Labs/TabPFN-v2-clf,
file tabpfn-v2-classifier-finetuned-zk73skhh.ckpt (29,009,539 bytes);
Prior-Labs/TabPFN-v2-reg, file tabpfn-v2-regressor.ckpt (44,390,977 bytes); tabpfn==2.1.3.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_blocks import load, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/processed/old/data_clean.csv")
    ap.add_argument("--blocks", default="src/teste/blocos.csv")
    ap.add_argument("--results", default="results/teste/blocks_results.json")
    ap.add_argument("--targets", nargs="+", default=["srq", "ucla"], choices=["srq", "ucla"])
    a = ap.parse_args()
    from tabpfn import TabPFNClassifier, TabPFNRegressor, __version__ as v
    res = json.load(open(a.results))
    res["results"] = [r for r in res["results"] if not (r["model"] == "TabPFN" and r["target"] in a.targets)]
    X, targets, _, cols = load(a.data, a.blocks)
    for task in a.targets:
        y = targets[task]
        t0 = time.time()
        for blk, cl in cols.items():
            for s in res["splits"]:
                tr, te = np.array(s["train"]), np.array(s["test"])
                imp = SimpleImputer(strategy="median").fit(X.iloc[tr][cl])
                Model = TabPFNClassifier if task == "srq" else TabPFNRegressor
                m = Model(random_state=res["seeds"][0], device="cpu").fit(imp.transform(X.iloc[tr][cl]), y[tr])
                Xt = imp.transform(X.iloc[te][cl])
                p = m.predict_proba(Xt)[:, 1] if task == "srq" else m.predict(Xt)
                res["results"].append(dict(target=task, model="TabPFN", family="foundation", block=blk, scenario=s["scenario"],
                                           seed=s["seed"], fold=s["fold"], y_true=y[te].tolist(), y_pred=np.round(p, 6).tolist(),
                                           metrics=metrics(task, y[te], p)))
            print(task, blk, f"{time.time() - t0:.0f}s", flush=True)
    res.setdefault("versions", {})["tabpfn"] = v
    json.dump(res, open(a.results, "w"))
    print("updated", a.results)


if __name__ == "__main__":
    main()
