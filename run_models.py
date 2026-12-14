"""Train and evaluate the models (course step 2).

Default task: tmc — the project's main pipeline (src/tmc.py). TMC = SRQ-20 >= 7 (target_cmd), classification.
Models: Linear (logistic), RandomForest, XGBoost, LightGBM, CatBoost, MLP (tuned inside the training fold),
TabPFN v2 and TabICL (no tuning, run only if their weights are available offline). Decision threshold chosen
in the training fold (Youden). Variable sets: B23 = digital only (research question), B123 = all blocks, B23i = B23 + perception count (final).
Splits: 25 random (stratified 5-fold x 5 seeds) + state + period.
Outputs: results/tmc/predictions_<set>.jsonl and results/tables/tmc/metrics_per_split.csv.

Other tasks run earlier TEST scripts kept in src/teste/ (any option after the task is passed to that script):
  blocks, foundation, sensitivity, authors, shap, treatment, variants, grupo-regressao, grupo-classificacao

Examples:
  python run_models.py
  python run_models.py --sets B23 --models Linear RandomForest --n-iter 10
  python run_models.py --task blocks --help
"""
import argparse
import subprocess
import sys
from pathlib import Path

TEST_TASKS = {
    "blocks": "src/teste/run_blocks.py",
    "foundation": "src/teste/run_foundation.py",
    "sensitivity": "src/teste/analises/sensitivity.py",
    "authors": "src/teste/analises/replicate_authors.py",
    "shap": "src/teste/analises/shap_analysis.py",
    "treatment": "src/teste/analises/treatment_variants.py",
    "variants": "src/teste/analises/make_variants.py",
    "grupo-regressao": "src/train_ml.py",
    "grupo-classificacao": "src/train_ml_classification.py",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["tmc", *TEST_TASKS], default="tmc", help="default: tmc (main pipeline)")
    ap.add_argument("--data", default="data/processed/data_clean2_no_nan.csv")
    ap.add_argument("--blocks", default="src/teste/blocos_sem_horas.csv")
    ap.add_argument("--sets", nargs="+", default=["B23", "B123", "B23i"], choices=["B23", "B123", "B23i"])
    ap.add_argument("--models", nargs="+",
                    default=["Linear", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "MLP", "TabPFN", "TabICL"])
    ap.add_argument("--n-iter", type=int, default=10, help="hyper-parameter combinations per tuned model")
    ap.add_argument("--scenarios", nargs="+", default=["random", "state", "period"])
    ap.add_argument("--tabicl-path", default=str(Path.home() / ".cache/tabicl/tabicl-classifier-v2-20260212.ckpt"))
    a, rest = ap.parse_known_args()
    if a.task != "tmc":
        sys.exit(subprocess.run([sys.executable, TEST_TASKS[a.task], *rest]).returncode)
    sys.path.insert(0, "src")
    from tmc import run
    run(a.data, a.blocks, a.sets, a.models, a.n_iter, a.scenarios, a.tabicl_path)


if __name__ == "__main__":
    main()
