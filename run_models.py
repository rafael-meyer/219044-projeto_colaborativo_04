"""Train and evaluate the models (course step 2). Each task runs a script kept in src/.

Tasks (--task):
  blocks               TEST - nested blocks B1 / B12 / B123, tuned Linear, RF, XGBoost, LightGBM,
                       CatBoost and MLP, 5 folds x 5 seeds + state and period splits
                       (src/teste/run_blocks.py -> results/teste/blocks_results.json)
  foundation           TEST - adds TabPFN v2 to blocks_results.json (src/teste/run_foundation.py)
  sensitivity          TEST - robustness variants (src/teste/analises/sensitivity.py)
  authors              TEST - replication of the authors' model (src/teste/analises/replicate_authors.py)
  shap                 TEST - SHAP importances (src/teste/analises/shap_analysis.py)
  treatment            TEST - data-treatment options (filter rule, hours, imputation, dropping rows,
                       the group report) compared with the current cleaning on the same people
                       (src/teste/analises/treatment_variants.py)
  variants             TEST - cleaning variant with repeated submissions kept (src/teste/analises/make_variants.py)
  grupo-regressao      group draft, regression (src/train_ml.py)
  grupo-classificacao  group draft, classification (src/train_ml_classification.py)

Any option after the task is passed to that script, e.g.
  python run_models.py --task blocks --n-iter 5
  python run_models.py --task blocks --help
"""
import argparse
import subprocess
import sys

TASKS = {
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
    ap.add_argument("--task", choices=TASKS, default="blocks", help="which step to run (default: blocks)")
    a, rest = ap.parse_known_args()
    sys.exit(subprocess.run([sys.executable, TASKS[a.task], *rest]).returncode)


if __name__ == "__main__":
    main()
