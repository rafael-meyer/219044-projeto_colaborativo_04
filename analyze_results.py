"""Summarise and compare results, with tables and figures (course step 3).

Default task: tmc — reads results/tables/tmc/metrics_per_split.csv (from run_models.py) and writes summaries with
95% bootstrap CIs, Friedman and Wilcoxon (Holm) tests, figures, and the coefficients and SHAP values of the final
model (logistic regression, digital-only set) to results/tables/tmc/, results/figures/tmc/ and results/tmc/report_tmc.md.

Other tasks run earlier TEST scripts kept in src/teste/ (any option after the task is passed to that script):
  report   blocks report (src/teste/report_blocks.py)
  quality  data-quality findings (src/teste/qualidade/quality_report.py)
"""
import argparse
import subprocess
import sys

TEST_TASKS = {"report": "src/teste/report_blocks.py", "quality": "src/teste/qualidade/quality_report.py"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["tmc", *TEST_TASKS], default="tmc", help="default: tmc")
    ap.add_argument("--data", default="data/processed/data_clean2_no_nan.csv")
    ap.add_argument("--blocks", default="src/teste/blocos_sem_horas.csv")
    ap.add_argument("--final-set", default="B23i", choices=["B23", "B123", "B23i"])
    a, rest = ap.parse_known_args()
    if a.task != "tmc":
        sys.exit(subprocess.run([sys.executable, TEST_TASKS[a.task], *rest]).returncode)
    sys.path.insert(0, "src")
    from tmc_report import main as report
    report(a.data, a.blocks, a.final_set)


if __name__ == "__main__":
    main()
