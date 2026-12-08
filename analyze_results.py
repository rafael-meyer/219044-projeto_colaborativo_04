"""Summarise and compare results, with tables and figures (course step 3). Each task runs a script kept in src/.

Tasks (--task):
  report   TEST - report on blocks and models from results/teste/blocks_results.json: summary per
           model and block, block gains with bootstrap CIs, Friedman + Wilcoxon (Holm), composite index
           (src/teste/report_blocks.py -> results/teste/report_blocks.md, results/tables/teste/,
           results/figures/teste/)
  quality  TEST - data-quality findings and article x data check, read from data/raw/
           (src/teste/qualidade/quality_report.py -> results/teste/qualidade/)

Any option after the task is passed to that script, e.g.
  python analyze_results.py --task report --help
"""
import argparse
import subprocess
import sys

TASKS = {
    "report": "src/teste/report_blocks.py",
    "quality": "src/teste/qualidade/quality_report.py",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, default="report", help="which step to run (default: report)")
    a, rest = ap.parse_known_args()
    sys.exit(subprocess.run([sys.executable, TASKS[a.task], *rest]).returncode)


if __name__ == "__main__":
    main()
