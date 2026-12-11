"""Load and validate the project CSV and split it into predictors (X), target (y) and groups.

Same contract as the course's read_data.py (target must exist with the exact column name,
predictors must be numeric, no infinite values), adapted to this project:
- the target is binary (0/1): common mental disorder, SRQ-20 >= 7;
- missing values in predictors are ALLOWED and reported, because they mark impossible
  answers removed during cleaning (see data/processed/cleaning_log.csv); they are imputed
  inside each training fold by run_models.py, never on the full data set;
- group columns (for out-of-distribution validation) are returned separately and never
  used as predictors.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = Path("data/data.csv")
DEFAULT_TARGET = "target_cmd"
DEFAULT_GROUPS = ("group_state_sp", "group_period_early")


def read_data(path=DEFAULT_DATA, target=DEFAULT_TARGET, group_cols=DEFAULT_GROUPS, allow_missing=True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    missing_groups = [g for g in group_cols if g not in df.columns]
    if missing_groups:
        raise KeyError(f"Group columns not found: {missing_groups}")

    y = df[target]
    if y.isna().any():
        raise ValueError("Target has missing values.")
    if not set(y.unique()) <= {0, 1}:
        raise ValueError(f"Target must be binary 0/1, found {sorted(y.unique())}.")

    X = df.drop(columns=[target, *group_cols])
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise TypeError(f"Non-numeric predictors: {non_numeric}")
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Predictors contain infinite values.")
    n_missing = int(X.isna().sum().sum())
    if n_missing and not allow_missing:
        raise ValueError(f"Predictors contain {n_missing} missing values.")
    if df.drop(columns=[target, *group_cols]).duplicated().any():
        print("warning: duplicated predictor rows found")

    groups = df[list(group_cols)]
    return X, y.astype(int), groups


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--target", default=DEFAULT_TARGET)
    ap.add_argument("--build", action="store_true",
                    help="first rebuild data/data.csv from data/processed/data_clean2_no_nan.csv (src/make_data_csv.py)")
    a = ap.parse_args()
    if a.build:
        subprocess.run([sys.executable, "src/make_data_csv.py", "--output", a.data], check=True)
    X, y, g = read_data(a.data, a.target)
    print(f"rows={len(X)} predictors={X.shape[1]} target='{a.target}' prevalence={y.mean():.3f}")
    print("missing per predictor:", X.isna().sum()[X.isna().sum() > 0].to_dict())
    for c in g:
        print(c, g[c].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
