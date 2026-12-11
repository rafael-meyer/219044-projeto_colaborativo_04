"""Build data/data.csv (numeric predictors + target + group columns) from data/processed/data_clean2_no_nan.csv."""
import argparse

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--clean", default="data/processed/data_clean2_no_nan.csv")
ap.add_argument("--dictionary", default="data/processed/data_dictionary.csv")
ap.add_argument("--output", default="data/data.csv")
ap.add_argument("--drop", nargs="*", default=["study_work_h_week"],
                help="predictors left out (default: study_work_h_week, unit per day/per week ambiguous)")
a = ap.parse_args()

df = pd.read_csv(a.clean)
dd = pd.read_csv(a.dictionary)
features = [v for v in dd.query("role == 'feature'").variable if v not in a.drop]
out = df[features].copy()
out["sex"] = out["sex"].map({"female": 1, "male": 0})          # 1 = female
out["group_state_sp"] = df["region_group"].map({"SP": 1, "other": 0})
out["group_period_early"] = (df["collection_period"] == "Mar-Apr 2020").astype(int)
out["target_cmd"] = df["target_cmd"].astype(int)
out.to_csv(a.output, index=False)
print(f"{a.output}: {out.shape[0]} rows x {out.shape[1]} columns")
