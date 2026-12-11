"""Simple checks of the main steps. Run from the repository root: python -m pytest tests"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from read_data import read_data  # noqa: E402


def test_read_data_contract():
    X, y, g = read_data(ROOT / "data/data.csv")
    assert len(X) == len(y) == len(g) > 0
    assert set(y.unique()) <= {0, 1}
    assert "target_cmd" not in X.columns
    assert not set(g.columns) & set(X.columns)


def test_no_srq_items_as_predictors():
    # the target comes from the SRQ-20, so no SRQ item or score may be a predictor
    X, _, _ = read_data(ROOT / "data/data.csv")
    leaked = [c for c in X.columns if c.lower().startswith("srq")]
    assert not leaked, leaked


def test_blocks_file_is_valid():
    b = pd.read_csv(ROOT / "src/teste/blocos.csv")
    clean = pd.read_csv(ROOT / "data/processed/data_clean2_no_nan.csv", nrows=5)
    assert set(b.iloc[:, 1].unique()) <= {1, 2, 3}
    missing = set(b.iloc[:, 0]) - set(clean.columns)
    assert not missing, missing


def test_root_scripts_have_help():
    for script in ("read_data.py", "run_models.py", "analyze_results.py"):
        r = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, (script, r.stderr)
