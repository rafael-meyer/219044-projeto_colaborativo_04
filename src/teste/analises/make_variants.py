"""TEST — build the data variant WITH the repeated submissions (for the cleaning-effect analysis).

Runs the cleaning notebook (notebooks/01_limpeza.ipynb) unchanged except DROP_REPEAT_SUBMISSIONS = False,
in a temporary folder, and saves its data_clean.csv as data/processed/old/teste/data_clean_with_duplicates.csv.
"""
import json, os, shutil, tempfile
from pathlib import Path

root = Path.cwd()
nb = json.load(open(root / "notebooks/01_limpeza.ipynb"))
out = root / "data/processed/old/teste"; out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(root / "data/raw/banco_de_dados_20250720.csv", tmp)
    os.chdir(tmp)
    g = {}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]).replace("DROP_REPEAT_SUBMISSIONS = True", "DROP_REPEAT_SUBMISSIONS = False")
        exec(src, g)
    shutil.copy("data_clean.csv", out / "data_clean_with_duplicates.csv")
    os.chdir(root)
print("rows:", sum(1 for _ in open(out / "data_clean_with_duplicates.csv")) - 1)
