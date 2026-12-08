"""TEST — data-quality findings and article-vs-data check for SciELO Data f7c0lm.

Reads the ORIGINAL file (data/raw/banco_de_dados_20250720.csv) without changing it and writes:
  results/teste/qualidade/achados.csv          one row per data-quality finding, with counts and NumIDs
  results/teste/qualidade/artigo_vs_dados.csv  numbers published in the article vs. recomputed from the raw data
  results/teste/qualidade/qualidade.md         readable summary (includes the FAIR checklist)
Article: Oliveira AS, Pedrollo LFS, Vedana KGG, Silva AC. Rev Gaucha Enferm. 2025;46:e20240115.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--raw", default="data/raw/banco_de_dados_20250720.csv")
ap.add_argument("--out", default="results/teste/qualidade")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(a.raw, sep=";", encoding="latin-1", dtype=str)
df = raw.copy(); df.columns = [c.strip() for c in df.columns]
df = df.apply(lambda s: s.str.strip()).replace({"": np.nan})
n = len(df)
num = lambda c: pd.to_numeric(df[c], errors="coerce")
ids = lambda m: ", ".join(df.loc[m, "NumID"].astype(str).tolist())

ct = pd.to_datetime(df.Datadecol1, format="%m/%d/%Y %H:%M:%S", errors="coerce").fillna(
    pd.to_datetime(df.Datadecol1, format="%m/%d/%Y %H:%M", errors="coerce"))
bd = pd.to_datetime(df.Datadenasci2, format="%d/%m/%Y", errors="coerce")
age = (ct - bd).dt.days / 365.25
typo = bd.dt.year >= 2019
answers = [c for c in df.columns if c not in ("NumID", "Datadecol1")]
dup_all = df.duplicated(subset=answers, keep=False)
dup_extra = df.duplicated(subset=answers, keep="first")   # by file order; the cleaning keeps the earliest timestamp
srq = df[[f"SRQ{i}" for i in range(1, 21)]].astype(int).eq(1).sum(axis=1)
ucla = df[[f"UCLA{i}" for i in range(1, 21)]].astype(int).sum(axis=1)

F = []
def add(cat, item, mask_or_n, detail, action):
    m = mask_or_n if isinstance(mask_or_n, pd.Series) else None
    F.append(dict(category=cat, finding=item, n=int(m.sum()) if m is not None else mask_or_n,
                  numids=ids(m) if m is not None and m.sum() <= 40 else "", detail=detail, action_in_cleaning=action))

add("duplicates", "records identical in all 76 answers (only timestamp differs)", dup_all,
    f"{dup_all.sum()} records in {df[dup_all].groupby(answers, dropna=False).ngroups} groups; {dup_extra.sum()} are repeats",
    "keep the earliest submission of each group, drop the others")
add("inclusion", "participant under 18 at collection", (age < 18) & ~typo, "README and article say under-18 were excluded",
    "dropped")
add("dates", "birth year 2019-2020 (age 0-1 at collection)", typo, "typing error; age cannot be computed", "birth date set to missing")
add("dates", "collection date after 2020-12-31", ct >= "2021-01-01", "README states collection until end of 2020", "kept and flagged")
add("dates", "two timestamp formats in Datadecol1", int((df.Datadecol1.str.count(":") == 1).sum()),
    "with and without seconds; all month/day/year", "parsed both formats")
add("impossible values", "Horas24 (streaming hours per day) > 24", num("Horas24") > 24, "max " + str(num("Horas24").max()), "set to missing")
add("impossible values", "Tempo17 (minutes per day on social media) > 1440", num("Tempo17") > 1440, "max " + str(num("Tempo17").max()),
    "set to missing")
add("impossible values", "Tempomax22 (usual max minutes offline) > 10080 (1 week)", num("Tempomax22") > 10080,
    "max " + str(num("Tempomax22").max()), "set to missing")
add("implausible values", "Horasdia7 (study/work hours per week) > 112", num("Horasdia7") > 112, "max " + str(num("Horasdia7").max()),
    "set to missing")
add("missing", "empty cells in the original file", int(df.drop(columns=["NumID"]).isna().sum().sum()),
    "; ".join(f"{c}: {v}" for c, v in df.isna().sum().items() if v), "kept missing; imputed inside each training fold")
add("documentation", "column names with trailing space, typos or accents", 5,
    "'Atividade11 ' (space), Insatisafação19, Ficcção28, Crença10, Sensação35", "renamed")
add("documentation", "names differ between codebook and CSV", 2, "Apprela16 vs Appreal16; RelaConj8 vs Relaconj8", "noted")
add("documentation", "README lists file names that differ from the package", 1, "e.g. 'Banco_de_dados_2020' vs banco_de_dados_20250720.csv",
    "noted")
pd.DataFrame(F).to_csv(out / "achados.csv", index=False)

# article vs data (article numbers are as printed in the article)
fem = (df.Sexo3 == "1")
rows = [
    ("participants", "319", n, "", "match"),
    ("female (%)", "70.8", round(100 * fem.sum() / df.Sexo3.isin(["1", "2"]).sum(), 1), "denominator: answered female or male (315)", ""),
    ("São Paulo state (%)", "58.5", round(100 * (df.Estado4 == "1").sum() / df.Estado4.notna().sum(), 1), "denominator: state answered (318)", ""),
    ("religious belief (%)", "70.2", round(100 * (df["Crença10"] == "1").mean(), 1), "", ""),
    ("students (%)", "72.7", round(100 * (df.Estudo5 == "1").mean(), 1), "", ""),
    ("without partner (%)", "55.3", round(100 * (df.RelaConj8 == "2").mean(), 1), "", ""),
    ("practise physical activity (%)", "51.7", round(100 * (df.Atividade11 == "1").mean(), 1), "", ""),
    ("WhatsApp users (%)", "99.1", round(100 * (df.Whats15 == "1").mean(), 1), "", ""),
    ("Instagram users (%)", "90.3", round(100 * (df.Insta13 == "1").mean(), 1), "", ""),
    ("no suicidal ideation (%)", "88.7", round(100 * (df.SRQ20 == "2").mean(), 1), "", ""),
    ("UCLA mean (SD)", "20.99 (14.04)", f"{ucla.mean():.2f} ({ucla.std():.2f})", "", ""),
    ("age minimum", "17.6", round(age[~typo].min(), 1), "", "under 18 despite the exclusion criterion"),
    ("age median", "24.0", round(age[~typo].median(), 1), "computed without the 12 birth-date typos", "close; how age was computed is not reported"),
    ("age mean (SD)", "26.4 (7.61)", f"{age[~typo].mean():.1f} ({age[~typo].std():.2f})", "computed without the 12 birth-date typos", "close; how age was computed is not reported"),
    ("TMC cases, n (%)", "158 (49.5)", f"SRQ>=7: {(srq >= 7).sum()}; SRQ>=8: {(srq >= 8).sum()}", "cut-off not reported in the article",
     "not reproducible with the published information"),
]
av = pd.DataFrame(rows, columns=["item", "article", "recomputed_raw_319", "note", "status"])
def status(r):
    if r.status:
        return r.status
    try:
        return "match" if abs(float(str(r.article).split()[0]) - float(str(r.recomputed_raw_319).split()[0])) <= 0.15 else "differs"
    except ValueError:
        return "check"
av["status"] = av.apply(status, axis=1)
extra = [("cut-off search", "-", "; ".join(f">={c}: {(srq >= c).sum()}" for c in range(5, 10)), "no single cut-off gives 158", "not reproducible"),
         ("Table 2, social-media variable", "OR 1.2945; CI of beta (0.0486 | 0.4677)", "exp(0.7731) = 2.17",
          "printed as 'Uso do ƒ®'; text reports 2.16 for Twitter", "internal inconsistency in the table"),
         ("Methods, significance level", "α = 0.005", "-", "results discussed at p < 0.05", "likely typo")]
av = pd.concat([av, pd.DataFrame(extra, columns=av.columns)])
av.to_csv(out / "artigo_vs_dados.csv", index=False)

fair = """| FAIR | Item | Situação |
|---|---|---|
| Findable | DOI persistente (10.48331/SCIELODATA.F7C0LM) e metadados no SciELO Data (Dataverse) | ✅ |
| Accessible | Download aberto, sem cadastro | ✅ |
| Interoperable | CSV (sep=";", latin-1); codebook só em PDF; nomes de colunas com acento e espaço | ⚠️ |
| Reusable | Licença CC BY 4.0; README com nomes de arquivos desatualizados; sem dicionário legível por máquina; sem registro das exclusões | ⚠️ |
"""
md = ["# Qualidade dos dados e conferência com o artigo\n\n",
      f"Arquivo original: `{a.raw}` ({n} registros). Nenhuma alteração foi feita nele.\n\n",
      "## Achados\n\n", pd.DataFrame(F).drop(columns=["numids"]).to_markdown(index=False), "\n\n",
      "NumIDs de cada achado em `achados.csv`.\n\n## Artigo × dados\n\n", av.to_markdown(index=False), "\n\n",
      "Leitura: \"differs\" e \"not reproducible\" significam que o número não é obtido com a informação publicada. "
      "Não indicam, por si, erro de análise das autoras; o corte do SRQ e as exclusões podem não estar descritos.\n\n",
      "## Diagnóstico FAIR\n\n", fair]
(out / "qualidade.md").write_text("".join(md), encoding="utf-8")
print(pd.DataFrame(F)[["finding", "n"]].to_string(index=False)); print(av[["item", "article", "recomputed_raw_319", "status"]].to_string(index=False))
