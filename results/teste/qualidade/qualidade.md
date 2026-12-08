# Qualidade dos dados e conferência com o artigo

Arquivo original: `data/raw/banco_de_dados_20250720.csv` (319 registros). Nenhuma alteração foi feita nele.

## Achados

| category           | finding                                                      |   n | detail                                                                         | action_in_cleaning                                          |
|:-------------------|:-------------------------------------------------------------|----:|:-------------------------------------------------------------------------------|:------------------------------------------------------------|
| duplicates         | records identical in all 76 answers (only timestamp differs) |  30 | 30 records in 14 groups; 16 are repeats                                        | keep the earliest submission of each group, drop the others |
| inclusion          | participant under 18 at collection                           |   1 | README and article say under-18 were excluded                                  | dropped                                                     |
| dates              | birth year 2019-2020 (age 0-1 at collection)                 |  12 | typing error; age cannot be computed                                           | birth date set to missing                                   |
| dates              | collection date after 2020-12-31                             |   1 | README states collection until end of 2020                                     | kept and flagged                                            |
| dates              | two timestamp formats in Datadecol1                          | 178 | with and without seconds; all month/day/year                                   | parsed both formats                                         |
| impossible values  | Horas24 (streaming hours per day) > 24                       |  16 | max 240                                                                        | set to missing                                              |
| impossible values  | Tempo17 (minutes per day on social media) > 1440             |   1 | max 3000                                                                       | set to missing                                              |
| impossible values  | Tempomax22 (usual max minutes offline) > 10080 (1 week)      |   1 | max 1000000                                                                    | set to missing                                              |
| implausible values | Horasdia7 (study/work hours per week) > 112                  |   1 | max 120                                                                        | set to missing                                              |
| missing            | empty cells in the original file                             |   7 | Estado4: 1; RelaConj8: 1; Comedia26: 1; Acao29: 1; Misterio30: 2; Romance32: 1 | kept missing; imputed inside each training fold             |
| documentation      | column names with trailing space, typos or accents           |   5 | 'Atividade11 ' (space), Insatisafação19, Ficcção28, Crença10, Sensação35       | renamed                                                     |
| documentation      | names differ between codebook and CSV                        |   2 | Apprela16 vs Appreal16; RelaConj8 vs Relaconj8                                 | noted                                                       |
| documentation      | README lists file names that differ from the package         |   1 | e.g. 'Banco_de_dados_2020' vs banco_de_dados_20250720.csv                      | noted                                                       |

NumIDs de cada achado em `achados.csv`.

## Artigo × dados

| item                           | article                                 | recomputed_raw_319                               | note                                                  | status                                          |
|:-------------------------------|:----------------------------------------|:-------------------------------------------------|:------------------------------------------------------|:------------------------------------------------|
| participants                   | 319                                     | 319                                              |                                                       | match                                           |
| female (%)                     | 70.8                                    | 70.8                                             | denominator: answered female or male (315)            | match                                           |
| São Paulo state (%)            | 58.5                                    | 58.5                                             | denominator: state answered (318)                     | match                                           |
| religious belief (%)           | 70.2                                    | 70.2                                             |                                                       | match                                           |
| students (%)                   | 72.7                                    | 72.7                                             |                                                       | match                                           |
| without partner (%)            | 55.3                                    | 55.2                                             |                                                       | match                                           |
| practise physical activity (%) | 51.7                                    | 51.7                                             |                                                       | match                                           |
| WhatsApp users (%)             | 99.1                                    | 99.1                                             |                                                       | match                                           |
| Instagram users (%)            | 90.3                                    | 90.3                                             |                                                       | match                                           |
| no suicidal ideation (%)       | 88.7                                    | 88.7                                             |                                                       | match                                           |
| UCLA mean (SD)                 | 20.99 (14.04)                           | 20.99 (14.04)                                    |                                                       | match                                           |
| age minimum                    | 17.6                                    | 17.4                                             |                                                       | under 18 despite the exclusion criterion        |
| age median                     | 24.0                                    | 23.7                                             | computed without the 12 birth-date typos              | close; how age was computed is not reported     |
| age mean (SD)                  | 26.4 (7.61)                             | 26.1 (7.50)                                      | computed without the 12 birth-date typos              | close; how age was computed is not reported     |
| TMC cases, n (%)               | 158 (49.5)                              | SRQ>=7: 173; SRQ>=8: 143                         | cut-off not reported in the article                   | not reproducible with the published information |
| cut-off search                 | -                                       | >=5: 218; >=6: 193; >=7: 173; >=8: 143; >=9: 132 | no single cut-off gives 158                           | not reproducible                                |
| Table 2, social-media variable | OR 1.2945; CI of beta (0.0486 | 0.4677) | exp(0.7731) = 2.17                               | printed as 'Uso do ƒ®'; text reports 2.16 for Twitter | internal inconsistency in the table             |
| Methods, significance level    | α = 0.005                               | -                                                | results discussed at p < 0.05                         | likely typo                                     |

Leitura: "differs" e "not reproducible" significam que o número não é obtido com a informação publicada. Não indicam, por si, erro de análise das autoras; o corte do SRQ e as exclusões podem não estar descritos.

## Diagnóstico FAIR

| FAIR | Item | Situação |
|---|---|---|
| Findable | DOI persistente (10.48331/SCIELODATA.F7C0LM) e metadados no SciELO Data (Dataverse) | ✅ |
| Accessible | Download aberto, sem cadastro | ✅ |
| Interoperable | CSV (sep=";", latin-1); codebook só em PDF; nomes de colunas com acento e espaço | ⚠️ |
| Reusable | Licença CC BY 4.0; README com nomes de arquivos desatualizados; sem dicionário legível por máquina; sem registro das exclusões | ⚠️ |
