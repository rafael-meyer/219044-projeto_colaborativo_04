# teste/ — experimento em teste (não é a versão oficial do grupo)

Pasta de testes para a pergunta escolhida pelo grupo: **quanto os hábitos de redes sociais e streaming acrescentam à previsão de sofrimento mental (SRQ-20) e de solidão (UCLA-BR), além dos dados sociodemográficos?**

Nada aqui altera os arquivos da raiz do repositório. A entrada é `data/processed/data_clean.csv` (lida, não modificada).

## Arquivos

| Arquivo | O que é |
|---|---|
| `blocos.csv` | Divisão das 34 variáveis em 3 blocos (aprovada pelo grupo) |
| `run_blocks.py` | Roda os modelos para cada bloco e cada alvo; salva tudo em `results/blocks_results.json` |
| `run_foundation.py` | Acrescenta o TabPFN v2 (SRQ e UCLA) ao JSON, nas mesmas divisões. Precisa dos pesos `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` e `tabpfn-v2-regressor.ckpt` em `~/.cache/tabpfn/` |
| `report_blocks.py` | Lê o JSON e gera `reports/report_blocks.md`, tabelas CSV e figuras PNG/PDF |
| `results/`, `reports/` | Saídas da última execução |
| `PLANO_ANALISE.md` | Plano de análise travado (etapa 1) |
| `email_autoras.md` | Rascunho do e-mail à autora correspondente (não enviado) |
| `qualidade/` | Etapa 2: `quality_report.py` gera `achados.csv`, `artigo_vs_dados.csv` e `qualidade.md` (inclui FAIR) |
| `analises/` | Etapa 4: `shap_analysis.py`, `replicate_authors.py`, `make_variants.py`, `sensitivity.py`; resumo em `RESULTADOS_ETAPA4.md` |

## Desenho

- **Blocos aninhados:** B1 = sociodemográficas (9) → B12 = + hábitos objetivos (20) → B123 = + percepções (5).
- **Alvos:** SRQ-20 ≥ 7 (classificação: ROC-AUC, acurácia balanceada, F1, Brier) e escore UCLA 0–60 (regressão: R², RMSE, MAE; sem MAPE porque há zeros).
- **Nenhuma escala entra como preditora.**
- **Validação:** 5-fold estratificado × 5 sementes (25 divisões); SP ↔ outros estados; mar–abr/2020 ↔ mai/2020 em diante. As mesmas divisões para todos os blocos, modelos e alvos.
- **Modelos:** Linear (logística/Ridge), Random Forest, XGBoost, LightGBM, CatBoost, MLP, com ajuste de hiperparâmetros só no treino de cada divisão. TabPFN/TabICL com `--foundation` (baixam pesos na primeira execução).
- **Vazios:** mediana do treino de cada divisão (sem vazamento).

## Como rodar (da raiz do repositório)

```bash
python teste/qualidade/quality_report.py
python teste/run_blocks.py                 # ~25 min; --foundation para incluir TabPFN/TabICL
python teste/run_foundation.py           # TabPFN v2 (pesos em ~/.cache/tabpfn/)
python teste/report_blocks.py
python teste/analises/make_variants.py
python teste/analises/shap_analysis.py
python teste/analises/replicate_authors.py
python teste/analises/sensitivity.py
```
