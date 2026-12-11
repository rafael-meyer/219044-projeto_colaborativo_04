# teste/ — experimento em teste (não é a versão oficial do grupo)

Pasta de testes para a pergunta escolhida pelo grupo: **quanto os hábitos de redes sociais e streaming acrescentam à previsão de sofrimento mental (SRQ-20) e de solidão (UCLA-BR), além dos dados sociodemográficos?**

Nada aqui altera os arquivos da raiz do repositório. A entrada dos experimentos de teste é a base antiga `data/processed/old/data_clean.csv` (lida, não modificada), com a qual os resultados guardados foram calculados. Desde 11/12/2026 a base principal do grupo é `data/processed/data_clean2_no_nan.csv`.

## Onde ficam os arquivos (estrutura pedida pelo professor)

Todo o experimento fica em subpastas `teste/`, separado do que é oficial do grupo.

| Arquivo | O que é |
|---|---|
| `src/teste/blocos.csv` | Divisão das 34 variáveis em 3 blocos (aprovada pelo grupo) |
| `src/teste/run_blocks.py` | Roda os modelos para cada bloco e cada alvo e salva tudo em `results/teste/blocks_results.json` |
| `src/teste/run_foundation.py` | Acrescenta o TabPFN v2 (SRQ e UCLA) ao JSON, nas mesmas divisões. Precisa dos pesos `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` e `tabpfn-v2-regressor.ckpt` em `~/.cache/tabpfn/` |
| `src/teste/report_blocks.py` | Lê o JSON e gera `results/teste/report_blocks.md`, as tabelas em `results/tables/teste/` e as figuras PNG/PDF em `results/figures/teste/` |
| `src/teste/qualidade/quality_report.py` | Etapa 2: gera `results/teste/qualidade/` (`achados.csv`, `artigo_vs_dados.csv` e `qualidade.md`, com o FAIR) |
| `src/teste/analises/` | Etapa 4: `shap_analysis.py`, `replicate_authors.py`, `make_variants.py` e `sensitivity.py`. As tabelas vão para `results/tables/teste/` e as figuras para `results/figures/teste/` |
| `data/processed/old/teste/data_clean_with_duplicates.csv` | Variante da limpeza que mantém os envios repetidos (318 linhas) |
| `docs/teste/` | `PLANO_ANALISE.md` (plano travado), `email_autoras.md` (rascunho, não enviado), `RESULTADOS_ETAPA4.md` e este README |

## Desenho

- **Blocos aninhados:** B1 = sociodemográficas (9) → B12 = + hábitos objetivos (20) → B123 = + percepções (5).
- **Alvos:** SRQ-20 ≥ 7 (classificação: ROC-AUC, acurácia balanceada, F1, Brier) e escore UCLA 0–60 (regressão: R², RMSE, MAE; sem MAPE porque há zeros).
- **Nenhuma escala entra como preditora.**
- **Validação:** 5-fold estratificado × 5 sementes (25 divisões); SP ↔ outros estados; mar–abr/2020 ↔ mai/2020 em diante. As mesmas divisões para todos os blocos, modelos e alvos.
- **Modelos:** Linear (logística/Ridge), Random Forest, XGBoost, LightGBM, CatBoost, MLP, com ajuste de hiperparâmetros só no treino de cada divisão. TabPFN/TabICL com `--foundation` (baixam pesos na primeira execução).
- **Vazios:** mediana do treino de cada divisão (sem vazamento).

## Como rodar (da raiz do repositório)

```bash
python read_data.py
python analyze_results.py --task quality
python run_models.py --task blocks          # ~25 min
python run_models.py --task foundation      # TabPFN v2 (pesos em ~/.cache/tabpfn/)
python analyze_results.py --task report
python run_models.py --task variants
python run_models.py --task shap
python run_models.py --task authors
python run_models.py --task sensitivity
```
