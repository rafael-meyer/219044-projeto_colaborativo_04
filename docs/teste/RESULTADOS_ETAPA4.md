# Etapa 4: explicação, reprodução do modelo das autoras, efeito da limpeza e sensibilidade

Todos os números abaixo vêm dos arquivos em `results/tables/teste/`, gerados pelos scripts de `src/teste/analises/`. Desenho conforme `docs/teste/PLANO_ANALISE.md`, seção 5.

## 1. SHAP do modelo completo (B123)

Modelo: Random Forest, o de árvore com melhor média em B123 nos dois alvos. Ajustado uma vez em toda a base, com TreeSHAP nas 302 pessoas. Os coeficientes padronizados da logística e da Ridge estão em `shap_importance.csv`.

**Participação de cada bloco na importância total (soma de |SHAP| médio):**

| Alvo | Sociodemográficas (9 var.) | Hábitos objetivos (20 var.) | Percepções (5 var.) |
|---|---|---|---|
| SRQ-20 ≥ 7 | 32% | 29% | **38%** |
| UCLA | 20% | 27% | **53%** |

**Variáveis mais importantes:**
- **SRQ:** insatisfação com a vida (12%), ansiedade ao ficar desconectado (9%), idade (9%, quanto mais jovem, maior o risco), insatisfação com a aparência (9%), proximidade com personagens, atividade física e ter companheiro(a) (estas duas como proteção) e uso do Twitter.
- **UCLA:** insatisfação com a vida (25%), insatisfação com a aparência (18%), idade, atividade física (proteção) e episódios seguidos.

**Como ler:** as 5 percepções carregam mais importância que as 20 variáveis de hábitos juntas. Os hábitos somam alguma importância, porque cada variável contribui um pouco, mas acrescentar o bloco não melhora a previsão fora da amostra (ver `results/teste/report_blocks.md`). Parte dessa importância é ruído que o modelo aprende no treino e que não se generaliza. SHAP descreve o modelo; não é efeito causal.

Figuras: `figures/shap_srq_beeswarm.png` e `figures/shap_ucla_beeswarm.png`.

## 2. Reprodução do modelo das autoras (TMC, Tabela 2)

Regressão logística com as 8 variáveis do modelo final delas. "raw_318" é a base original sem o menor de idade, com os envios duplicados (provavelmente a base que elas analisaram). "clean_302" é a nossa base limpa.

**Razões de chances, SRQ ≥ 7** (arquivo `authors_or.csv`):

| Variável | Artigo | raw_318 | clean_302 | IC 95% exclui 1 (clean) |
|---|---|---|---|---|
| Companheiro(a) | 0,37 | 0,52 | 0,45 | sim |
| Crença religiosa | 0,37 | 0,68 | 0,67 | **não** |
| Atividade física | 0,45 | 0,71 | 0,69 | **não** |
| Twitter | 2,16 | 1,95 | 2,31 | sim |
| Insatisfação com a vida | 2,89 | 2,59 | 2,78 | sim |
| Ansiedade ao ficar desconectado | 1,95 | 2,25 | 2,25 | sim |
| Séries de ficção | 2,34 | 1,74 | 1,67 | **não** |
| Escore de solidão (por ponto) | 1,09 | 1,09 | 1,09 | sim |

- **Mesma direção:** todas as 8 associações apontam para o mesmo lado do artigo, nas duas bases e nos dois cortes.
- **Corte ≥ 7:** 5 das 8 têm intervalo que exclui 1; crença religiosa, atividade física e séries de ficção perdem significância.
- **Corte ≥ 8:** 6 das 8 têm intervalo que exclui 1. Atividade física e séries de ficção voltam; crença religiosa e ansiedade ao ficar desconectado não.

Como o artigo não informa o corte, não dá para saber qual comparação é a exata.

**Estabilidade por bootstrap** (1000 reamostragens da base limpa, corte ≥ 7): fração das reamostragens em que a associação é significativa no mesmo sentido do artigo. Escore de solidão 100%, insatisfação com a vida 90%, ansiedade ao ficar desconectado 76%, companheiro(a) 75%, Twitter 71%, séries de ficção 36%, atividade física 24%, crença religiosa 22%.

**Desempenho fora da amostra** (AUC, mesmas divisões do experimento principal, arquivo `authors_oos.csv`):

| Modelo | Aleatório | SP ↔ outros estados | Período |
|---|---|---|---|
| Modelo das autoras (8 variáveis, com solidão) | **0,849** | **0,835** | **0,814** |
| Modelo das autoras sem a solidão | 0,769 | 0,763 | 0,764 |
| Nosso B123 + solidão (35 variáveis) | 0,820 | 0,783 | 0,774 |
| Nosso B123, sem solidão (Linear) | 0,785 | 0,766 | 0,765 |

**Leitura justa:**
- O modelo das autoras prevê bem fora da amostra e generaliza entre estados e períodos, o que conta a favor do estudo delas.
- A maior parte do desempenho vem do escore de solidão: sem ele, o modelo cai para o nível do nosso.
- Com a solidão incluída, o modelo enxuto delas (8 variáveis) supera o nosso com 35. Com 302 pessoas, menos variáveis generalizam melhor.

## 3. Efeito da limpeza (arquivo `sensitivity_summary.csv`)

Linear (ajustado) e Random Forest (parâmetros fixos), validação 5×5. "Ganho" é a diferença pareada da métrica principal ao acrescentar o bloco, com intervalo de 95% por bootstrap.

| Base | n | Modelo | SRQ: ganho dos hábitos | SRQ: ganho das percepções | UCLA: R² B123 |
|---|---|---|---|---|---|
| Principal (limpa) | 302 | Random Forest | +0,010 [−0,004; 0,022] | +0,082 [0,062; 0,100] | 0,141 |
| **Com os duplicados** | 318 | Random Forest | **+0,044 [0,031; 0,056]** | +0,073 [0,057; 0,088] | **0,172** |
| Principal (limpa) | 302 | Linear | +0,007 [−0,011; 0,025] | +0,076 [0,062; 0,090] | 0,103 |
| Com os duplicados | 318 | Linear | +0,017 [0,000; 0,033] | +0,077 [0,062; 0,091] | 0,119 |

**Leitura:** com os envios duplicados, a mesma pessoa pode cair no treino e no teste ao mesmo tempo. O Random Forest, que memoriza bem, passa a mostrar um ganho dos hábitos que desaparece na base limpa, e o R² da solidão sobe artificialmente. A remoção dos duplicados muda uma conclusão (se hábitos importam) e evita um resultado otimista.

## 4. Sensibilidade

| Variante | n | SRQ: ganho percepções (Linear) | SRQ: ganho hábitos (Linear) | UCLA: ganho percepções (RF) |
|---|---|---|---|---|
| Principal | 302 | +0,076 | +0,007 (IC cruza 0) | +0,133 |
| Sem linhas com ausente | 269 | +0,069 | +0,015 (IC cruza 0) | +0,110 |
| Só idades válidas | 290 | +0,072 | 0,000 (IC cruza 0) | +0,111 |
| SRQ ≥ 8 | 302 | +0,089 | −0,006 (IC cruza 0) | — |

**Leitura:** a conclusão principal se mantém em todas as variantes da base limpa: os hábitos objetivos não acrescentam de forma detectável, e as percepções acrescentam de forma consistente. O mesmo vale nos cenários por estado e por período (tabela completa no CSV).

## 5. Limites desta etapa

- **SHAP:** ajustado na base inteira, para descrever o modelo; não é uma estimativa fora da amostra.
- **Random Forest das análises de sensibilidade:** usa parâmetros fixos para caber no tempo. Os números dele diferem um pouco do experimento principal, que ajusta os parâmetros em cada divisão.
- **Modelo das autoras:** reproduzimos como regressão logística comum. O GAMLSS binomial com ligação logit equivale a ela para um alvo binário, mas detalhes do ajuste original podem diferir.
- **Base "raw_318":** é a nossa melhor aproximação da base analisada no artigo, não a base exata.

## Teste das opções de tratamento (11/12/2026)

Script: `src/teste/analises/treatment_variants.py` (`python run_models.py --task treatment`). Tabelas: `results/tables/teste/treatment_summary.csv` e `treatment_per_split.csv`. Blocos 1+2+3; 25 splits aleatórios (5 folds × 5 seeds); cada variante comparada com a limpeza atual nas mesmas pessoas de teste, com IC 95% por bootstrap da diferença.

- Todas as diferenças ficaram pequenas: no máximo 0,013 de AUC e 0,016 de R².
- Retirar dados não melhorou a previsão. Casos completos piorou o RF no SRQ (−0,013 AUC, IC [−0,019; −0,006]); tirar os NumIDs 55/84/28/248 piorou o RF no SRQ (−0,007, IC [−0,012; −0,003]) e não mudou a UCLA de forma significativa.
- Regra de pergunta-filtro, log das horas e ×5: efeito praticamente nulo (|diferença| ≤ 0,003, ICs cruzando ou encostando em 0).
- Indicador de faltante piorou o modelo Linear (SRQ −0,007 AUC; UCLA −0,015 R²); MICE ficou igual ao atual, exceto RF na UCLA (−0,005).
- Relatório do grupo completo: única melhora com IC acima de 0 foi RF na UCLA (+0,007, IC [0,001; 0,013]), mas essa variante imputa antes de separar treino e teste (vazamento), então o ganho não pode ser atribuído ao tratamento.
- Conclusão: manter a limpeza atual com mediana/moda dentro do fold; sem indicador de faltante; ×5 e exclusões não se justificam pelo desempenho.

## Retirar a coluna de horas de estudo/trabalho (11/12/2026)

`python run_models.py --task treatment --variants main drop_hours --suffix _drop_hours` → `results/tables/teste/treatment_summary_drop_hours.csv`.

- SHAP (RF, base atual): `study_work_h_week` é a 15ª de 34 variáveis no SRQ (2,1% do SHAP total) e a 14ª na UCLA (1,8%).
- Sem a coluna, os quatro modelos melhoram um pouco, todos com IC 95% acima de 0: SRQ Linear +0,002 AUC [0,000; 0,004], SRQ RF +0,005 [0,001; 0,009], UCLA Linear +0,003 R² [0,001; 0,005], UCLA RF +0,013 [0,007; 0,019].
- Leitura: a coluna, ambígua quanto à unidade, acrescenta mais ruído que informação; retirá-la resolve a dúvida do ×5 e melhora levemente a previsão.

## Base do grupo (data_clean2_no_nan) × base atual, ambas sem horas (11/12/2026)

`python src/teste/analises/compare_clean2.py` → `data/processed/teste/data_clean2_no_nan_sem_horas.csv` e `results/tables/teste/clean2_*.csv`.

- Base do grupo: 298 pessoas (sem os NumIDs 28, 55, 84, 248); alvos idênticos à base atual nas pessoas em comum.
- Diferenças nas 298 pessoas em comum: 61 de 9.834 células (0,6%); 49 são vazios preenchidos (sexo 4, idade 11, tempo de streaming 16, etc.) e 23 são episódios/gêneros zerados pela regra de pergunta-filtro.
- Previsão (mesmos 25 splits, mesmas pessoas de teste): diferença entre −0,003 e +0,001, todos os IC 95% cruzando 0. As duas bases são equivalentes para a previsão.

## Script de classificação do grupo nas duas bases (target_cmd, 11/12/2026)

`python src/teste/analises/compare_clean2_classification.py` → `results/tables/teste/clean2_cls_*.csv`. Mesmas 17 variáveis, modelos e grades de `src/train_ml_classification.py`, com mediana dentro do fold e busca reduzida (15 combinações, 3 folds internos, 5×5 externos); 298 pessoas em comum, mesmos splits.

- ROC-AUC, base atual × base do grupo: Logística 0,784 × 0,782; RF 0,769 × 0,771; HistGB 0,755 × 0,754. Todas as diferenças entre −0,006 e +0,006, com IC 95% cruzando 0 (exceto F1 do RF, −0,003, IC [−0,007; −0,000], desprezível).
- Mesma conclusão da comparação anterior: as bases são equivalentes para prever TMC.

## Decisão do grupo (11/12/2026)

Base principal passa a ser `data/processed/data_clean2_no_nan.csv` (298 pessoas). As bases anteriores foram movidas, sem alteração, para `data/processed/old/` (`data_clean.csv`, `data_clean_no_nan.csv`) e `data/processed/old/teste/` (`data_clean_with_duplicates.csv`, `data_clean2_no_nan_sem_horas.csv`). `data/data.csv` foi refeito a partir da nova base (`python read_data.py --build`). Os scripts de `src/teste/` continuam lendo `old/data_clean.csv` por padrão, para reproduzir os resultados acima.

## Modelagem completa na base nova, sem horas (11/12/2026)

Base `data/processed/data_clean2_no_nan.csv` (298 pessoas), blocos `src/teste/blocos_sem_horas.csv` (33 preditores). Resultados em `results/base_nova/` (JSON e `report_blocks.md`), `results/tables/base_nova/` e `results/figures/base_nova/`. Comandos:
`python run_models.py --task blocks --data data/processed/data_clean2_no_nan.csv --blocks src/teste/blocos_sem_horas.csv --output results/base_nova/blocks_results.json`, depois `--task foundation` (mesmos argumentos, `--results`), `python analyze_results.py --task report --input results/base_nova/blocks_results.json --sub base_nova` e `--task shap` com `--tables/--figures results/.../base_nova`.

- SRQ (AUC, 5×5, B123): TabPFN 0,785; Linear 0,782; RF 0,771; XGBoost 0,752; CatBoost 0,750; LightGBM 0,746; MLP 0,734. TabPFN × Linear: p Holm 0,42 (empate); TabPFN supera os demais (p Holm ≤ 0,001).
- UCLA (R², B123): RF 0,127; CatBoost 0,119; TabPFN 0,113; XGBoost 0,113; Linear 0,111; LightGBM 0,101; MLP 0,028. RF só difere do MLP (p Holm < 0,001).
- Ganho dos blocos: hábitos objetivos ≈ 0 (IC cruza 0 na maioria; só TabPFN no SRQ +0,023 [0,006; 0,042]); percepções +0,07 a +0,11 AUC e +0,11 a +0,15 R², IC acima de 0 em todos os modelos.
- SHAP (RF): percepções 43% (SRQ) e 47% (UCLA); sociodemográficos 30% e 23%; hábitos 26% e 30%. Principal variável: insatisfação consigo.
- Conclusões iguais às da base antiga.

## Pergunta "só digital" (TMC, base nova, 11/12/2026)

`python src/teste/run_blocks.py --data data/processed/data_clean2_no_nan.csv --blocks src/teste/blocos_sem_horas.csv --targets srq --block-sets B2 B3 B23 --foundation --output results/base_nova/digital_only.json` e `python src/teste/analises/digital_only_report.py` → `results/tables/base_nova/digital_only_*.csv`, `results/figures/base_nova/digital_only_auc.png`.

- Só digital (hábitos + percepções, 25 preditores): AUC 0,72–0,76 em todos os 7 modelos (Linear 0,764 [0,737; 0,792]; TabPFN 0,756; RF 0,755); limite inferior do IC ≥ 0,69 em todos.
- Só hábitos: 0,57–0,64 (abaixo de 0,70 em todos). Só percepções: 0,71–0,76.
- Só digital × sociodemográfico: +0,06 a +0,08 (IC acima de 0 em todos). Só digital × todos os blocos: −0,013 a −0,030 (IC abaixo de 0 em 6 de 7).
- Generalização (estado/período), Linear: 0,745/0,746.
- Hipótese: confirmada para o conjunto digital como um todo (discriminação aceitável), mas o poder vem das percepções/autoimagem, não dos hábitos; hábitos sozinhos não atingem 0,70.

## TabICL no TMC, só digital (14/12/2026)

`python src/teste/tmc/improve_tmc.py --models Linear TabICL --name tmc_tabicl --tabicl-path <tabicl-classifier-v2-20260212.ckpt>` → `results/tables/tmc/tmc_tabicl_*.csv`.

- TabICL: AUC 0,760 (Linear 0,765; diferença −0,005, IC [−0,014; 0,003]). Acurácia balanceada com corte ajustado 0,718 (Linear 0,720; diferença −0,002, IC [−0,021; 0,017]).
- Com corte de 50%, o TabICL já é equilibrado (0,701); o corte ajustado acrescenta pouco (+0,017, IC cruza 0).
- Generalização: estado 0,749 (Linear 0,750); período 0,712 (Linear 0,750).
- Conclusão: TabICL empata com o Linear e com o TabPFN; não supera o modelo simples. CARTE não incluído (exige fastText de ~7 GB e foi feito para tabelas com texto).

## Pipeline principal de TMC (14/12/2026)

`python run_models.py` (src/tmc.py) e `python analyze_results.py` (src/tmc_report.py) → `results/tmc/report_tmc.md`, `results/tables/tmc/`, `results/figures/tmc/`. 8 modelos, corte de Youden escolhido no treino, 25 divisões + estado + período.

- Índices (src/teste/tmc/features_tmc.py): índice das percepções melhora a logística (AUC +0,009 [0,004; 0,013]; acurácia balanceada +0,020 [0,008; 0,034]); subíndices iguais; interações neutras; seleção L1 e "só percepções" pioram.
- Conjunto final B23i (só digital + índice): Linear AUC 0,771, acurácia balanceada 0,738 (a maior; supera TabICL, XGBoost, CatBoost, LightGBM e MLP com p Holm < 0,01; RF e TabPFN p Holm 0,06). TabPFN AUC 0,775 (empata com o Linear, p Holm 0,52).
- Generalização (B23i, Linear): estado 0,754; período 0,758.
- Modelo final (logística, B23i, todos os dados): maiores pesos em índice das percepções, insatisfação consigo, aparência, ansiedade offline, uso do Twitter; percepções = 54% do SHAP.

## Sensibilidade: sem as percepções parecidas com sintomas (14/12/2026)

`python src/teste/tmc/sensitivity_symptoms.py` → `results/tables/tmc/symptoms_*.csv`. Retira `anxious_offline` e `dissatisfied_self` (próximas de itens do SRQ-20); índice recalculado com as 3 restantes.

- Logística: final AUC 0,774 / AB 0,740; sem as 2 percepções 0,729 [0,699; 0,758] / 0,674 (−0,045 AUC; −0,067 AB); sem elas e sem índice 0,722 / 0,663; só hábitos 0,642 / 0,614.
- Generalização sem as 2 percepções (logística): estado 0,720; período 0,721.
- Leitura: o modelo continua com discriminação aceitável sem as percepções parecidas com sintomas, e bem acima do modelo só com hábitos; cerca de um terço do ganho das percepções sobre os hábitos vem dessas duas variáveis.
