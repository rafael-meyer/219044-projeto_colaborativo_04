# Plano de análise (travado em 07/12/2026)

Este documento fixa as decisões antes das análises das etapas 2 a 4. Qualquer mudança posterior deve ser registrada no fim, com data e motivo.

**Transparência:** o experimento dos blocos (seção 3) e o TabPFN já tinham sido rodados quando este plano foi escrito (commits `9d9c92c`, `3613ff2`, `ed20448`). As análises da seção 5 são as que ficam travadas a partir daqui.

## 1. Pergunta

Quanto os hábitos de uso de redes sociais e streaming acrescentam à previsão de sofrimento mental (SRQ-20) e de solidão (UCLA-BR), além dos dados sociodemográficos? Esse ganho se mantém fora do recorte (outro estado, outro período)?

O estudo é de **previsão**, não de causa. O artigo original (Oliveira et al., 2025) é de **associação** (GAMLSS na amostra toda).

## 2. Dados

- **Fonte:** SciELO Data, DOI 10.48331/SCIELODATA.F7C0LM, licença CC BY 4.0. Artigo: Oliveira AS, Pedrollo LFS, Vedana KGG, Silva AC. Rev Gaúcha Enferm. 2025;46:e20240115.
- **Base principal:** `data/processed/data_clean.csv` (302 pessoas). Ela remove 16 envios duplicados e 1 menor de idade; valores impossíveis viram ausentes.
- **Ausentes:** preenchidos com a mediana do treino, dentro de cada divisão (sem vazamento).

## 3. Desenho principal

| Item | Decisão |
|---|---|
| Alvo 1 | `target_cmd` = SRQ-20 ≥ 7 (classificação) |
| Alvo 2 | `ucla_score` 0–60 (regressão; sem MAPE porque há zeros) |
| Escalas como preditoras | Nunca |
| Blocos | B1 sociodemográficas (9) → B12 + hábitos objetivos (20) → B123 + percepções (5); ver `blocos.csv` |
| Modelos | Linear (logística/Ridge), Random Forest, XGBoost, LightGBM, CatBoost, MLP (ajustados só no treino); TabPFN v2 (sem ajuste) |
| Validação | 5 folds estratificados × 5 sementes (11, 23, 37, 41, 53); SP ↔ outros estados; mar–abr/2020 ↔ mai/2020+ |
| Métricas SRQ | ROC-AUC (principal), acurácia balanceada, F1, Brier |
| Métricas UCLA | R² (principal), RMSE, MAE |
| Resultado principal | Ganho de cada bloco, pareado nas mesmas divisões, com intervalo de 95% por bootstrap |
| Comparação de modelos | Friedman + Wilcoxon pareado com correção de Holm (cenário aleatório) e índice composto por ranking |

## 4. Modelos fundacionais

- **TabPFN v2:** incluído, com pesos oficiais Prior-Labs, `tabpfn==2.1.3`.
- **TabICL e CARTE:** fora desta versão. A rede deste ambiente bloqueia o download dos pesos, e o CARTE depende de embeddings de texto dos nomes das colunas, que aqui são curtos e sem texto livre. A ausência vai justificada no artigo.

## 5. Análises travadas (etapas 2 a 4)

1. **Qualidade dos dados:** tabela de achados (duplicados, menor de idade, datas, valores impossíveis, documentação) e diagnóstico FAIR.
2. **Artigo × dados:** recalcular os números publicados que dão para recalcular.
3. **Explicação:** SHAP do modelo de árvore com melhor média no bloco B123 para cada alvo, mais os coeficientes padronizados da logística/Ridge. Importância somada por bloco.
4. **Reprodução do modelo das autoras (TMC):** regressão logística com as 8 variáveis da Tabela 2 delas (companheiro, crença religiosa, atividade física, Twitter, insatisfação com a vida, ansiedade ao ficar desconectado, séries de ficção, escore de solidão).
   - Razões de chances na base original (318, sem o menor) e na base limpa (302).
   - Estabilidade por bootstrap (1000 reamostragens): em quantas o intervalo exclui 1.
   - AUC fora da amostra (5×5), comparada com o nosso B123.
5. **Efeito da limpeza:** o experimento dos blocos com Linear (ajustado) e Random Forest (parâmetros fixos: 300 árvores, `min_samples_leaf=5`, `max_features=0.3`) em quatro versões da base: principal, com os duplicados, sem as linhas com ausente e só idades válidas.
6. **Sensibilidade do alvo:** SRQ-20 ≥ 8.

**Regra:** os resultados são relatados como saírem, inclusive quando contrariam a nossa hipótese ou favorecem o artigo original.

## 6. Como relatar os achados sobre o artigo

- Usar "não relatado" e "não reproduzível com a informação publicada", nunca "errado".
- Contatar a autora correspondente antes da versão final (rascunho em `email_autoras.md`) e registrar a resposta, ou a falta dela.

## 7. Checkpoints com especialista (pendente: o grupo define a pessoa)

| # | Quando | O que mostrar |
|---|---|---|
| 1 | Agora | Este plano |
| 2 | Após a etapa 4 | Resultados |
| 3 | Rascunho do artigo | Texto completo |

## Registro de mudanças

- (vazio)
