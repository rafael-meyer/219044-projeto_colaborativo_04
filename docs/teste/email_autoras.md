# Rascunho de e-mail às autoras (não enviado)

Versão unificada: junta o rascunho anterior com o "Relatório de Tratamento e Saneamento de Dados" do grupo, com os números conferidos na base bruta (`data/raw/banco_de_dados_20250720.csv`, 319 registros).

**Para:** as_oliveira@live.com (autora correspondente, conforme o artigo)
**Assunto:** Dúvidas sobre o conjunto de dados "Redes sociais e serviços de streaming" (SciELO Data, DOI 10.48331/SCIELODATA.F7C0LM)

Prezada Dra. Oliveira,

Somos estudantes da disciplina Introdução à Ciência de Dados do Programa de Pós-Graduação em Modelagem Computacional da UFJF. Num trabalho de disciplina sobre previsão com aprendizado de máquina, estamos usando o conjunto de dados do artigo "Redes sociais e serviços de streaming: um estudo transversal sobre fatores associados à saúde mental" (Rev Gaúcha Enferm. 2025;46:e20240115). Agradecemos por terem disponibilizado os dados abertamente.

Ao preparar a base, surgiram algumas dúvidas que gostaríamos de confirmar com a senhora.

**Sobre a seleção da amostra**

1. **Respostas repetidas:** 16 registros são idênticos a outros em todas as respostas, exceto o horário de envio. Eles foram tratados como envios repetidos da mesma pessoa e retirados da análise?
2. **Idade mínima:** um registro (NumID 92) tem 17,4 anos na data da coleta. Ele entrou na análise?
3. **Ano de nascimento:** alguns registros informam nascimento em 2019 ou 2020, o que parece ser o ano da coleta digitado por engano. Como esses casos foram tratados?
4. **Valores extremos:** há respostas acima de 24 horas por dia de streaming e uma de 3.000 minutos por dia em redes sociais. Esses valores foram excluídos, corrigidos ou mantidos?

**Sobre o significado de algumas perguntas**

5. **Horas de estudo/trabalho (Horasdia7):** a pergunta pedia horas por dia ou por semana? A mediana é 30 e o máximo 120, o que sugere uma carga semanal, mas parte dos respondentes informa valores baixos (1 a 12), que poderiam ser diários.
6. **Episódios em sequência (Episodio25):** há respondentes com horas de streaming e 0 episódios em sequência. Responder 0 inclui quem assiste a filmes ou conteúdos avulsos?
7. **Perguntas-filtro:** para quem respondeu que não estuda nem trabalha, ou que usa streaming 0 dias por semana, as perguntas seguintes (carga horária, episódios, gêneros) deveriam ser lidas como não aplicáveis?

**Sobre os resultados publicados**

8. **Ponto de corte do SRQ-20:** qual corte foi usado para classificar o transtorno mental comum? Com os dados públicos (319 registros), encontramos 173 casos com ≥ 7 e 143 com ≥ 8, e o artigo relata 158.
9. **Tabela 2, variável de uso de rede social:** a variável aparece como "Uso do ƒ®". Trata-se do uso do Twitter? A razão de chances publicada (1,2945) e o intervalo do beta parecem não corresponder ao beta (0,7731), que daria cerca de 2,17, valor citado no texto.

Nosso objetivo é descrever corretamente a base no trabalho e dar o devido crédito ao estudo. Qualquer esclarecimento será muito útil.

Atenciosamente,
Igor Lima, Luciana Fernandes e Rafael Meyer
Programa de Pós-Graduação em Modelagem Computacional — UFJF
