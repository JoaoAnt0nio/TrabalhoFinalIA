# Trabalho 2 de Inteligência Artificial

- **Instituição** CEFET-MG — Campus Divinópolis (Engenharia de Computação)
- **Disciplina** G05IART0.02 — Inteligência Artificial (Prof. Tiago Alves de Oliveira)
- **Integrantes** Humberto e João Antônio
- [Relatório técnico em PDF](relatorio/relatorio.pdf)

---

## 1. Estrutura do Repositório

```text
IA/
├── README.md                                        # Documentação principal, resultados e análise crítica
├── requirements.txt                                 # Dependências Python do projeto
├── dados/
│   ├── README.md                                    # Origem, licença e dicionário de atributos da base
│   ├── brutos/
│   │   └── healthcare-dataset-stroke-data.csv       # Base original do Kaggle (5.110 amostras x 12 colunas)
│   └── processados/
│       ├── treino_processado.csv                    # Matriz de treino transformada (4.088 x 20 com alvo)
│       └── teste_processado.csv                     # Matriz de teste transformada (1.022 x 20 com alvo)
├── analise_exploratoria/
│   └── eda.ipynb                                    # Caderno Jupyter com a Análise Exploratória (EDA)
├── codigo/
│   ├── otimizacao/                                   # Mochila 0/1, AG, PSO binário, CLONALG e protocolo
│   └── supervisionado/
│       ├── preprocessamento.py                      # Divisão estratificada e ColumnTransformer (One-Hot + StandardScaler)
│       ├── avaliacao.py                             # Métricas macro, StratifiedKFold (5 folds) e gráficos
│       └── treinar_modelos.py                       # Busca de hiperparâmetros, avaliação final e exportação
├── relatorio/                                        # PDF e fonte do relatório técnico
├── tests/                                            # Validação da mochila e dos otimizadores
└── resultados/
    ├── figuras/                                     # Gráficos da EDA, Matrizes de Confusão, Curvas ROC e Árvore
    └── tabelas/                                     # Tabelas CSV com resultados de CV, Teste e Escalonamento
```

---

## 2. Escolha da Base e Justificativa (Seção 3.1)

- **Nome da Base:** *Stroke Prediction Dataset* (`healthcare-dataset-stroke-data.csv`)
- **Origem:** [Kaggle — Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Autoria: Federico Soriano)
- **Licença / Condições de Uso:** O curador indica uso educacional e informa que a fonte original é privada. A disponibilidade na plataforma não confirma permissão de redistribuição. Consulte [a ficha do Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) e [a investigação de proveniência](https://doi.org/10.1186/s12916-026-04981-y).
- **Tipo de Tarefa:** Classificação Supervisionada Binária (`stroke = 1` vs `stroke = 0`)
- **Dimensões:** 5.110 instâncias e 12 colunas (1 identificador `id`, 10 variáveis preditoras e 1 variável-alvo `stroke`)
- **Justificativa:** A base permite estudar didaticamente a classificação de registros de AVC. A combinação de atributos heterogêneos e desbalanceamento permite comparar escolhas de pré-processamento, classificadores individuais e *ensembles*. A origem da coleta limita a interpretação clínica dos resultados.
  1. **Mistura de tipos de dados:** atributos contínuos (`age`, `avg_glucose_level`, `bmi`), binários (`hypertension`, `heart_disease`, `ever_married`, `Residence_type`) e categóricos nominais com múltiplos estados (`gender`, `work_type`, `smoking_status`);
  2. **Presença de valores ausentes e categoria de informação faltante:** 201 valores `'N/A'` em `bmi` (3,93%) e 1.544 registros `'Unknown'` em `smoking_status` (30,22%);
  3. **Desbalanceamento severo de classes:** apenas 249 casos positivos de AVC (**4,87%**) contra 4.861 negativos (**95,13%**), motivando médias macro e a avaliação de configurações com `class_weight='balanced'`.

---

## 3. Análise Exploratória (EDA) e Decisões de Pré-processamento (Seções 3.2 e 3.3)

1. **Remoção de Atributos Irrelevantes e Verificação de Duplicatas:**
   - Não há registros duplicados nem IDs repetidos na base.
   - A coluna `id` foi descartada por ser apenas uma chave identificadora sem significado preditivo. Os valores extremos foram mantidos e a categoria `Other` foi preservada.
2. **Imputação de Valores Ausentes (`bmi`):**
   - A variável `bmi` apresenta 201 valores ausentes (`3,93%`). Para não descartar amostras (o que removeria 40 casos positivos de AVC, equivalentes a 16% da classe minoritária), aplicou-se **imputação pela mediana** (`SimpleImputer(strategy='median')`) dentro do `Pipeline`, calculada exclusivamente nos dados de treino de cada fold.
3. **Codificação de Variáveis Categóricas e Matriz One-Hot (`smoking_status`, `work_type`, `gender`):**
   - Atributos já codificados em `0/1` (`hypertension`, `heart_disease`) foram mantidos via `passthrough`.
   - Atributos categóricos de 2 estados (`ever_married`, `Residence_type`) foram convertidos em uma única coluna binária `0/1` (`OneHotEncoder(drop='if_binary')`).
   - Atributos categóricos nominais com 3 ou mais estados (`gender`, `work_type` e `smoking_status`) foram transformados em uma **matriz One-Hot Encoding** (`OneHotEncoder(handle_unknown='ignore')`), gerando uma coluna binária `0/1` para cada estado:
     - `smoking_status`: `smoking_status_Unknown`, `smoking_status_formerly smoked`, `smoking_status_never smoked`, `smoking_status_smokes` (mantendo `Unknown` como categoria explícita para preservar ~30% da base).
     - `work_type`: 5 colunas binárias (`Govt_job`, `Never_worked`, `Private`, `Self-employed`, `children`).
     - `gender`: 3 colunas binárias (`Female`, `Male`, `Other`).
4. **Escalonamento (`StandardScaler`) e Prevenção de *Data Leakage*:**
   - Os atributos numéricos (`age`, `avg_glucose_level`, `bmi`) são padronizados com média 0 e desvio-padrão 1 dentro do `ColumnTransformer`.
   - A divisão treino/teste (80% = 4.088 amostras de treino; 20% = 1.022 amostras de teste) foi feita de maneira **estratificada** (`random_state=42`) antes de qualquer transformação, e a seleção de hiperparâmetros utilizou `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` apenas no treino.

---

## 4. Modelos Obrigatórios e Resultados Experimentais (Seções 3.4 e 3.5)

### 4.1. Comparação dos Melhores Modelos (Validação Cruzada 5-Fold vs Conjunto de Teste)

| Modelo | Melhor Configuração (Selecionada via CV) | CV F1-Macro (Média ± DP) | CV Recall-Macro (Média ± DP) | CV ROC-AUC (Média ± DP) | Teste Acurácia | Teste Precisão Macro | Teste Recall Macro | Teste F1 Macro | Teste ROC-AUC | Matriz Teste (TP / FN / FP / TN) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Árvore de Decisão** | `max_depth=10, entropy, balanced` | 0,5431 ± 0,0290 | 0,6629 ± 0,0522 | 0,6739 ± 0,0567 | 0,7975 | 0,5402 | 0,6374 | 0,5331 | 0,6501 | 23 / 27 / 180 / 792 |
| **KNN** | `k=3, weights=distance` | 0,5136 ± 0,0099 | 0,5122 ± 0,0065 | 0,5784 ± 0,0106 | 0,9325 | 0,4993 | 0,4997 | 0,4966 | 0,5402 | 1 / 49 / 20 / 952 |
| **SVM** | `kernel=rbf, C=5.0, balanced` | 0,5365 ± 0,0073 | 0,6342 ± 0,0205 | 0,7637 ± 0,0203 | 0,7984 | 0,5405 | 0,6379 | 0,5338 | 0,7570 | 23 / 27 / 179 / 793 |
| **Random Forest** | `n_estimators=100, max_depth=8, balanced` | **0,5697 ± 0,0108** | **0,7233 ± 0,0283** | 0,8258 ± 0,0110 | 0,8023 | 0,5651 | **0,7348** | **0,5663** | 0,8150 | **33 / 17 / 185 / 787** |
| **AdaBoost** | `n_estimators=200, lr=1.0, base=depth2` | 0,5162 ± 0,0101 | 0,5145 ± 0,0055 | **0,8350 ± 0,0151** | **0,9501** | **0,6426** | 0,5090 | 0,5061 | **0,8282** | 1 / 49 / 2 / 970 |

*(As 25 configurações avaliadas na validação cruzada encontram-se em `resultados/tabelas/validacao_cruzada_todas_configuracoes.csv`)*

### 4.2. Explicação Teórica e Experimental dos Modelos (Seção 3.4)
- **Árvore de Decisão:** A inspeção das regras geradas (`resultados/tabelas/regras_arvore_decisao.txt` e `resultados/figuras/arvore_decisao_regras.png`) mostra que o nó raiz divide os pacientes pela idade padronizada (`age <= 0.18`, correspondente a ~47 anos), seguido por divisões em `avg_glucose_level`, `bmi` e `heart_disease`. Árvores rasas (`max_depth=3`) alcançam alto ROC-AUC em CV (`0,8093`), enquanto árvores mais profundas (`max_depth=10`) melhoram o F1-Macro ao reduzir falsos positivos.
- **Random Forest (Agregação e Aleatoriedade em *Bagging*):** Constrói múltiplas árvores independentes treinadas sobre amostras *bootstrap* (com reposição) do conjunto de treino e seleciona um subconjunto aleatório de atributos em cada divisão de nó. A predição final é obtida pela média das probabilidades (agregação), o que descorrelaciona as árvores e reduz a variância sem aumentar o viés. A importância de atributos (`resultados/tabelas/importancia_atributos_random_forest.csv`) revela que `age` (50,4%), `avg_glucose_level` (13,1%) e `bmi` (11,5%) são os fatores mais determinantes.
- **AdaBoost (Treinamento Sequencial e Ponderação de Exemplos):** Diferente do *bagging* paralelo da Random Forest, o AdaBoost treina classificadores fracos (árvores rasas de profundidade 1 ou 2) **sequencialmente**. A cada iteração, os pesos amostrais dos pacientes classificados incorretamente são aumentados e os dos corretos são reduzidos, forçando o próximo estimador a focar nos casos mais difíceis; na inferência, os classificadores votam ponderados por sua acurácia ($\alpha_t$).

---

## 5. Discussão Crítica Obrigatória (Seção 3.5)

### (a) Qual modelo apresentou melhor desempenho e segundo qual métrica?
- **Segundo o F1 Macro e a Revocação Macro (métricas mais adequadas para triagem clínica desbalanceada):** O melhor modelo foi a **Random Forest (`n_estimators=100, max_depth=8, class_weight='balanced'`)**, alcançando no conjunto de teste **F1 Macro = 0,5663**, **Revocação Macro = 0,7348** e **ROC-AUC = 0,8150**. Ela identificou corretamente **33 dos 50 casos reais de AVC** no conjunto de teste (sensibilidade de 66,0% na classe positiva), enquanto modelos sem ponderação de classe como KNN e AdaBoost detectaram apenas 1 caso (2,0% de sensibilidade).
- **Segundo o ROC-AUC e a Acurácia global:** O **AdaBoost** obteve o maior **ROC-AUC no teste (0,8282)** e a maior **acurácia entre os cinco modelos (95,01%)**, com 49 falsos negativos. A regra de prever sempre a classe sem AVC obtém 95,11% de acurácia nesse teste, o que ilustra o limite da acurácia isolada.

### (b) Random Forest e AdaBoost superaram a árvore de decisão individual?
- **Sim, sob aspectos distintos e complementares:**
  - A **Random Forest** superou a Árvore de Decisão individual em **todas as métricas** no conjunto de teste: F1 Macro subiu de `0,5331` para `0,5663`, Revocação Macro subiu de `0,6374` para `0,7348`, e ROC-AUC saltou de `0,6501` para `0,8150` (+16,5 pontos percentuais). Isso ocorre porque o *bagging* de 100 árvores combinado à amostragem aleatória de atributos reduz drasticamente a variância e o *overfitting* da árvore individual.
  - O **AdaBoost** superou a árvore individual em **capacidade discriminativa global (ROC-AUC = 0,8282 contra 0,6501)** e precisão macro (`0,6426` contra `0,5402`), graças ao treinamento sequencial que reduz o viés ao focar nos exemplos difíceis, embora seu limiar padrão de decisão não seja calibrado para maximizar a revocação da classe minoritária sem ajuste de *threshold*.

### (c) Como as decisões de pré-processamento influenciaram KNN e SVM?
- **Codificação One-Hot Encoding:** Ao transformar `smoking_status`, `work_type` e `gender` em matrizes binárias ortogonais (`0/1`), evitou-se introduzir distâncias euclidianas artificiais que ocorreriam caso fossem usados inteiros arbitrários (`0, 1, 2, 3`).
- **Impacto do Escalonamento (`StandardScaler`):** Conforme documentado em `resultados/tabelas/impacto_escalonamento_knn_svm.csv`, sem escalonamento a variável `avg_glucose_level` (escala 55 a 271) e `age` (0 a 82) dominam completamente o produto interno e a distância euclidiana sobre as colunas One-Hot (`0` ou `1`):
  - No **SVM (`kernel=rbf, C=5.0, balanced`)**, o `StandardScaler` elevou o F1 Macro de validação cruzada de `0,5123` para `0,5365` e a acurácia de `69,55%` para `80,72%`. A ROC-AUC caiu de `0,8369` para `0,7637` e a revocação macro caiu de `0,7685` para `0,6342`.
  - No **KNN** com pesos uniformes, o escalonamento reduziu o F1 Macro de `0,5247` para `0,5052` com `k=3` e de `0,5070` para `0,4916` com `k=5`. O KNN selecionado na grade comum usa `k=3`, pesos por distância e escalonamento. Seu F1 Macro final foi `0,4966`.

### (d) Quais limitações dos dados e da metodologia permanecem?
1. **Desbalanceamento extremo (4,87% de positivos):** Mesmo com `class_weight='balanced'`, aumentar a revocação da classe positiva implica aumento de falsos positivos (baixa precisão na classe positiva, ~15% na Random Forest), pois muitos pacientes idosos com hipertensão/glicose alta na base ainda não sofreram AVC.
2. **Alta proporção de `Unknown` em `smoking_status` (30,22%) e valores ausentes em `bmi`:** A ausência de histórico clínico completo limita o ganho informativo desses atributos (a idade sozinha concentra ~50,4% da importância na Random Forest).
3. **Regra de decisão padrão:** AdaBoost usa as previsões padrão do classificador e SVM calcula ROC-AUC com o escore de decisão. A seleção de limiar em validação cruzada é uma extensão possível, assim como validar o modelo em dados com proveniência documentada.

---

## 6. Como Reproduzir os Experimentos

Na raiz do projeto, com Python 3.12 e o arquivo original do Kaggle em `dados/brutos/healthcare-dataset-stroke-data.csv`, use os comandos abaixo. Os cinco modelos foram selecionados pela média de F1 macro de cinco folds, acrescida de `0,0001 × ROC-AUC média` para desempate aproximado. O teste final só foi usado após a seleção.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 2. Executar o pré-processamento e salvar matrizes processadas em dados/processados/
python -m codigo.supervisionado.preprocessamento

# 3. Recriar tabelas de EDA, validação cruzada, teste e gráficos dos modelos
python -m codigo.supervisionado.treinar_modelos
```

Os gráficos exploratórios saem do caderno `analise_exploratoria/eda.ipynb`, executado a partir da raiz ou da pasta `analise_exploratoria/`. Instale `jupyter` no ambiente se precisar executá-lo.

## 7. Parte 2 — Proposta técnica de otimização

**Tema 2 do Apêndice A:** Problema da Mochila (0/1 ou fracionária) com múltiplos tipos de itens e limite de peso/volume. Foi adotada a variante 0/1. Cada posição `x[i]` vale 0 ou 1 e indica se a unidade do item `i` foi selecionada. O objetivo é maximizar `Σ valor[i] × x[i]` sujeito a `Σ peso[i] × x[i] ≤ P` e `Σ volume[i] × x[i] ≤ V`. Peso e volume são inteiros em unidades de 100 g e 100 mL. O valor é medido em pontos de utilidade.

As três instâncias são `controlada` (5 itens, limites `P=6` e `V=6`) e dois catálogos sintéticos de kits de expedição com 30 e 70 itens. Os catálogos combinam categorias com faixas próprias de peso, volume e utilidade, com sementes `20260230` e `20260270`. Os limites dos catálogos são 30% do total de cada recurso, arredondados para baixo. A instância de 5 itens tem ótimo conhecido de 12 pontos. Programação dinâmica fornece o ótimo exato nos três casos, como referência externa aos métodos.

Os três algoritmos usam o mesmo vetor, reparo determinístico e avaliador. O avaliador retorna valor, peso, volume, excessos por recurso e viabilidade. O reparo remove itens de menor densidade de valor por peso e volume normalizados até atender ambos os limites. O fitness dos candidatos avaliados é o valor original dos itens mantidos.

| Método | Operadores e parâmetros fixos |
| --- | --- |
| AG | Torneio de 3, cruzamento uniforme com probabilidade 0,90, mutação de cada bit com probabilidade `1/n` e elitismo de 1 indivíduo. |
| PSO binário | Inércia 0,70, coeficientes cognitivo e social de 1,50, velocidades iniciais em `[-1, 1]` e limite `[-4, 4]`. A sigmoide da velocidade fornece a probabilidade de amostrar cada bit. A posição amostrada é reparada antes da avaliação e atualização das memórias. |
| CLONALG | Seleciona os 10 anticorpos de maior afinidade, cria `max(1, round(8/rank))` clones de cada um e inverte bits por hipermutação. A taxa diminui com a afinidade, entre `1/n` e `max(0,20; 1/n)`. A população mantém os mais aptos e recebe quatro imigrantes por ciclo. |

População inicial de 40 candidatos com bits amostrados de Bernoulli(0,5). São 10 execuções por método e instância, com sementes `3100` a `3109` e orçamento de 3.000 avaliações por execução, incluindo população inicial e todos os candidatos novos. O protocolo registra o melhor valor ao fim de cada avaliação. O relógio inclui a busca e o reparo. A referência exata é calculada fora do orçamento e dos tempos medidos.

## 8. Reprodução da Parte 2 e do relatório

Com o mesmo ambiente virtual ativo, execute na raiz do projeto:

```bash
python -m unittest discover -s tests -v
python -m codigo.otimizacao.experimento
python relatorio/gerar_relatorio.py
```

A Parte 2 gera `resultados/figuras/mochila_convergencia.png` e os seguintes arquivos em `resultados/tabelas/`:

- `mochila_protocolo.json` registra parâmetros, capacidades, sementes e ambiente.
- `mochila_itens.csv` indica a ordem dos bits e os atributos dos itens.
- `mochila_referencia_exata.csv` contém os ótimos e vetores da programação dinâmica.
- `mochila_execucoes.csv` contém 90 resultados individuais, incluindo a melhor seleção, tempo, viabilidade, avaliações e diferença para o ótimo.
- `mochila_resumo.csv` compara melhor valor, média, desvio-padrão amostral, tempo, viabilidade, candidatos inviáveis antes do reparo e frequência de acerto do ótimo.
- `mochila_convergencia.csv.gz` contém o melhor valor acumulado em cada avaliação de cada execução. Os tempos variam entre máquinas e execuções.
