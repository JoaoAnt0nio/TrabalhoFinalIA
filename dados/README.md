# Base de Dados — Stroke Prediction Dataset

## 1. Identificação e Origem
- **Nome da Base:** Stroke Prediction Dataset (`healthcare-dataset-stroke-data.csv`)
- **Origem:** [Kaggle - Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- **Autoria/Curadoria:** Federico Soriano (`fedesoriano`)
- **Licença / Condições de Uso:** O curador indica uso educacional e relata que a origem da coleta é privada. A disponibilidade no Kaggle não confirma permissão de redistribuição. Consulte [a ficha da base](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) e [a investigação de proveniência](https://doi.org/10.1186/s12916-026-04981-y).
- **Tipo de Tarefa:** Classificação Supervisionada Binária.

## 2. Descrição do Domínio e Variável-Alvo
A base reúne atributos clínicos, demográficos e comportamentais e um marcador binário de AVC. Como a coleta original não é documentada, os experimentos têm finalidade didática.

- **Número de Instâncias:** 5.110 pacientes
- **Número de Atributos:** 12 colunas no total (1 identificador `id`, 10 atributos preditores e 1 variável-alvo `stroke`)
- **Variável-Alvo (`stroke`):**
  - `1`: O paciente teve um AVC (249 registros — **4,87%**)
  - `0`: O paciente não teve um AVC (4.861 registros — **95,13%**)
  - **Desbalanceamento:** Forte desbalanceamento de classes (~19,5:1 entre a classe negativa e a positiva).

## 3. Dicionário de Atributos
| Atributo | Tipo Original | Papel / Tratamento no Pré-processamento | Descrição |
| :--- | :--- | :--- | :--- |
| `id` | Inteiro | Descartado | Identificador único do paciente (sem valor preditivo). |
| `gender` | Categórico (3 estados) | **One-Hot Encoding** | Gênero do paciente: `"Male"`, `"Female"` ou `"Other"`. |
| `age` | Numérico contínuo | Imputação + `StandardScaler` | Idade do paciente (em anos). |
| `hypertension` | Binário (`0`/`1`) | Mantido (`passthrough`) | `0` se não possui hipertensão, `1` se possui. |
| `heart_disease` | Binário (`0`/`1`) | Mantido (`passthrough`) | `0` se não possui cardiopatia, `1` se possui. |
| `ever_married` | Categórico binário (`Yes`/`No`) | Binário `0`/`1` (`OneHotEncoder(drop='if_binary')`) | Indica se o paciente já foi casado. |
| `work_type` | Categórico (5 estados) | **One-Hot Encoding** | Tipo de ocupação: `"children"`, `"Govt_job"`, `"Never_worked"`, `"Private"` ou `"Self-employed"`. |
| `Residence_type` | Categórico binário (`Urban`/`Rural`) | Binário `0`/`1` (`OneHotEncoder(drop='if_binary')`) | Tipo de residência do paciente. |
| `avg_glucose_level` | Numérico contínuo | Imputação + `StandardScaler` | Nível médio de glicose no sangue. |
| `bmi` | Numérico contínuo | Imputação (mediana) + `StandardScaler` | Índice de Massa Corporal (possui 201 valores ausentes `'N/A'`). |
| `smoking_status` | Categórico (4 estados) | **One-Hot Encoding** | Histórico de tabagismo: `"formerly smoked"`, `"never smoked"`, `"smokes"` ou `"Unknown"`. |
| `stroke` | Binário (`0`/`1`) | **Variável-Alvo ($y$)** | `1` se o paciente sofreu AVC, `0` caso contrário. |

## 4. Download para reprodução local

Abra a ficha no Kaggle, baixe o CSV e coloque `healthcare-dataset-stroke-data.csv` em `dados/brutos/`. O comando `python -m codigo.supervisionado.preprocessamento` recria localmente as matrizes em `dados/processados/`. Essas matrizes contêm registros individuais derivados do original.

Confirme os direitos de redistribuição dos CSVs originais e derivados antes de publicar uma versão que inclua esses arquivos.
