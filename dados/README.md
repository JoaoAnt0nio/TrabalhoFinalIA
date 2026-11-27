# Base de Dados — Stroke Prediction Dataset

## 1. Identificação e Origem
- **Nome da Base:** Stroke Prediction Dataset (`healthcare-dataset-stroke-data.csv`)
- **Origem:** [Kaggle - Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- **Autoria/Curadoria:** Federico Soriano (`fedesoriano`)
- **Licença / Condições de Uso:** Uso educacional e acadêmico (Data files © Original Authors; disponibilizado publicamente no Kaggle para fins de pesquisa e ensino de Aprendizado de Máquina).
- **Tipo de Tarefa:** Classificação Supervisionada Binária.

## 2. Descrição do Domínio e Variável-Alvo
Segundo a Organização Mundial da Saúde (OMS), o Acidente Vascular Cerebral (AVC / *stroke*) é a segunda principal causa de morte no mundo, responsável por aproximadamente 11% do total de óbitos. Esta base reúne informações clínicas, demográficas e comportamentais de pacientes para predizer a probabilidade de ocorrência de um AVC.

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
