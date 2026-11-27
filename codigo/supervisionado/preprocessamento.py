"""
Módulo de Pré-processamento (Passo 3 - Parte 1).

Responsável por:
1. Carregar a base Stroke Prediction Dataset e tratar inconsistências iniciais.
2. Separar treino e teste de forma estratificada ANTES de qualquer transformação
   que aprenda dos dados (evitando data leakage).
3. Construir o ColumnTransformer com:
   - Imputação (mediana) + Escalonamento (StandardScaler) nas variáveis numéricas;
   - Codificação binária (0/1) nas variáveis categóricas binárias ('ever_married', 'Residence_type');
   - One-Hot Encoding (matriz de estados 0/1) nas variáveis categóricas com múltiplos
     estados ('gender', 'work_type', 'smoking_status'), mantendo 'Unknown' como categoria própria;
   - Manutenção ('passthrough') das variáveis que já são binárias 0/1 ('hypertension', 'heart_disease').
"""

from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Definição explícita dos grupos de atributos da base
NUMERIC_FEATURES: List[str] = ["age", "avg_glucose_level", "bmi"]
BINARY_PASSTHROUGH_FEATURES: List[str] = ["hypertension", "heart_disease"]
BINARY_CATEGORICAL_FEATURES: List[str] = ["ever_married", "Residence_type"]
MULTICLASS_ONEHOT_FEATURES: List[str] = ["gender", "work_type", "smoking_status"]
TARGET_COL: str = "stroke"
DROP_COLS: List[str] = ["id"]


def resolve_dataset_path(filepath: Optional[str] = None) -> Path:
    """Localiza o arquivo CSV da base tanto em dados/brutos/ quanto na raiz do projeto."""
    if filepath is not None:
        p = Path(filepath)
        if p.exists():
            return p

    project_root = Path(__file__).resolve().parents[2]
    candidates = [
        project_root / "dados" / "brutos" / "healthcare-dataset-stroke-data.csv",
        project_root / "healthcare-dataset-stroke-data.csv",
        Path("dados/brutos/healthcare-dataset-stroke-data.csv"),
        Path("healthcare-dataset-stroke-data.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Arquivo 'healthcare-dataset-stroke-data.csv' não encontrado em dados/brutos/ ou na raiz."
    )


def load_raw_dataset(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Carrega o dataset bruto e converte 'bmi' para numérico (transformando 'N/A' em NaN).
    Não realiza imputação aqui para evitar vazamento de dados (data leakage).
    """
    csv_path = resolve_dataset_path(filepath)
    df = pd.read_csv(csv_path)
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    return df


def load_and_split_data(
    filepath: Optional[str] = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Carrega a base, remove a coluna 'id' e realiza a divisão estratificada em treino e teste.

    Retorna
    -------
    X_train, X_test, y_train, y_test
    """
    df = load_raw_dataset(filepath)

    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df_clean = df.drop(columns=cols_to_drop)

    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """
    Constrói o ColumnTransformer de pré-processamento para uso dentro de um Pipeline.

    Estrutura da transformação:
    1. 'num': Imputação pela mediana ('bmi' possui valores ausentes) + StandardScaler
       para ['age', 'avg_glucose_level', 'bmi'].
    2. 'bin_num': Mantém ['hypertension', 'heart_disease'] que já são binários (0 e 1).
    3. 'bin_cat': OneHotEncoder(drop='if_binary') para ['ever_married', 'Residence_type'],
       convertendo cada uma em uma única coluna binária (0 ou 1).
    4. 'onehot_cat': OneHotEncoder(handle_unknown='ignore') para ['gender', 'work_type', 'smoking_status'],
       criando a matriz One-Hot com uma coluna binária (0 ou 1) para cada estado/categoria.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    binary_categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot_binary",
                OneHotEncoder(drop="if_binary", sparse_output=False),
            )
        ]
    )

    multiclass_onehot_pipeline = Pipeline(
        steps=[
            (
                "onehot_matrix",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin_num", "passthrough", BINARY_PASSTHROUGH_FEATURES),
            ("bin_cat", binary_categorical_pipeline, BINARY_CATEGORICAL_FEATURES),
            ("onehot_cat", multiclass_onehot_pipeline, MULTICLASS_ONEHOT_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_transformed_dataframe(
    preprocessor: ColumnTransformer, X: pd.DataFrame
) -> pd.DataFrame:
    """
    Aplica um preprocessor JÁ AJUSTADO (fitted) a um DataFrame X e devolve um
    DataFrame pandas com os nomes das colunas resultantes (incluindo a matriz One-Hot).
    """
    X_arr = preprocessor.transform(X)
    feature_names = list(preprocessor.get_feature_names_out())
    return pd.DataFrame(X_arr, columns=feature_names, index=X.index)


if __name__ == "__main__":
    # Teste rápido de sanidade do módulo de pré-processamento
    X_train, X_test, y_train, y_test = load_and_split_data()
    preprocessor = build_preprocessor(scale_numeric=True)
    preprocessor.fit(X_train)

    X_train_df = get_transformed_dataframe(preprocessor, X_train)
    X_test_df = get_transformed_dataframe(preprocessor, X_test)

    print("=== Resumo do Pré-processamento ===")
    print(f"Treino original: {X_train.shape} -> Treino transformado: {X_train_df.shape}")
    print(f"Teste original:  {X_test.shape} -> Teste transformado:  {X_test_df.shape}")
    print(f"Proporção positiva (stroke=1) no treino: {y_train.mean():.4%}")
    print(f"Proporção positiva (stroke=1) no teste:  {y_test.mean():.4%}")
    print("\nColunas geradas após One-Hot Encoding e Escalonamento:")
    for i, col in enumerate(X_train_df.columns, 1):
        print(f"  {i:02d}. {col}")
