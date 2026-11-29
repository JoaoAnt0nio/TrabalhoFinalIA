"""
Módulo de Pré-processamento (Passo 3 - Parte 1).

Responsável por:
1. Carregar a base Stroke Prediction Dataset e tratar inconsistências iniciais.
2. Separar treino e teste de forma estratificada ANTES de qualquer transformação
   que aprenda dos dados (evitando vazamento de dados / data leakage).
3. Construir o ColumnTransformer com:
   - Imputação (mediana) + Escalonamento opcional (StandardScaler) nas variáveis numéricas;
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
ATRIBUTOS_NUMERICOS: List[str] = ["age", "avg_glucose_level", "bmi"]
ATRIBUTOS_BINARIOS_ORIGINAIS: List[str] = ["hypertension", "heart_disease"]
ATRIBUTOS_CATEGORICOS_BINARIOS: List[str] = ["ever_married", "Residence_type"]
ATRIBUTOS_ONEHOT_MULTICLASSE: List[str] = ["gender", "work_type", "smoking_status"]
COLUNA_ALVO: str = "stroke"
COLUNAS_REMOVER: List[str] = ["id"]


def localizar_caminho_base(caminho_arquivo: Optional[str] = None) -> Path:
    """Localiza o arquivo CSV da base tanto em dados/brutos/ quanto na raiz do projeto."""
    if caminho_arquivo is not None:
        caminho = Path(caminho_arquivo)
        if caminho.exists():
            return caminho

    raiz_projeto = Path(__file__).resolve().parents[2]
    caminhos_candidatos = [
        raiz_projeto / "dados" / "brutos" / "healthcare-dataset-stroke-data.csv",
        raiz_projeto / "healthcare-dataset-stroke-data.csv",
        Path("dados/brutos/healthcare-dataset-stroke-data.csv"),
        Path("healthcare-dataset-stroke-data.csv"),
    ]
    for candidato in caminhos_candidatos:
        if candidato.exists():
            return candidato

    raise FileNotFoundError(
        "Arquivo 'healthcare-dataset-stroke-data.csv' não encontrado em dados/brutos/ ou na raiz."
    )


def carregar_dados_brutos(caminho_arquivo: Optional[str] = None) -> pd.DataFrame:
    """
    Carrega o conjunto de dados bruto e converte 'bmi' para numérico (transformando 'N/A' em NaN).
    Não realiza imputação aqui para evitar vazamento de dados (data leakage).
    """
    caminho_csv = localizar_caminho_base(caminho_arquivo)
    dados = pd.read_csv(caminho_csv)
    dados["bmi"] = pd.to_numeric(dados["bmi"], errors="coerce")
    return dados


def carregar_e_dividir_dados(
    caminho_arquivo: Optional[str] = None,
    proporcao_teste: float = 0.20,
    semente_aleatoria: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Carrega a base, remove a coluna 'id' e realiza a divisão estratificada em treino e teste.

    Retorna
    -------
    atributos_treino, atributos_teste, alvo_treino, alvo_teste
    """
    dados = carregar_dados_brutos(caminho_arquivo)

    colunas_para_remover = [
        coluna for coluna in COLUNAS_REMOVER if coluna in dados.columns
    ]
    dados_limpos = dados.drop(columns=colunas_para_remover)

    atributos = dados_limpos.drop(columns=[COLUNA_ALVO])
    alvo = dados_limpos[COLUNA_ALVO].astype(int)

    atributos_treino, atributos_teste, alvo_treino, alvo_teste = train_test_split(
        atributos,
        alvo,
        test_size=proporcao_teste,
        stratify=alvo,
        random_state=semente_aleatoria,
    )
    return atributos_treino, atributos_teste, alvo_treino, alvo_teste


def construir_preprocessador(escalonar_numericos: bool = True) -> ColumnTransformer:
    """
    Constrói o ColumnTransformer de pré-processamento para uso dentro de um Pipeline.

    Estrutura da transformação:
    1. 'numericos': Imputação pela mediana ('bmi' possui valores ausentes) + StandardScaler
       para ['age', 'avg_glucose_level', 'bmi'].
    2. 'binarios_originais': Mantém ['hypertension', 'heart_disease'] que já são binários (0 e 1).
    3. 'categoricos_binarios': OneHotEncoder(drop='if_binary') para ['ever_married', 'Residence_type'],
       convertendo cada uma em uma única coluna binária (0 ou 1).
    4. 'onehot_multiclasse': OneHotEncoder(handle_unknown='ignore') para ['gender', 'work_type', 'smoking_status'],
       criando a matriz One-Hot com uma coluna binária (0 ou 1) para cada estado/categoria.
    """
    etapas_numericas = [("imputador", SimpleImputer(strategy="median"))]
    if escalonar_numericos:
        etapas_numericas.append(("escalonador", StandardScaler()))
    pipeline_numerico = Pipeline(steps=etapas_numericas)

    pipeline_categorico_binario = Pipeline(
        steps=[
            (
                "codificador_binario",
                OneHotEncoder(drop="if_binary", sparse_output=False),
            )
        ]
    )

    pipeline_onehot_multiclasse = Pipeline(
        steps=[
            (
                "codificador_onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    preprocessador = ColumnTransformer(
        transformers=[
            ("numericos", pipeline_numerico, ATRIBUTOS_NUMERICOS),
            ("binarios_originais", "passthrough", ATRIBUTOS_BINARIOS_ORIGINAIS),
            (
                "categoricos_binarios",
                pipeline_categorico_binario,
                ATRIBUTOS_CATEGORICOS_BINARIOS,
            ),
            (
                "onehot_multiclasse",
                pipeline_onehot_multiclasse,
                ATRIBUTOS_ONEHOT_MULTICLASSE,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessador


def obter_dataframe_transformado(
    preprocessador: ColumnTransformer, atributos: pd.DataFrame
) -> pd.DataFrame:
    """
    Aplica um preprocessador JÁ AJUSTADO (fitted) a um DataFrame de atributos e devolve
    um DataFrame pandas com os nomes das colunas resultantes (incluindo a matriz One-Hot).
    """
    matriz_transformada = preprocessador.transform(atributos)
    nomes_atributos = list(preprocessador.get_feature_names_out())
    return pd.DataFrame(
        matriz_transformada, columns=nomes_atributos, index=atributos.index
    )


def salvar_dados_processados(
    atributos_treino: pd.DataFrame,
    atributos_teste: pd.DataFrame,
    alvo_treino: pd.Series,
    alvo_teste: pd.Series,
    diretorio_saida: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Ajusta o pré-processador APENAS no conjunto de treino e salva as matrizes
    transformadas de treino e teste em 'dados/processados/' para inspeção.
    """
    if diretorio_saida is None:
        raiz_projeto = Path(__file__).resolve().parents[2]
        diretorio_saida = raiz_projeto / "dados" / "processados"
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    preprocessador = construir_preprocessador(escalonar_numericos=True)
    preprocessador.fit(atributos_treino)

    dados_treino_processados = obter_dataframe_transformado(
        preprocessador, atributos_treino
    )
    dados_treino_processados[COLUNA_ALVO] = alvo_treino.values

    dados_teste_processados = obter_dataframe_transformado(
        preprocessador, atributos_teste
    )
    dados_teste_processados[COLUNA_ALVO] = alvo_teste.values

    caminho_treino = diretorio_saida / "treino_processado.csv"
    caminho_teste = diretorio_saida / "teste_processado.csv"
    dados_treino_processados.to_csv(caminho_treino, index=False)
    dados_teste_processados.to_csv(caminho_teste, index=False)
    return caminho_treino, caminho_teste


if __name__ == "__main__":
    atributos_treino, atributos_teste, alvo_treino, alvo_teste = (
        carregar_e_dividir_dados()
    )
    preprocessador = construir_preprocessador(escalonar_numericos=True)
    preprocessador.fit(atributos_treino)

    tabela_treino_transformada = obter_dataframe_transformado(
        preprocessador, atributos_treino
    )
    tabela_teste_transformada = obter_dataframe_transformado(
        preprocessador, atributos_teste
    )
    caminho_tr, caminho_te = salvar_dados_processados(
        atributos_treino, atributos_teste, alvo_treino, alvo_teste
    )

    print("=== Resumo do Pré-processamento ===")
    print(
        f"Treino original: {atributos_treino.shape} -> Treino transformado: {tabela_treino_transformada.shape}"
    )
    print(
        f"Teste original:  {atributos_teste.shape} -> Teste transformado:  {tabela_teste_transformada.shape}"
    )
    print(f"Proporção positiva (stroke=1) no treino: {alvo_treino.mean():.4%}")
    print(f"Proporção positiva (stroke=1) no teste:  {alvo_teste.mean():.4%}")
    print(f"Arquivos processados salvos em: {caminho_tr.parent}")
    print("\nColunas geradas após One-Hot Encoding e Escalonamento:")
    for indice, nome_coluna in enumerate(tabela_treino_transformada.columns, 1):
        print(f"  {indice:02d}. {nome_coluna}")
