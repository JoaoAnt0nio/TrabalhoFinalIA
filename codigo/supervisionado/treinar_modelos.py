"""
Módulo Principal de Treinamento, Busca de Hiperparâmetros e Experimentos (Parte 1).

Executa o protocolo experimental completo exigido nas Seções 3.2, 3.3, 3.4 e 3.5:
1. Gera tabelas e figuras da Análise Exploratória de Dados (EDA);
2. Salva os conjuntos pré-processados (com One-Hot Encoding e StandardScaler) em 'dados/processados/';
3. Investiga múltiplas configurações de hiperparâmetros para os 5 modelos obrigatórios
   usando Validação Cruzada Estratificada de 5 folds APENAS no conjunto de treino:
   - Árvore de Decisão (DecisionTreeClassifier): profundidade, critério e balanceamento;
   - KNN (KNeighborsClassifier): múltiplos valores de k e ponderação por distância;
   - SVM (SVC): kernels (linear, rbf, poly), parâmetro C e balanceamento;
   - Random Forest (RandomForestClassifier): número de árvores e profundidade máxima;
   - AdaBoost (AdaBoostClassifier): número de estimadores, taxa de aprendizado e estimador base;
4. Executa experimento específico comparando KNN e SVM COM vs SEM escalonamento (StandardScaler);
5. Seleciona a melhor configuração de cada família pelo F1-Macro na validação cruzada
   e realiza a avaliação final no conjunto de teste reservado (20%);
6. Exporta visualizações da Árvore de Decisão (regras), importância de atributos da Random Forest,
   Matrizes de Confusão, Curvas ROC e tabelas CSV em 'resultados/'.
"""

from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

from codigo.supervisionado.preprocessamento import (
    carregar_dados_brutos,
    carregar_e_dividir_dados,
    construir_preprocessador,
    salvar_dados_processados,
)
from codigo.supervisionado.avaliacao import (
    SEMENTE_PADRAO,
    obter_divisor_validacao_cruzada,
    avaliar_pipeline_validacao_cruzada,
    avaliar_no_conjunto_teste,
    plotar_matriz_confusao,
    plotar_painel_matrizes_confusao,
    plotar_curvas_roc,
    plotar_comparacao_metricas,
)


RAIZ_PROJETO = Path(__file__).resolve().parents[2]
DIRETORIO_FIGURAS = RAIZ_PROJETO / "resultados" / "figuras"
DIRETORIO_TABELAS = RAIZ_PROJETO / "resultados" / "tabelas"


def gerar_artefatos_eda(dados: pd.DataFrame) -> None:
    """Gera todas as tabelas da Análise Exploratória de Dados (Seção 3.2)."""
    DIRETORIO_FIGURAS.mkdir(parents=True, exist_ok=True)
    DIRETORIO_TABELAS.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Tabela resumo de tipos, valores ausentes e cardinalidade
    resumo_variaveis = pd.DataFrame(
        {
            "atributo": dados.columns,
            "tipo_dtype": dados.dtypes.astype(str).values,
            "valores_ausentes": dados.isnull().sum().values,
            "percentual_ausentes": (dados.isnull().mean() * 100).round(2).values,
            "valores_unicos": dados.nunique().values,
        }
    )
    resumo_variaveis.to_csv(
        DIRETORIO_TABELAS / "eda_resumo_variaveis.csv", index=False
    )

    # 2. Estatísticas descritivas dos atributos numéricos por classe
    colunas_numericas = ["age", "avg_glucose_level", "bmi"]
    estatisticas_numericas = (
        dados.groupby("stroke")[colunas_numericas]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .round(2)
    )
    estatisticas_numericas.to_csv(
        DIRETORIO_TABELAS / "eda_estatisticas_numericas.csv"
    )

    # 3. Tabela de taxa de AVC por categoria nas variáveis categóricas e binárias
    colunas_categoricas = [
        "gender",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
    ]
    registros_categoricos = []
    for coluna in colunas_categoricas:
        for estado, grupo in dados.groupby(coluna):
            registros_categoricos.append(
                {
                    "atributo": coluna,
                    "categoria_estado": str(estado),
                    "total_pacientes": int(len(grupo)),
                    "percentual_base": round(len(grupo) / len(dados) * 100, 2),
                    "casos_avc": int(grupo["stroke"].sum()),
                    "taxa_avc_percentual": round(grupo["stroke"].mean() * 100, 2),
                }
            )
    pd.DataFrame(registros_categoricos).to_csv(
        DIRETORIO_TABELAS / "eda_taxa_avc_categoricas.csv", index=False
    )


def construir_grade_candidatos() -> Dict[str, List[Tuple[str, Any]]]:
    """
    Define as configurações de hiperparâmetros investigadas para cada um dos
    5 modelos obrigatórios da Seção 3.4 do edital.
    """
    grade_candidatos: Dict[str, List[Tuple[str, Any]]] = {
        "Árvore de Decisão": [
            (
                "max_depth=3, criterion=gini, balanced",
                DecisionTreeClassifier(
                    max_depth=3,
                    criterion="gini",
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "max_depth=5, criterion=gini, balanced",
                DecisionTreeClassifier(
                    max_depth=5,
                    criterion="gini",
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "max_depth=5, criterion=entropy, balanced",
                DecisionTreeClassifier(
                    max_depth=5,
                    criterion="entropy",
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "max_depth=8, criterion=gini, balanced",
                DecisionTreeClassifier(
                    max_depth=8,
                    criterion="gini",
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "max_depth=10, criterion=entropy, balanced",
                DecisionTreeClassifier(
                    max_depth=10,
                    criterion="entropy",
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
        ],
        "KNN": [
            (
                "k=3, weights=uniform",
                KNeighborsClassifier(n_neighbors=3, weights="uniform"),
            ),
            (
                "k=3, weights=distance",
                KNeighborsClassifier(n_neighbors=3, weights="distance"),
            ),
            (
                "k=5, weights=uniform",
                KNeighborsClassifier(n_neighbors=5, weights="uniform"),
            ),
            (
                "k=7, weights=distance",
                KNeighborsClassifier(n_neighbors=7, weights="distance"),
            ),
            (
                "k=11, weights=uniform",
                KNeighborsClassifier(n_neighbors=11, weights="uniform"),
            ),
        ],
        "SVM": [
            (
                "kernel=linear, C=1.0, balanced",
                SVC(
                    kernel="linear",
                    C=1.0,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "kernel=rbf, C=0.5, balanced",
                SVC(
                    kernel="rbf",
                    C=0.5,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "kernel=rbf, C=1.0, balanced",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "kernel=rbf, C=5.0, balanced",
                SVC(
                    kernel="rbf",
                    C=5.0,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "kernel=poly(grau 2), C=1.0, balanced",
                SVC(
                    kernel="poly",
                    degree=2,
                    C=1.0,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                ),
            ),
        ],
        "Random Forest": [
            (
                "n_estimators=50, max_depth=5, balanced",
                RandomForestClassifier(
                    n_estimators=50,
                    max_depth=5,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                    n_jobs=1,
                ),
            ),
            (
                "n_estimators=100, max_depth=5, balanced",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=5,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                    n_jobs=1,
                ),
            ),
            (
                "n_estimators=100, max_depth=8, balanced",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                    n_jobs=1,
                ),
            ),
            (
                "n_estimators=200, max_depth=8, balanced",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                    n_jobs=1,
                ),
            ),
            (
                "n_estimators=200, max_depth=12, balanced",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=SEMENTE_PADRAO,
                    n_jobs=1,
                ),
            ),
        ],
        "AdaBoost": [
            (
                "n_estimators=50, lr=0.1, base=depth1",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=1, random_state=SEMENTE_PADRAO
                    ),
                    n_estimators=50,
                    learning_rate=0.1,
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "n_estimators=100, lr=0.5, base=depth1",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=1, random_state=SEMENTE_PADRAO
                    ),
                    n_estimators=100,
                    learning_rate=0.5,
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "n_estimators=200, lr=1.0, base=depth1",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=1, random_state=SEMENTE_PADRAO
                    ),
                    n_estimators=200,
                    learning_rate=1.0,
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "n_estimators=100, lr=0.5, base=depth2",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=2, random_state=SEMENTE_PADRAO
                    ),
                    n_estimators=100,
                    learning_rate=0.5,
                    random_state=SEMENTE_PADRAO,
                ),
            ),
            (
                "n_estimators=200, lr=1.0, base=depth2",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=2, random_state=SEMENTE_PADRAO
                    ),
                    n_estimators=200,
                    learning_rate=1.0,
                    random_state=SEMENTE_PADRAO,
                ),
            ),
        ],
    }
    return grade_candidatos


def avaliar_impacto_escalonamento(
    atributos_treino: pd.DataFrame,
    alvo_treino: pd.Series,
) -> pd.DataFrame:
    """
    Experimento específico exigido na Seção 3.4 (itens 2 e 3) e Seção 3.5 (item c):
    Compara KNN e SVM com e sem escalonamento (StandardScaler) nos 5 folds de treino.
    """
    divisor_cv = obter_divisor_validacao_cruzada()
    modelos_para_testar = [
        ("KNN (k=3)", KNeighborsClassifier(n_neighbors=3)),
        ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5)),
        (
            "SVM (RBF, C=1.0, balanced)",
            SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                random_state=SEMENTE_PADRAO,
            ),
        ),
        (
            "SVM (RBF, C=5.0, balanced)",
            SVC(
                kernel="rbf",
                C=5.0,
                class_weight="balanced",
                random_state=SEMENTE_PADRAO,
            ),
        ),
    ]

    registros = []
    for nome_modelo, estimador in modelos_para_testar:
        for usar_escalonamento, rotulo_escalonamento in [
            (False, "Sem Escalonamento"),
            (True, "Com StandardScaler"),
        ]:
            pipeline = Pipeline(
                [
                    (
                        "preprocessador",
                        construir_preprocessador(
                            escalonar_numericos=usar_escalonamento
                        ),
                    ),
                    ("classificador", estimador),
                ]
            )
            resultado_cv = avaliar_pipeline_validacao_cruzada(
                pipeline,
                atributos_treino,
                alvo_treino,
                divisor_cv=divisor_cv,
                numero_trabalhos=1,
            )
            registros.append(
                {
                    "modelo": nome_modelo,
                    "escalonamento": rotulo_escalonamento,
                    "cv_f1_macro_media": round(resultado_cv["cv_f1_macro_media"], 4),
                    "cv_revocacao_macro_media": round(
                        resultado_cv["cv_revocacao_macro_media"], 4
                    ),
                    "cv_roc_auc_media": round(resultado_cv["cv_roc_auc_media"], 4),
                    "cv_acuracia_media": round(resultado_cv["cv_acuracia_media"], 4),
                }
            )

    tabela_escalonamento = pd.DataFrame(registros)
    tabela_escalonamento.to_csv(
        DIRETORIO_TABELAS / "impacto_escalonamento_knn_svm.csv", index=False
    )
    return tabela_escalonamento


def exportar_regras_arvore_e_importancia_floresta(
    pipeline_arvore: Pipeline,
    pipeline_floresta: Pipeline,
) -> None:
    """
    Cumpre as exigências específicas da Seção 3.4:
    - Item 1 (Árvore de Decisão): interpretar regras ou visualização de uma árvore;
    - Item 4 (Random Forest): inspecionar importância dos atributos agregados no bagging.
    """
    preprocessador_arvore = pipeline_arvore.named_steps["preprocessador"]
    classificador_arvore = pipeline_arvore.named_steps["classificador"]
    nomes_atributos = list(preprocessador_arvore.get_feature_names_out())

    regras_texto = export_text(
        classificador_arvore, feature_names=nomes_atributos, max_depth=3
    )
    (DIRETORIO_TABELAS / "regras_arvore_decisao.txt").write_text(
        regras_texto, encoding="utf-8"
    )

    figura, eixo = plt.subplots(figsize=(20, 9))
    plot_tree(
        classificador_arvore,
        max_depth=3,
        feature_names=nomes_atributos,
        class_names=["Sem AVC (0)", "Com AVC (1)"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=eixo,
    )
    eixo.set_title(
        "Visualização dos Primeiros Níveis da Árvore de Decisão (Primeiros 3 Níveis)",
        fontsize=14,
        fontweight="bold",
    )
    figura.tight_layout()
    figura.savefig(DIRETORIO_FIGURAS / "arvore_decisao_regras.png", dpi=150)
    plt.close(figura)

    preprocessador_floresta = pipeline_floresta.named_steps["preprocessador"]
    classificador_floresta = pipeline_floresta.named_steps["classificador"]
    nomes_atributos_floresta = list(preprocessador_floresta.get_feature_names_out())

    tabela_importancia = (
        pd.DataFrame(
            {
                "atributo": nomes_atributos_floresta,
                "importancia": classificador_floresta.feature_importances_,
            }
        )
        .sort_values("importancia", ascending=False)
        .reset_index(drop=True)
    )
    tabela_importancia.to_csv(
        DIRETORIO_TABELAS / "importancia_atributos_random_forest.csv", index=False
    )

    figura, eixo = plt.subplots(figsize=(9, 6))
    sns.barplot(
        data=tabela_importancia.head(12),
        x="importancia",
        y="atributo",
        ax=eixo,
        color="#4C72B0",
    )
    eixo.set_title(
        "Top 12 Atributos Mais Importantes — Random Forest",
        fontsize=12,
        fontweight="bold",
    )
    eixo.set_xlabel(
        "Importância Relativa (Redução Média de Impureza de Gini)", fontsize=11
    )
    eixo.set_ylabel(
        "Atributo (após Pré-processamento e One-Hot Encoding)", fontsize=11
    )
    figura.tight_layout()
    figura.savefig(DIRETORIO_FIGURAS / "importancia_atributos_rf.png", dpi=150)
    plt.close(figura)


def executar_experimentos_parte1() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Executa todo o pipeline da Parte 1 do início ao fim."""
    print("1. Carregando dados brutos e gerando tabelas da EDA...")
    dados_brutos = carregar_dados_brutos()
    gerar_artefatos_eda(dados_brutos)

    print("2. Dividindo treino/teste (80%/20% estratificado) e salvando dados processados...")
    atributos_treino, atributos_teste, alvo_treino, alvo_teste = (
        carregar_e_dividir_dados()
    )
    salvar_dados_processados(
        atributos_treino, atributos_teste, alvo_treino, alvo_teste
    )

    divisor_cv = obter_divisor_validacao_cruzada()
    grade_candidatos = construir_grade_candidatos()

    registros_validacao_cruzada = []
    melhores_por_familia: Dict[str, Tuple[str, Pipeline, Dict[str, float]]] = {}

    print("3. Executando Validação Cruzada Estratificada (5 folds) para os 5 modelos...")
    for nome_familia, lista_configuracoes in grade_candidatos.items():
        melhor_pontuacao_familia = -1.0
        for descricao_configuracao, estimador in lista_configuracoes:
            pipeline = Pipeline(
                [
                    (
                        "preprocessador",
                        construir_preprocessador(escalonar_numericos=True),
                    ),
                    ("classificador", estimador),
                ]
            )
            resultado_cv = avaliar_pipeline_validacao_cruzada(
                pipeline,
                atributos_treino,
                alvo_treino,
                divisor_cv=divisor_cv,
                numero_trabalhos=1,
            )
            registro = {
                "modelo": nome_familia,
                "configuracao": descricao_configuracao,
                **{
                    chave: round(valor, 4)
                    for chave, valor in resultado_cv.items()
                },
            }
            registros_validacao_cruzada.append(registro)

            pontuacao_selecao = (
                resultado_cv["cv_f1_macro_media"]
                + 1e-4 * resultado_cv["cv_roc_auc_media"]
            )
            if pontuacao_selecao > melhor_pontuacao_familia:
                melhor_pontuacao_familia = pontuacao_selecao
                melhores_por_familia[nome_familia] = (
                    descricao_configuracao,
                    pipeline,
                    resultado_cv,
                )

            print(
                f"   [{nome_familia}] {descricao_configuracao} -> "
                f"CV F1-Macro: {resultado_cv['cv_f1_macro_media']:.4f} (±{resultado_cv['cv_f1_macro_desvio']:.4f}) | "
                f"CV Revocação-Macro: {resultado_cv['cv_revocacao_macro_media']:.4f} | "
                f"CV ROC-AUC: {resultado_cv['cv_roc_auc_media']:.4f}"
            )

    tabela_cv_completa = pd.DataFrame(registros_validacao_cruzada)
    tabela_cv_completa.to_csv(
        DIRETORIO_TABELAS / "validacao_cruzada_todas_configuracoes.csv", index=False
    )

    print("\n4. Avaliando impacto do escalonamento (StandardScaler) em KNN e SVM...")
    avaliar_impacto_escalonamento(atributos_treino, alvo_treino)

    print("5. Avaliando o melhor modelo de cada família no conjunto de teste reservado...")
    registros_finais = []
    dicionario_resultados_teste: Dict[str, Dict[str, Any]] = {}

    for nome_familia, (
        melhor_configuracao,
        melhor_pipeline,
        resultado_cv,
    ) in melhores_por_familia.items():
        resultado_teste = avaliar_no_conjunto_teste(
            melhor_pipeline,
            atributos_treino,
            alvo_treino,
            atributos_teste,
            alvo_teste,
        )
        dicionario_resultados_teste[nome_familia] = resultado_teste
        metricas_teste = resultado_teste["metricas"]

        identificador_arquivo = (
            nome_familia.lower()
            .replace("á", "a")
            .replace("ã", "a")
            .replace(" ", "_")
        )
        plotar_matriz_confusao(
            alvo_teste.to_numpy(),
            resultado_teste["alvo_predito"],
            f"{nome_familia} ({melhor_configuracao})",
            DIRETORIO_FIGURAS / f"matriz_confusao_{identificador_arquivo}.png",
        )

        registros_finais.append(
            {
                "modelo": nome_familia,
                "melhor_configuracao": melhor_configuracao,
                "cv_acuracia": f"{resultado_cv['cv_acuracia_media']:.4f} ± {resultado_cv['cv_acuracia_desvio']:.4f}",
                "cv_precisao_macro": f"{resultado_cv['cv_precisao_macro_media']:.4f} ± {resultado_cv['cv_precisao_macro_desvio']:.4f}",
                "cv_revocacao_macro": f"{resultado_cv['cv_revocacao_macro_media']:.4f} ± {resultado_cv['cv_revocacao_macro_desvio']:.4f}",
                "cv_f1_macro": f"{resultado_cv['cv_f1_macro_media']:.4f} ± {resultado_cv['cv_f1_macro_desvio']:.4f}",
                "cv_roc_auc": f"{resultado_cv['cv_roc_auc_media']:.4f} ± {resultado_cv['cv_roc_auc_desvio']:.4f}",
                "teste_acuracia": round(metricas_teste["acuracia"], 4),
                "teste_precisao_macro": round(metricas_teste["precisao_macro"], 4),
                "teste_revocacao_macro": round(metricas_teste["revocacao_macro"], 4),
                "teste_f1_macro": round(metricas_teste["f1_macro"], 4),
                "teste_roc_auc": round(metricas_teste["roc_auc"], 4),
                "teste_revocacao_avc_pos": round(
                    metricas_teste["revocacao_classe_positiva"], 4
                ),
                "teste_precisao_avc_pos": round(
                    metricas_teste["precisao_classe_positiva"], 4
                ),
                "teste_f1_avc_pos": round(
                    metricas_teste["f1_classe_positiva"], 4
                ),
                "verdadeiros_negativos": metricas_teste["verdadeiros_negativos"],
                "falsos_positivos": metricas_teste["falsos_positivos"],
                "falsos_negativos": metricas_teste["falsos_negativos"],
                "verdadeiros_positivos": metricas_teste["verdadeiros_positivos"],
            }
        )

    tabela_resultados_finais = pd.DataFrame(registros_finais)
    tabela_resultados_finais.to_csv(
        DIRETORIO_TABELAS / "comparacao_melhores_modelos_cv_e_teste.csv", index=False
    )

    print("6. Gerando gráficos comparativos finais (Matrizes de Confusão, ROC, Regras da Árvore e RF)...")
    plotar_painel_matrizes_confusao(
        dicionario_resultados_teste,
        DIRETORIO_FIGURAS / "matrizes_confusao_5_modelos.png",
    )
    plotar_curvas_roc(
        dicionario_resultados_teste,
        alvo_teste.to_numpy(),
        DIRETORIO_FIGURAS / "curvas_roc_comparacao.png",
    )
    plotar_comparacao_metricas(
        tabela_resultados_finais,
        DIRETORIO_FIGURAS / "comparacao_metricas_modelos.png",
    )
    exportar_regras_arvore_e_importancia_floresta(
        dicionario_resultados_teste["Árvore de Decisão"]["pipeline_ajustado"],
        dicionario_resultados_teste["Random Forest"]["pipeline_ajustado"],
    )

    print("\n=== RESUMO FINAL NO CONJUNTO DE TESTE ===")
    colunas_exibicao = [
        "modelo",
        "melhor_configuracao",
        "teste_acuracia",
        "teste_precisao_macro",
        "teste_revocacao_macro",
        "teste_f1_macro",
        "teste_roc_auc",
        "verdadeiros_positivos",
        "falsos_negativos",
        "falsos_positivos",
        "verdadeiros_negativos",
    ]
    print(tabela_resultados_finais[colunas_exibicao].to_string(index=False))
    return tabela_cv_completa, tabela_resultados_finais


if __name__ == "__main__":
    executar_experimentos_parte1()
