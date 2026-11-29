"""
Módulo de Avaliação e Métricas (Passo 4 - Parte 1).

Responsável por:
1. Fornecer o particionador de validação cruzada estratificada (StratifiedKFold com 5 folds)
   com semente fixa para garantir o mesmo protocolo experimental em todos os modelos.
2. Calcular as métricas obrigatórias da Seção 3.5 do edital:
   - Acurácia (acuracia)
   - Precisão Macro (precisao_macro)
   - Revocação Macro (revocacao_macro)
   - F1 Macro (f1_macro)
   - ROC-AUC (roc_auc)
   - Matriz de Confusão (verdadeiros_negativos, falsos_positivos, falsos_negativos, verdadeiros_positivos)
3. Executar validação cruzada sem vazamento de dados (recebendo o Pipeline completo).
4. Gerar e salvar figuras padronizadas da Matriz de Confusão, Curva ROC e Comparação de Métricas.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    make_scorer,
)

# Semente padrão e número de folds recomendados na Seção 3.3 do edital
SEMENTE_PADRAO: int = 42
NUMERO_FOLDS_PADRAO: int = 5

METRICAS_AVALIACAO: Dict[str, Any] = {
    "acuracia": "accuracy",
    "precisao_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "revocacao_macro": make_scorer(recall_score, average="macro", zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
}


def obter_divisor_validacao_cruzada(
    numero_folds: int = NUMERO_FOLDS_PADRAO,
    semente_aleatoria: int = SEMENTE_PADRAO,
) -> StratifiedKFold:
    """
    Retorna o objeto StratifiedKFold compartilhado por todos os modelos
    para garantir justiça experimental (mesmas partições de treino/validação).
    """
    return StratifiedKFold(
        n_splits=numero_folds,
        shuffle=True,
        random_state=semente_aleatoria,
    )


def calcular_metricas(
    alvo_real: np.ndarray,
    alvo_predito: np.ndarray,
    probabilidades_positivas: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Calcula todas as métricas obrigatórias do trabalho para classificação.
    """
    matriz_conf = confusion_matrix(alvo_real, alvo_predito, labels=[0, 1])
    (
        verdadeiros_negativos,
        falsos_positivos,
        falsos_negativos,
        verdadeiros_positivos,
    ) = matriz_conf.ravel()

    metricas: Dict[str, float] = {
        "acuracia": float(accuracy_score(alvo_real, alvo_predito)),
        "precisao_macro": float(
            precision_score(alvo_real, alvo_predito, average="macro", zero_division=0)
        ),
        "revocacao_macro": float(
            recall_score(alvo_real, alvo_predito, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(alvo_real, alvo_predito, average="macro", zero_division=0)
        ),
        "precisao_classe_positiva": float(
            precision_score(alvo_real, alvo_predito, pos_label=1, zero_division=0)
        ),
        "revocacao_classe_positiva": float(
            recall_score(alvo_real, alvo_predito, pos_label=1, zero_division=0)
        ),
        "f1_classe_positiva": float(
            f1_score(alvo_real, alvo_predito, pos_label=1, zero_division=0)
        ),
        "verdadeiros_negativos": int(verdadeiros_negativos),
        "falsos_positivos": int(falsos_positivos),
        "falsos_negativos": int(falsos_negativos),
        "verdadeiros_positivos": int(verdadeiros_positivos),
    }

    if probabilidades_positivas is not None:
        metricas["roc_auc"] = float(roc_auc_score(alvo_real, probabilidades_positivas))
    else:
        metricas["roc_auc"] = float("nan")

    return metricas


def avaliar_pipeline_validacao_cruzada(
    pipeline: Any,
    atributos_treino: pd.DataFrame,
    alvo_treino: pd.Series,
    divisor_cv: Optional[StratifiedKFold] = None,
    numero_trabalhos: int = 1,
) -> Dict[str, float]:
    """
    Avalia um Pipeline (pré-processador + classificador) usando validação cruzada
    estratificada apenas nos dados de treino, evitando qualquer vazamento de dados.
    """
    if divisor_cv is None:
        divisor_cv = obter_divisor_validacao_cruzada()

    resultados_cv = cross_validate(
        pipeline,
        atributos_treino,
        alvo_treino,
        cv=divisor_cv,
        scoring=METRICAS_AVALIACAO,
        return_train_score=False,
        n_jobs=numero_trabalhos,
    )

    resumo: Dict[str, float] = {}
    for nome_metrica in METRICAS_AVALIACAO.keys():
        pontuacoes = resultados_cv[f"test_{nome_metrica}"]
        resumo[f"cv_{nome_metrica}_media"] = float(np.mean(pontuacoes))
        resumo[f"cv_{nome_metrica}_desvio"] = float(np.std(pontuacoes, ddof=1))

    resumo["tempo_ajuste_medio_s"] = float(np.mean(resultados_cv["fit_time"]))
    return resumo


def avaliar_no_conjunto_teste(
    pipeline: Any,
    atributos_treino: pd.DataFrame,
    alvo_treino: pd.Series,
    atributos_teste: pd.DataFrame,
    alvo_teste: pd.Series,
) -> Dict[str, Any]:
    """
    Ajusta o Pipeline completo no conjunto de treino inteiro e avalia uma única
    vez no conjunto de teste reservado.
    """
    pipeline.fit(atributos_treino, alvo_treino)
    alvo_predito = pipeline.predict(atributos_teste)

    probabilidades_positivas: Optional[np.ndarray] = None
    if hasattr(pipeline, "predict_proba"):
        probabilidades_positivas = pipeline.predict_proba(atributos_teste)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        probabilidades_positivas = pipeline.decision_function(atributos_teste)

    metricas = calcular_metricas(
        alvo_teste.to_numpy(), alvo_predito, probabilidades_positivas
    )
    return {
        "pipeline_ajustado": pipeline,
        "metricas": metricas,
        "alvo_predito": alvo_predito,
        "probabilidades_positivas": probabilidades_positivas,
        "matriz_confusao": confusion_matrix(alvo_teste, alvo_predito, labels=[0, 1]),
    }


def plotar_matriz_confusao(
    alvo_real: np.ndarray,
    alvo_predito: np.ndarray,
    nome_modelo: str,
    caminho_salvar: Optional[Path] = None,
) -> plt.Figure:
    """
    Gera e opcionalmente salva o gráfico da Matriz de Confusão com títulos,
    legendas e rótulos de eixos claros (conforme Seção 7 do edital).
    """
    matriz_conf = confusion_matrix(alvo_real, alvo_predito, labels=[0, 1])
    matriz_normalizada = (
        matriz_conf.astype(float) / matriz_conf.sum(axis=1, keepdims=True) * 100.0
    )

    anotacoes = np.empty_like(matriz_conf, dtype=object)
    for linha in range(matriz_conf.shape[0]):
        for coluna in range(matriz_conf.shape[1]):
            anotacoes[linha, coluna] = (
                f"{matriz_conf[linha, coluna]}\n({matriz_normalizada[linha, coluna]:.1f}%)"
            )

    figura, eixo = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matriz_conf,
        annot=anotacoes,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Sem AVC (0)", "Com AVC (1)"],
        yticklabels=["Sem AVC (0)", "Com AVC (1)"],
        ax=eixo,
    )
    eixo.set_title(
        f"Matriz de Confusão — {nome_modelo}", fontsize=12, fontweight="bold"
    )
    eixo.set_xlabel("Classe Predita pelo Modelo", fontsize=11)
    eixo.set_ylabel("Classe Real (Observada)", fontsize=11)
    figura.tight_layout()

    if caminho_salvar is not None:
        caminho_salvar = Path(caminho_salvar)
        caminho_salvar.parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(caminho_salvar, dpi=150)
        plt.close(figura)

    return figura


def plotar_painel_matrizes_confusao(
    resultados_teste: Dict[str, Dict[str, Any]],
    caminho_salvar: Path,
) -> None:
    """Gera um painel único lado a lado com as Matrizes de Confusão dos 5 modelos no teste."""
    figura, eixos = plt.subplots(2, 3, figsize=(16, 10))
    eixos_planos = eixos.flatten()

    for indice, (nome_modelo, resultado) in enumerate(resultados_teste.items()):
        eixo = eixos_planos[indice]
        matriz_conf = resultado["matriz_confusao"]
        matriz_normalizada = (
            matriz_conf.astype(float) / matriz_conf.sum(axis=1, keepdims=True) * 100.0
        )
        anotacoes = np.empty_like(matriz_conf, dtype=object)
        for linha in range(2):
            for coluna in range(2):
                anotacoes[linha, coluna] = (
                    f"{matriz_conf[linha, coluna]}\n({matriz_normalizada[linha, coluna]:.1f}%)"
                )

        sns.heatmap(
            matriz_conf,
            annot=anotacoes,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Sem AVC (0)", "Com AVC (1)"],
            yticklabels=["Sem AVC (0)", "Com AVC (1)"],
            ax=eixo,
        )
        metricas = resultado["metricas"]
        eixo.set_title(
            f"{nome_modelo}\nF1-Macro: {metricas['f1_macro']:.3f} | Revocação-Macro: {metricas['revocacao_macro']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        eixo.set_xlabel("Classe Predita")
        eixo.set_ylabel("Classe Real")

    for indice in range(len(resultados_teste), len(eixos_planos)):
        eixos_planos[indice].axis("off")

    figura.suptitle(
        "Matrizes de Confusão no Conjunto de Teste (20% = 1.022 amostras)",
        fontsize=14,
        fontweight="bold",
    )
    figura.tight_layout(rect=[0, 0, 1, 0.96])
    caminho_salvar.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(caminho_salvar, dpi=150)
    plt.close(figura)


def plotar_curvas_roc(
    resultados_teste: Dict[str, Dict[str, Any]],
    alvo_teste: np.ndarray,
    caminho_salvar: Path,
) -> None:
    """Plota as curvas ROC comparativas dos 5 modelos no conjunto de teste."""
    figura, eixo = plt.subplots(figsize=(8, 6))

    for nome_modelo, resultado in resultados_teste.items():
        probabilidades = resultado["probabilidades_positivas"]
        if probabilidades is not None:
            taxa_falsos_positivos, taxa_verdadeiros_positivos, _ = roc_curve(
                alvo_teste, probabilidades
            )
            valor_auc = resultado["metricas"]["roc_auc"]
            eixo.plot(
                taxa_falsos_positivos,
                taxa_verdadeiros_positivos,
                lw=2,
                label=f"{nome_modelo} (AUC = {valor_auc:.3f})",
            )

    eixo.plot(
        [0, 1], [0, 1], "k--", lw=1.2, label="Classificador Aleatório (AUC = 0.500)"
    )
    eixo.set_title(
        "Curvas ROC Comparativas no Conjunto de Teste",
        fontsize=13,
        fontweight="bold",
    )
    eixo.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)", fontsize=11)
    eixo.set_ylabel(
        "Taxa de Verdadeiros Positivos (Sensibilidade / Revocação)", fontsize=11
    )
    eixo.legend(loc="lower right", frameon=True)
    eixo.grid(True, alpha=0.3)
    figura.tight_layout()
    caminho_salvar.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(caminho_salvar, dpi=150)
    plt.close(figura)


def plotar_comparacao_metricas(
    tabela_comparacao: pd.DataFrame,
    caminho_salvar: Path,
) -> None:
    """Gera gráfico de barras agrupadas comparando as métricas dos 5 modelos no teste."""
    metricas_para_plotar: List[Tuple[str, str]] = [
        ("teste_acuracia", "Acurácia"),
        ("teste_precisao_macro", "Precisão Macro"),
        ("teste_revocacao_macro", "Revocação Macro"),
        ("teste_f1_macro", "F1 Macro"),
        ("teste_roc_auc", "ROC-AUC"),
    ]

    registros = []
    for _, linha in tabela_comparacao.iterrows():
        for coluna_metrica, rotulo_metrica in metricas_para_plotar:
            registros.append(
                {
                    "Modelo": linha["modelo"],
                    "Métrica": rotulo_metrica,
                    "Valor": linha[coluna_metrica],
                }
            )
    tabela_longa = pd.DataFrame(registros)

    figura, eixo = plt.subplots(figsize=(11, 5.5))
    sns.barplot(
        data=tabela_longa,
        x="Modelo",
        y="Valor",
        hue="Métrica",
        ax=eixo,
        palette="viridis",
    )
    eixo.set_title(
        "Comparação de Desempenho dos 5 Classificadores no Conjunto de Teste",
        fontsize=13,
        fontweight="bold",
    )
    eixo.set_xlabel("Modelo Supervisionado", fontsize=11)
    eixo.set_ylabel("Valor da Métrica (escala 0 a 1)", fontsize=11)
    eixo.set_ylim(0, 1.08)
    eixo.legend(loc="upper right", ncol=5, fontsize=9.5)
    eixo.grid(True, axis="y", alpha=0.3)
    figura.tight_layout()
    caminho_salvar.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(caminho_salvar, dpi=150)
    plt.close(figura)
