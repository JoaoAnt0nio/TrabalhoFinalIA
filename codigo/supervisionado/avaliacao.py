"""
Módulo de Avaliação e Métricas (Passo 4 - Parte 1).

Responsável por:
1. Fornecer o particionador de validação cruzada estratificada (StratifiedKFold com 5 folds)
   com semente fixa para garantir o mesmo protocolo experimental em todos os modelos.
2. Calcular as métricas obrigatórias da Seção 3.5 do edital:
   - Acurácia (accuracy)
   - Precisão Macro (precision_macro)
   - Revocação Macro (recall_macro)
   - F1 Macro (f1_macro)
   - ROC-AUC (roc_auc)
   - Matriz de Confusão (tn, fp, fn, tp)
3. Executar validação cruzada sem vazamento de dados (recebendo o Pipeline completo).
4. Gerar e salvar figuras padronizadas da Matriz de Confusão e Curva ROC.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    make_scorer,
)

# Semente padrão e número de folds recomendados na Seção 3.3 do edital
DEFAULT_RANDOM_STATE: int = 42
DEFAULT_N_SPLITS: int = 5

SCORING_METRICS: Dict[str, Any] = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
}


def get_cv_splitter(
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> StratifiedKFold:
    """
    Retorna o objeto StratifiedKFold compartilhado por todos os modelos
    para garantir justiça experimental (mesmas partições de treino/validação).
    """
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Calcula todas as métricas obrigatórias do trabalho para classificação.

    Parâmetros
    ----------
    y_true : array-like
        Rótulos reais (0 ou 1).
    y_pred : array-like
        Rótulos preditos pelo classificador (0 ou 1).
    y_proba : array-like, opcional
        Probabilidades ou scores contínuos da classe positiva (1) para cálculo de ROC-AUC.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        # Métricas específicas da classe minoritária (stroke = 1) para enriquecer a discussão
        "precision_pos": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_pos": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_pos": float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = float("nan")

    return metrics


def evaluate_pipeline_cv(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: Optional[StratifiedKFold] = None,
    n_jobs: int = -1,
) -> Dict[str, float]:
    """
    Avalia um Pipeline (pré-processador + classificador) usando validação cruzada
    estratificada apenas nos dados de treino, evitando qualquer data leakage.

    Retorna dicionário com média e desvio-padrão de cada métrica nos 5 folds.
    """
    if cv is None:
        cv = get_cv_splitter()

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING_METRICS,
        return_train_score=False,
        n_jobs=n_jobs,
    )

    summary: Dict[str, float] = {}
    for metric_name in SCORING_METRICS.keys():
        scores = cv_results[f"test_{metric_name}"]
        summary[f"cv_{metric_name}_mean"] = float(np.mean(scores))
        summary[f"cv_{metric_name}_std"] = float(np.std(scores, ddof=1))

    summary["fit_time_mean"] = float(np.mean(cv_results["fit_time"]))
    return summary


def evaluate_on_test(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """
    Ajusta o Pipeline completo no conjunto de treino inteiro e avalia uma única
    vez no conjunto de teste reservado.
    """
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    y_proba: Optional[np.ndarray] = None
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        y_proba = pipeline.decision_function(X_test)

    metrics = compute_metrics(y_test.to_numpy(), y_pred, y_proba)
    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Gera e opcionalmente salva o gráfico da Matriz de Confusão com títulos,
    legendas e rótulos de eixos claros (conforme Seção 7 do edital).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Sem AVC (0)", "Com AVC (1)"],
        yticklabels=["Sem AVC (0)", "Com AVC (1)"],
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusão — {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Classe Predita pelo Modelo", fontsize=11)
    ax.set_ylabel("Classe Real (Observada)", fontsize=11)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig
