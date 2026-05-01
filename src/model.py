"""
Isolation Forest para detecção de anomalias em prestadores de saúde.

Isolamento por partições aleatórias: anomalias têm path length curto
porque são raras e se afastam das distribuições normais em poucas divisões.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, average_precision_score,
)

logger = logging.getLogger(__name__)


@dataclass
class ResultadoIF:
    """Container com modelo e métricas de avaliação."""
    modelo:          IsolationForest
    scores:          np.ndarray      # anomaly score contínuo [-1, 1] (mais neg = mais anômalo)
    flags:           np.ndarray      # -1 = anomalia, +1 = normal
    contamination:   float
    # Métricas contra label real (quando disponível)
    roc_auc:         float = np.nan
    precisao:        float = np.nan
    recall:          float = np.nan
    f1:              float = np.nan
    pr_auc:          float = np.nan
    n_anomalias:     int   = 0


def ajustar(
    X: np.ndarray,
    y_true: pd.Series | None = None,
    contamination: float | str = "auto",
    n_estimators: int = 200,
    random_state: int = 42,
) -> ResultadoIF:
    """
    Treina Isolation Forest e avalia contra labels reais (se disponíveis).

    Args:
        X:             Matriz de features escalonadas.
        y_true:        Series com label real de fraude (0/1). Opcional.
        contamination: Proporção esperada de anomalias ou 'auto'.
        n_estimators:  Número de árvores de isolamento.
        random_state:  Semente para reprodutibilidade.

    Returns:
        ResultadoIF com modelo, scores e métricas.
    """
    if contamination == "auto" and y_true is not None:
        contamination = float(y_true.mean())
        logger.info("Contamination calibrado pelo label real: %.4f", contamination)

    modelo = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    modelo.fit(X)

    flags  = modelo.predict(X)           # -1=anomalia, +1=normal
    scores = modelo.score_samples(X)     # mais negativo = mais anômalo

    n_anomalias = int((flags == -1).sum())
    logger.info(
        "Isolation Forest — anomalias: %d / %d (%.1f%%)",
        n_anomalias, len(flags), n_anomalias / len(flags) * 100,
    )

    res = ResultadoIF(
        modelo=modelo,
        scores=scores,
        flags=flags,
        contamination=float(contamination) if contamination != "auto" else np.nan,
        n_anomalias=n_anomalias,
    )

    # Avaliar contra labels reais
    if y_true is not None and y_true.notna().all():
        # score_samples: mais negativo = mais anômalo → inverter para ROC
        scores_pos = -scores
        y_bin = y_true.values.astype(int)
        y_pred = (flags == -1).astype(int)

        try:
            res.roc_auc  = float(roc_auc_score(y_bin, scores_pos))
            res.pr_auc   = float(average_precision_score(y_bin, scores_pos))
            res.precisao = float(precision_score(y_bin, y_pred, zero_division=0))
            res.recall   = float(recall_score(y_bin, y_pred, zero_division=0))
            res.f1       = float(f1_score(y_bin, y_pred, zero_division=0))
        except Exception as e:
            logger.warning("Erro ao calcular métricas: %s", e)

    return res
