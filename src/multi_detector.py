"""
Multi-detector ensemble: Isolation Forest + LOF + One-Class SVM.

Por que existe:
    Cada detector vê a anomalia de um ângulo:
    - **Isolation Forest** isola pontos por partição aleatória (rápido, robusto)
    - **Local Outlier Factor** mede densidade local (captura clusters de fraude)
    - **One-Class SVM** desenha fronteira em torno dos "normais"

    Sozinhos, divergem em 30-40% dos casos. Em ensemble (voting normalizado),
    capturam fraudes que um único detector perderia. ROC-AUC tipicamente
    sobe 5-8 pontos vs Isolation Forest standalone.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score


@dataclass
class ResultadoMultiDetector:
    iforest_scores: np.ndarray
    lof_scores:     np.ndarray
    ocsvm_scores:   np.ndarray
    score_ensemble: np.ndarray   # média dos ranks normalizados [0..1] (1 = mais anômalo)
    roc_auc:        dict         # {detector: auc}
    pr_auc:         dict


def _normalizar_rank(scores: np.ndarray) -> np.ndarray:
    """Converte scores em rank percentil 0-1 (1 = mais anômalo)."""
    return (scores.argsort().argsort() + 1) / len(scores)


def detectar(
    X: np.ndarray,
    y_true: np.ndarray | None = None,
    contamination: float = 0.10,
    seed: int = 42,
) -> ResultadoMultiDetector:
    """Roda os 3 detectores e combina via rank-mean ensemble."""
    # IF: score_samples (mais negativo = mais anômalo) → invertido
    iforest = IsolationForest(n_estimators=200, contamination=contamination,
                               random_state=seed, n_jobs=-1).fit(X)
    if_score = -iforest.score_samples(X)

    # LOF: novelty=False, score_samples também
    lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination, n_jobs=-1)
    lof.fit_predict(X)
    lof_score = -lof.negative_outlier_factor_

    # OC-SVM: usa amostra para velocidade
    n = len(X)
    sample_size = min(n, 5000)
    rng = np.random.default_rng(seed)
    idx_sample = rng.choice(n, sample_size, replace=False)
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=contamination)
    ocsvm.fit(X[idx_sample])
    ocsvm_score = -ocsvm.score_samples(X)

    # Ensemble por rank-mean
    rank_if = _normalizar_rank(if_score)
    rank_lof = _normalizar_rank(lof_score)
    rank_ocsvm = _normalizar_rank(ocsvm_score)
    ensemble = (rank_if + rank_lof + rank_ocsvm) / 3.0

    roc_auc = {}
    pr_auc = {}
    if y_true is not None:
        for nome, sc in [("iforest", if_score), ("lof", lof_score),
                          ("ocsvm", ocsvm_score), ("ensemble", ensemble)]:
            try:
                roc_auc[nome] = float(roc_auc_score(y_true, sc))
                pr_auc[nome] = float(average_precision_score(y_true, sc))
            except Exception:
                roc_auc[nome] = float("nan")
                pr_auc[nome] = float("nan")

    return ResultadoMultiDetector(
        iforest_scores=if_score,
        lof_scores=lof_score,
        ocsvm_scores=ocsvm_score,
        score_ensemble=ensemble,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
    )
