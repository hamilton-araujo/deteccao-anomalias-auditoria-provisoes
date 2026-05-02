"""
Calibração econômica do threshold de fraude.

Por que existe:
    Threshold default (top-N% por contamination) ignora economia. Auditar
    um prestador honesto custa $C_FP (horas-investigador, custo legal,
    reputação). Não detectar uma fraude custa $C_FN (custo médio do
    leakage no PPNG/IBNR).

    O threshold ótimo minimiza custo esperado:
        E[Custo] = FP × C_FP + FN × C_FN

Saída:
    - threshold ótimo (score-cutoff)
    - matriz de confusão econômica
    - economia esperada vs. status quo (auditar todos / auditar nenhum)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


@dataclass
class CalibracaoEconomica:
    threshold_otimo:    float
    custo_minimo:       float
    custo_audit_todos:  float
    custo_audit_nenhum: float
    economia_modelo:    float    # vs estratégia mais cara
    n_auditar:          int
    fp:                 int
    fn:                 int
    tp:                 int
    tn:                 int


def calibrar(
    scores: np.ndarray,
    y_true: np.ndarray,
    custo_fp: float = 5_000.0,        # auditoria desnecessária (R$)
    custo_fn: float = 250_000.0,      # leakage médio por fraude (R$)
    n_thresholds: int = 200,
) -> CalibracaoEconomica:
    """Encontra threshold ótimo minimizando custo esperado."""
    thresholds = np.quantile(scores, np.linspace(0, 1, n_thresholds))
    melhor_custo = float("inf")
    melhor_t = thresholds[0]
    melhor_cm = (0, 0, 0, 0)

    for t in thresholds:
        flag = (scores >= t).astype(int)
        try:
            tn, fp, fn, tp = confusion_matrix(y_true, flag, labels=[0, 1]).ravel()
        except Exception:
            continue
        custo = fp * custo_fp + fn * custo_fn
        if custo < melhor_custo:
            melhor_custo = custo
            melhor_t = t
            melhor_cm = (tn, fp, fn, tp)

    tn, fp, fn, tp = melhor_cm

    # Status quo
    n_total = len(y_true)
    n_fraudes = y_true.sum()
    custo_audit_todos = (n_total - n_fraudes) * custo_fp  # FP = todos não-fraudes
    custo_audit_nenhum = n_fraudes * custo_fn               # FN = todas fraudes

    economia = min(custo_audit_todos, custo_audit_nenhum) - melhor_custo

    return CalibracaoEconomica(
        threshold_otimo=float(melhor_t),
        custo_minimo=float(melhor_custo),
        custo_audit_todos=float(custo_audit_todos),
        custo_audit_nenhum=float(custo_audit_nenhum),
        economia_modelo=float(economia),
        n_auditar=int(tp + fp),
        fp=int(fp), fn=int(fn), tp=int(tp), tn=int(tn),
    )
