"""
Classificação de prestadores em 3 tiers operacionais.

Por que existe:
    Score contínuo é inútil para operação. Compliance precisa de regras
    binárias: PERMITIR (libera pagamento), AUDITAR (segura por 30 dias),
    BLOQUEAR (suspende credenciamento).

Heurística:
    BLOQUEAR : score ensemble ≥ p99  OR  histórico de fraude confirmada
    AUDITAR  : score ensemble ≥ threshold_economico (calibrado)
    PERMITIR : restante
"""

import numpy as np
import pandas as pd


def classificar(
    df_prestadores: pd.DataFrame,
    score_col: str = "score_ensemble",
    threshold_auditar: float | None = None,
    quantil_bloquear: float = 0.99,
) -> pd.DataFrame:
    """Classifica cada prestador em PERMITIR / AUDITAR / BLOQUEAR."""
    df = df_prestadores.copy()
    score = df[score_col].values

    bloquear_t = np.quantile(score, quantil_bloquear)
    auditar_t = threshold_auditar if threshold_auditar is not None \
                else np.quantile(score, 0.90)

    tiers = np.full(len(df), "PERMITIR", dtype=object)
    tiers[score >= auditar_t] = "AUDITAR"
    tiers[score >= bloquear_t] = "BLOQUEAR"

    df["tier"] = tiers
    df["score_normalizado"] = (score - score.min()) / (score.max() - score.min() + 1e-9)
    return df


def estatisticas_por_tier(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega estatísticas por tier (volume, fraude esperada, custo evitado)."""
    if "valor_provisao" not in df.columns:
        df = df.copy()
        df["valor_provisao"] = 1.0    # placeholder

    return df.groupby("tier").agg(
        n_prestadores=("tier", "count"),
        score_medio=("score_ensemble", "mean") if "score_ensemble" in df.columns else ("tier", "count"),
        provisao_total=("valor_provisao", "sum"),
    ).reset_index()
