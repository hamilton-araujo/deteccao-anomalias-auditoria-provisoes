"""
Feature engineering por prestador para Isolation Forest.

Variáveis latentes extraídas de padrões de faturamento:
    - Frequência: sinistros por beneficiário único
    - Severidade: desvio do reembolso médio vs média global
    - Velocidade: duração média de internação
    - Concentração: Herfindahl-Hirschman Index de beneficiários
    - Mortalidade: % de sinistros de beneficiários falecidos
    - Médico único: faturamentos com médico recorrente (concentração)
"""

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Limiar de Large Loss: reembolso acima do percentil 99
LARGE_LOSS_PERCENTIL = 99


def construir(claims: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega sinistros por prestador e constrói o vetor de features.

    Args:
        claims: DataFrame consolidado (saída de ingest.carregar).

    Returns:
        DataFrame indexado por Provider com features escalonadas + label fraude.
    """
    df = claims.copy()
    amt = "InscClaimAmtReimbursed"

    # ── Separar Large Losses antes do engeneering ────────────────────────
    limite_ll = df[amt].quantile(LARGE_LOSS_PERCENTIL / 100)
    df["large_loss"] = (df[amt] > limite_ll).astype("int8")

    # Trabalhar sem Large Losses para não distorcer médias
    df_normal = df[df["large_loss"] == 0].copy()

    logger.info(
        "Large Losses separados: %d sinistros (>$%.0f)",
        df["large_loss"].sum(), limite_ll,
    )

    # ── Média global de reembolso (excl. Large Losses) ───────────────────
    media_global = df_normal[amt].mean()

    # ── Agregação por prestador ──────────────────────────────────────────
    grp = df_normal.groupby("Provider")

    freq_faturamento   = grp["ClaimID"].count().rename("n_sinistros")
    n_bene_unicos      = grp["BeneID"].nunique().rename("n_beneficiarios")
    reembolso_total    = grp[amt].sum().rename("reembolso_total")
    reembolso_medio    = grp[amt].mean().rename("reembolso_medio")
    reembolso_std      = grp[amt].std().fillna(0).rename("reembolso_std")
    dias_medio         = grp["dias_internacao"].mean().rename("dias_medio_internacao")

    # Desvio de severidade: quanto o médio do prestador desvia da média global
    desvio_severidade  = ((reembolso_medio - media_global) / media_global).rename("desvio_severidade")

    # Frequência por beneficiário
    sinistros_por_bene = (freq_faturamento / n_bene_unicos.clip(lower=1)).rename("sinistros_por_bene")

    # Concentração HHI de beneficiários (0=disperso, 1=monopólio)
    def hhi(serie):
        contagens = serie.value_counts(normalize=True)
        return float((contagens ** 2).sum())

    hhi_bene = grp["BeneID"].apply(hhi).rename("hhi_beneficiarios")

    # % sinistros com beneficiários falecidos
    if "obito" in df_normal.columns:
        pct_obito = grp["obito"].mean().rename("pct_obito")
    else:
        pct_obito = pd.Series(0.0, index=freq_faturamento.index, name="pct_obito")

    # Concentração de médico (% sinistros com médico mais frequente)
    def concentracao_medico(serie):
        if serie.isna().all():
            return 0.0
        return float(serie.value_counts(normalize=True).iloc[0])

    conc_medico = grp["AttendingPhysician"].apply(concentracao_medico).rename("conc_medico")

    # % Large Losses por prestador (no df COMPLETO)
    ll_por_prov = (
        df.groupby("Provider")["large_loss"].mean().rename("pct_large_loss")
    )

    # ── Montar DataFrame de features ────────────────────────────────────
    feat = pd.concat([
        freq_faturamento,
        n_bene_unicos,
        sinistros_por_bene,
        reembolso_total,
        reembolso_medio,
        reembolso_std,
        desvio_severidade,
        dias_medio,
        hhi_bene,
        pct_obito,
        conc_medico,
        ll_por_prov,
    ], axis=1).fillna(0)

    # Adicionar label de fraude
    fraude_por_prov = df.groupby("Provider")["fraude"].first()
    feat["fraude"] = fraude_por_prov

    logger.info("Features construídas: %d prestadores × %d features",
                len(feat), feat.shape[1] - 1)
    return feat


FEATURE_COLS = [
    "n_sinistros", "n_beneficiarios", "sinistros_por_bene",
    "reembolso_total", "reembolso_medio", "reembolso_std",
    "desvio_severidade", "dias_medio_internacao",
    "hhi_beneficiarios", "pct_obito", "conc_medico", "pct_large_loss",
]


def escalonar(feat: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Aplica StandardScaler nas features (excl. label fraude)."""
    cols = [c for c in FEATURE_COLS if c in feat.columns]
    X = feat[cols].values.astype("float32")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Features escalonadas: %d × %d", *X_scaled.shape)
    return X_scaled, scaler
