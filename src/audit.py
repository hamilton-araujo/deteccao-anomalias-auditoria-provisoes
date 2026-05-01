"""
Audit Trail e cruzamento com provisões (PPNG/IBNR).

Gera trilha de auditoria estruturada e estima o impacto financeiro
das anomalias sobre as provisões técnicas pendentes.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from model import ResultadoIF
from features import FEATURE_COLS

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def gerar_audit_trail(
    feat: pd.DataFrame,
    resultado: ResultadoIF,
    claims: pd.DataFrame,
) -> pd.DataFrame:
    """
    Constrói DataFrame de auditoria com score, flag e contexto financeiro.

    Returns:
        DataFrame por prestador com: anomaly_score, flag, fraude_real,
        reembolso_total, n_sinistros, etc.
    """
    cols_feat = [c for c in FEATURE_COLS if c in feat.columns]

    audit = feat[cols_feat + ["fraude"]].copy()
    audit["anomaly_score"]  = resultado.scores          # mais neg = mais suspeito
    audit["flag_anomalia"]  = (resultado.flags == -1).astype("int8")
    audit["risco_nivel"]    = pd.cut(
        -resultado.scores,
        bins=[-np.inf, 0.1, 0.3, 0.5, np.inf],
        labels=["Baixo", "Médio", "Alto", "Crítico"],
    )

    # Reembolso total por prestador (inclui Large Losses)
    reimb_total = claims.groupby("Provider")["InscClaimAmtReimbursed"].sum()
    audit["reembolso_total_real"] = reimb_total

    # Large Losses por prestador
    if "large_loss" in claims.columns:
        ll_total = (
            claims[claims["large_loss"] == 1]
            .groupby("Provider")["InscClaimAmtReimbursed"]
            .sum()
        )
        audit["large_loss_valor"] = ll_total.fillna(0)
        audit["large_loss_flag"]  = (audit["large_loss_valor"] > 0).astype("int8")

    audit = audit.sort_values("anomaly_score")  # mais anômalos primeiro

    logger.info(
        "Audit trail: %d prestadores | %d flagados | %d Large Losses",
        len(audit),
        audit["flag_anomalia"].sum(),
        audit.get("large_loss_flag", pd.Series(0)).sum(),
    )
    return audit


def calcular_impacto_ppng(
    audit: pd.DataFrame,
    fator_provisao: float = 0.35,
) -> dict:
    """
    Estima provisões (PPNG) em risco baseado nos prestadores flagados.

    PPNG estimado = reembolso_total × fator_provisao
    (fator representa sinistros ainda pendentes de liquidação)
    """
    mask_flag = audit["flag_anomalia"] == 1

    ppng_total   = float(audit["reembolso_total_real"].sum() * fator_provisao)
    ppng_fraude  = float(audit.loc[mask_flag, "reembolso_total_real"].sum() * fator_provisao)
    pct_impacto  = ppng_fraude / ppng_total if ppng_total > 0 else 0.0

    # Apenas Large Losses legítimos (não flagados)
    if "large_loss_valor" in audit.columns:
        ll_legitimos = float(audit.loc[~mask_flag, "large_loss_valor"].sum())
    else:
        ll_legitimos = 0.0

    return {
        "ppng_total_estimado":   ppng_total,
        "ppng_em_risco_fraude":  ppng_fraude,
        "pct_ppng_impactado":    pct_impacto,
        "large_losses_legitimos": ll_legitimos,
        "n_prestadores_flagados": int(mask_flag.sum()),
    }


def exportar(audit: pd.DataFrame, nome: str = "audit_trail.csv") -> Path:
    """Exporta audit trail para CSV."""
    path = OUTPUT_DIR / nome
    audit.to_csv(path)
    logger.info("Audit trail exportado: %s (%d linhas)", path.name, len(audit))
    return path
