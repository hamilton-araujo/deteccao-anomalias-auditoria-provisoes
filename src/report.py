"""Painel CLI e gráficos de diagnóstico do Isolation Forest."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve

from model import ResultadoIF

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

_DARK  = "#16213E"
_BLUE  = "#2E86AB"
_RED   = "#E84855"
_GREEN = "#52B788"
_AMBER = "#F4A261"
_SEP   = "=" * 52


def exibir_painel(res: ResultadoIF, impacto: dict) -> None:
    print(f"\n{_SEP}")
    print(f"  AUDITORIA — ISOLATION FOREST")
    print(f"  Prestadores analisados : {len(res.scores):>6,}")
    print(f"  Anomalias detectadas   : {res.n_anomalias:>6,}  "
          f"({res.n_anomalias/len(res.scores):.1%})")
    print(_SEP)
    if not np.isnan(res.roc_auc):
        print(f"  ROC-AUC      :  {res.roc_auc:.3f}")
        print(f"  PR-AUC       :  {res.pr_auc:.3f}")
        print(f"  Precisao     :  {res.precisao:.3f}")
        print(f"  Recall       :  {res.recall:.3f}")
        print(f"  F1-Score     :  {res.f1:.3f}")
        print(_SEP)
    print(f"  PPNG total estimado    : ${impacto['ppng_total_estimado']/1e6:>8.1f}M")
    print(f"  PPNG em risco (fraude) : ${impacto['ppng_em_risco_fraude']/1e6:>8.1f}M  "
          f"({impacto['pct_ppng_impactado']:.1%})")
    print(f"  Large Losses legitimos : ${impacto['large_losses_legitimos']/1e6:>8.1f}M")
    print(f"  Prestadores flagados   : {impacto['n_prestadores_flagados']:>6,}")
    print(f"{_SEP}\n")


def grafico_scores(res: ResultadoIF, y_true: pd.Series | None,
                   prefixo: str = "if") -> Path:
    """Distribuição dos anomaly scores: normal vs fraude."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(_DARK)
    ax.set_facecolor("#1A1A2E")

    if y_true is not None:
        mask_fraud = y_true.values == 1
        ax.hist(res.scores[~mask_fraud], bins=60, alpha=0.65,
                color=_GREEN, label="Normal", density=True)
        ax.hist(res.scores[mask_fraud],  bins=60, alpha=0.75,
                color=_RED,   label="Fraude real", density=True)
    else:
        ax.hist(res.scores, bins=60, color=_BLUE, alpha=0.8)

    threshold = np.percentile(res.scores, res.contamination * 100) if not np.isnan(res.contamination) else None
    if threshold is not None:
        ax.axvline(threshold, color=_AMBER, lw=1.5, ls="--",
                   label=f"Limiar (contamination={res.contamination:.2f})")

    ax.set_xlabel("Anomaly Score", color="white")
    ax.set_ylabel("Densidade", color="white")
    ax.set_title("Distribuição dos Anomaly Scores — Isolation Forest", color="white")
    ax.tick_params(colors="white")
    ax.legend(framealpha=0.3, labelcolor="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#333366")

    plt.tight_layout()
    path = OUTPUT_DIR / f"{prefixo}_scores.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_DARK)
    plt.close(fig)
    logger.info("Salvo: %s", path.name)
    return path


def grafico_roc_pr(res: ResultadoIF, y_true: pd.Series,
                   prefixo: str = "if") -> Path:
    """Curvas ROC e Precision-Recall."""
    if np.isnan(res.roc_auc):
        return None

    scores_pos = -res.scores
    y_bin = y_true.values.astype(int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(_DARK)

    for ax in (ax1, ax2):
        ax.set_facecolor("#1A1A2E")
        ax.tick_params(colors="white")
        for sp in ax.spines.values():
            sp.set_edgecolor("#333366")

    # ROC
    fpr, tpr, _ = roc_curve(y_bin, scores_pos)
    ax1.plot(fpr, tpr, color=_BLUE, lw=2, label=f"ROC-AUC = {res.roc_auc:.3f}")
    ax1.plot([0, 1], [0, 1], color=_AMBER, ls="--", lw=1)
    ax1.set_xlabel("Taxa de Falso Positivo", color="white")
    ax1.set_ylabel("Taxa de Verdadeiro Positivo", color="white")
    ax1.set_title("Curva ROC", color="white")
    ax1.legend(framealpha=0.3, labelcolor="white")

    # PR
    prec, rec, _ = precision_recall_curve(y_bin, scores_pos)
    ax2.plot(rec, prec, color=_RED, lw=2, label=f"PR-AUC = {res.pr_auc:.3f}")
    baseline = y_bin.mean()
    ax2.axhline(baseline, color=_AMBER, ls="--", lw=1,
                label=f"Baseline ({baseline:.2f})")
    ax2.set_xlabel("Recall", color="white")
    ax2.set_ylabel("Precisão", color="white")
    ax2.set_title("Curva Precision-Recall", color="white")
    ax2.legend(framealpha=0.3, labelcolor="white")

    plt.tight_layout()
    path = OUTPUT_DIR / f"{prefixo}_roc_pr.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_DARK)
    plt.close(fig)
    logger.info("Salvo: %s", path.name)
    return path


def grafico_features(feat: pd.DataFrame, prefixo: str = "if") -> Path:
    """Boxplots das principais features: fraude vs normal."""
    from features import FEATURE_COLS

    cols_plot = ["sinistros_por_bene", "desvio_severidade",
                 "hhi_beneficiarios", "conc_medico", "pct_obito"]
    cols_plot = [c for c in cols_plot if c in feat.columns]

    fig, axes = plt.subplots(1, len(cols_plot), figsize=(14, 5))
    fig.patch.set_facecolor(_DARK)

    for ax, col in zip(axes, cols_plot):
        ax.set_facecolor("#1A1A2E")
        data_norm  = feat.loc[feat["fraude"] == 0, col].clip(
            feat[col].quantile(0.01), feat[col].quantile(0.99))
        data_fraud = feat.loc[feat["fraude"] == 1, col].clip(
            feat[col].quantile(0.01), feat[col].quantile(0.99))

        ax.boxplot([data_norm, data_fraud],
                   labels=["Normal", "Fraude"],
                   patch_artist=True,
                   boxprops=dict(facecolor=_BLUE, alpha=0.6),
                   medianprops=dict(color=_AMBER, lw=2))
        ax.set_title(col.replace("_", "\n"), color="white", fontsize=8)
        ax.tick_params(colors="white", labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333366")

    fig.suptitle("Distribuição de Features: Normal vs Fraude", color="white", y=1.02)
    plt.tight_layout()
    path = OUTPUT_DIR / f"{prefixo}_features.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_DARK)
    plt.close(fig)
    logger.info("Salvo: %s", path.name)
    return path


def gerar_relatorio_completo(res: ResultadoIF, impacto: dict,
                             feat: pd.DataFrame, y_true: pd.Series,
                             prefixo: str = "if") -> None:
    exibir_painel(res, impacto)
    grafico_scores(res, y_true, prefixo)
    grafico_roc_pr(res, y_true, prefixo)
    grafico_features(feat, prefixo)
    print(f"Graficos salvos em output/\n")
