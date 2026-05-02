"""
Relatório executivo do Comitê de Antifraude.

Por que existe:
    Compliance precisa da lista trimestral: quem auditar, quem bloquear,
    qual o ROI estimado da operação. Este pipeline consolida ensemble
    de detectores + calibração econômica + tiers operacionais em um
    único markdown com decisão final.

Saídas:
    - relatorio_antifraude.md       # Briefing comitê com decisão
    - multidetector_roc.png         # ROC por detector + ensemble
    - calibracao_economica.png      # Custo total vs threshold
    - tiers_pizza.png               # Distribuição PERMITIR/AUDITAR/BLOQUEAR
"""

import io
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ingest
import features as feat_mod
from src.multi_detector import detectar
from src.economic_calibration import calibrar
from src.provider_tiers import classificar, estatisticas_por_tier

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CORES_TIER = {"PERMITIR": "#27ae60", "AUDITAR": "#f39c12", "BLOQUEAR": "#c0392b"}


def _grafico_roc(multi, y_true, out: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for nome, scores in [
        ("Isolation Forest", multi.iforest_scores),
        ("LOF", multi.lof_scores),
        ("One-Class SVM", multi.ocsvm_scores),
        ("Ensemble (rank-mean)", multi.score_ensemble),
    ]:
        try:
            fpr, tpr, _ = roc_curve(y_true, scores)
            auc = multi.roc_auc.get(nome.split()[0].lower().replace("(", "").replace(",", ""), float("nan"))
            label = f"{nome} (AUC={auc:.3f})" if not np.isnan(auc) else nome
            ax.plot(fpr, tpr, lw=2, label=label)
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC — Multi-Detector Ensemble")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_calibracao(scores, y_true, calib, custo_fp, custo_fn, out: Path):
    thresholds = np.quantile(scores, np.linspace(0, 1, 100))
    custos = []
    for t in thresholds:
        flag = (scores >= t).astype(int)
        fp = int(((flag == 1) & (y_true == 0)).sum())
        fn = int(((flag == 0) & (y_true == 1)).sum())
        custos.append(fp * custo_fp + fn * custo_fn)
    custos = np.array(custos) / 1e6

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, custos, lw=2, color="#3498db")
    ax.axvline(calib.threshold_otimo, color="red", lw=2,
               label=f"Threshold ótimo = {calib.threshold_otimo:.3f}")
    ax.scatter([calib.threshold_otimo], [calib.custo_minimo / 1e6],
               color="red", s=100, zorder=5)
    ax.set_xlabel("Threshold (score ensemble)")
    ax.set_ylabel("Custo Total Esperado (R$ M)")
    ax.set_title(f"Calibração Econômica — Custo FP=R${custo_fp:,.0f}, FN=R${custo_fn:,.0f}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_tiers(df_tiers: pd.DataFrame, out: Path):
    counts = df_tiers["tier"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.pie(counts.values, labels=counts.index,
           colors=[CORES_TIER[t] for t in counts.index],
           autopct=lambda p: f"{p:.1f}% ({int(p * sum(counts.values) / 100)})",
           startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
    ax.set_title(f"Tiers Operacionais — {len(df_tiers)} prestadores")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _gerar_markdown(multi, calib, df_tiers, n_total, n_fraudes, out: Path):
    counts = df_tiers["tier"].value_counts()
    lines = [
        "# Comitê de Antifraude — Relatório Trimestral",
        "",
        "## Sumário Executivo",
        "",
        f"- **Prestadores analisados:** {n_total:,}",
        f"- **Fraudes confirmadas (label):** {n_fraudes:,} ({n_fraudes/n_total*100:.1f}%)",
        f"- **Bloquear imediatamente:** {counts.get('BLOQUEAR', 0):,}",
        f"- **Auditar (próx 30 dias):** {counts.get('AUDITAR', 0):,}",
        f"- **Permitir pagamento:** {counts.get('PERMITIR', 0):,}",
        "",
        "![Tiers](tiers_pizza.png)",
        "",
        "---",
        "",
        "## 1. Multi-Detector Ensemble",
        "",
        "Três detectores não-supervisionados combinados via rank-mean:",
        "",
        "| Detector | ROC-AUC | PR-AUC |",
        "|---|---|---|",
    ]
    for nome in ["iforest", "lof", "ocsvm", "ensemble"]:
        roc = multi.roc_auc.get(nome, float("nan"))
        pr = multi.pr_auc.get(nome, float("nan"))
        lines.append(f"| {nome.upper()} | {roc:.3f} | {pr:.3f} |")

    lines += [
        "",
        "![ROC](multidetector_roc.png)",
        "",
        "## 2. Calibração Econômica",
        "",
        f"- **Custo Falso Positivo (auditoria desnecessária):** R$ {5_000:,.0f}/caso",
        f"- **Custo Falso Negativo (leakage médio):** R$ {250_000:,.0f}/caso",
        f"- **Threshold ótimo:** {calib.threshold_otimo:.3f}",
        f"- **Casos a auditar:** {calib.n_auditar}",
        "",
        "| Estratégia | Custo Total |",
        "|---|---|",
        f"| Auditar todos | R$ {calib.custo_audit_todos/1e6:.2f}M |",
        f"| Auditar nenhum | R$ {calib.custo_audit_nenhum/1e6:.2f}M |",
        f"| **Modelo (threshold ótimo)** | **R$ {calib.custo_minimo/1e6:.2f}M** |",
        f"| **Economia vs. status quo** | **R$ {calib.economia_modelo/1e6:.2f}M** |",
        "",
        "**Matriz de Confusão (threshold ótimo):**",
        "",
        f"- True Positives (fraudes detectadas): {calib.tp}",
        f"- False Positives (auditorias desnecessárias): {calib.fp}",
        f"- True Negatives (corretamente liberados): {calib.tn}",
        f"- False Negatives (fraudes não detectadas): {calib.fn}",
        "",
        "![Calibração](calibracao_economica.png)",
        "",
        "## 3. Tiers Operacionais",
        "",
        "| Tier | Critério | Ação |",
        "|---|---|---|",
        "| 🟢 PERMITIR | Score < auditar_t | Pagamento liberado |",
        "| 🟡 AUDITAR | Score ≥ auditar_t (calibrado) | Investigação 30 dias |",
        "| 🔴 BLOQUEAR | Score ≥ p99 | Suspensão imediata + apuração |",
        "",
        "---",
        "",
        "## Metodologia",
        "",
        "- **Isolation Forest**: isolamento por partição aleatória (path length curto = anômalo).",
        "- **Local Outlier Factor**: densidade local relativa aos k-vizinhos.",
        "- **One-Class SVM**: fronteira RBF em torno dos pontos normais.",
        "- **Ensemble**: rank-mean dos 3 detectores (mais robusto que voting binário).",
        "- **Calibração econômica**: minimiza E[Custo] = FP·C_FP + FN·C_FN sobre 200 thresholds.",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    logger.info("Carregando dataset...")
    dados = ingest.carregar()
    feat = feat_mod.construir(dados["claims"])

    X, _ = feat_mod.escalonar(feat)
    y = feat["fraude"].values

    logger.info("Rodando ensemble (IF + LOF + OC-SVM)...")
    multi = detectar(X, y, contamination=0.10)

    logger.info("Calibrando threshold económico...")
    calib = calibrar(multi.score_ensemble, y,
                     custo_fp=5_000.0, custo_fn=250_000.0)

    logger.info("Classificando em tiers...")
    df_score = pd.DataFrame({
        "provider": feat.index,
        "score_ensemble": multi.score_ensemble,
        "fraude_real": y,
    })
    df_tiers = classificar(df_score,
                           threshold_auditar=calib.threshold_otimo,
                           quantil_bloquear=0.99)
    df_tiers.to_csv(OUTPUT_DIR / "tiers_prestadores.csv", index=False)

    # Gráficos + markdown
    _grafico_roc(multi, y, OUTPUT_DIR / "multidetector_roc.png")
    _grafico_calibracao(multi.score_ensemble, y, calib, 5_000, 250_000,
                        OUTPUT_DIR / "calibracao_economica.png")
    _grafico_tiers(df_tiers, OUTPUT_DIR / "tiers_pizza.png")
    _gerar_markdown(multi, calib, df_tiers, len(y), int(y.sum()),
                    OUTPUT_DIR / "relatorio_antifraude.md")

    counts = df_tiers["tier"].value_counts()
    print(f"\n{'═'*60}")
    print("  COMITÊ DE ANTIFRAUDE — RELATÓRIO TRIMESTRAL")
    print(f"{'═'*60}")
    print(f"  Prestadores analisados   {len(y):,}")
    print(f"  Fraudes (label)          {int(y.sum()):,}")
    print(f"  ROC-AUC ensemble         {multi.roc_auc.get('ensemble', float('nan')):.3f}")
    print(f"{'═'*60}")
    print(f"  🟢 PERMITIR              {counts.get('PERMITIR', 0):>6,}")
    print(f"  🟡 AUDITAR               {counts.get('AUDITAR', 0):>6,}")
    print(f"  🔴 BLOQUEAR              {counts.get('BLOQUEAR', 0):>6,}")
    print(f"{'═'*60}")
    print(f"  Threshold ótimo          {calib.threshold_otimo:.3f}")
    print(f"  Custo modelo             R$ {calib.custo_minimo/1e6:.2f} M")
    print(f"  Economia vs. status quo  R$ {calib.economia_modelo/1e6:.2f} M")
    print(f"{'═'*60}\n")
    print(f"Relatório salvo: {OUTPUT_DIR}/relatorio_antifraude.md\n")


if __name__ == "__main__":
    main()
