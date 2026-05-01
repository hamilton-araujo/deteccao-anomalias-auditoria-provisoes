"""
CLI — Detecção de Anomalias e Auditoria de Provisões.

Exemplos:
    python src/main.py
    python src/main.py --contamination 0.12 --n-estimators 300
    python src/main.py --no-report
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Isolation Forest para deteccao de fraude em prestadores de saude.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--contamination", type=float, default=None,
                   help="Proporcao esperada de anomalias (padrao: calibrado pelo label real).")
    p.add_argument("--n-estimators", type=int, default=200,
                   help="Numero de arvores do Isolation Forest.")
    p.add_argument("--fator-provisao", type=float, default=0.35,
                   help="Fator PPNG = reembolso × fator (proporcao pendente).")
    p.add_argument("--no-report", action="store_true",
                   help="Suprimir graficos.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def _validar(args) -> None:
    if args.contamination is not None and not 0 < args.contamination < 0.5:
        print("Erro: --contamination deve estar em (0, 0.5).", file=sys.stderr)
        sys.exit(1)
    if args.n_estimators < 10:
        print("Erro: --n-estimators deve ser >= 10.", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    _validar(args)

    import ingest
    import features as feat_mod
    import model as mdl
    import audit as aud
    import report

    OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"\n{'━'*52}")
    print(f"  Deteccao de Anomalias — Healthcare Fraud")
    print(f"{'━'*52}")

    print("\n[1/5] Carregando dataset Kaggle...")
    dados = ingest.carregar()
    ingest.resumo(dados)
    claims    = dados["claims"]
    providers = dados["providers"]

    print("[2/5] Construindo features por prestador...")
    feat = feat_mod.construir(claims)

    print("[3/5] Treinando Isolation Forest...")
    X_scaled, _ = feat_mod.escalonar(feat)
    y_true = feat["fraude"]

    contamination = args.contamination if args.contamination else "auto"
    resultado = mdl.ajustar(
        X_scaled, y_true,
        contamination=contamination,
        n_estimators=args.n_estimators,
    )

    print("[4/5] Gerando audit trail e calculando impacto PPNG...")
    audit_df = aud.gerar_audit_trail(feat, resultado, claims)
    impacto  = aud.calcular_impacto_ppng(audit_df, args.fator_provisao)
    aud.exportar(audit_df)

    print("[5/5] Gerando relatorio...")
    if not args.no_report:
        report.gerar_relatorio_completo(resultado, impacto, feat, y_true)
    else:
        report.exibir_painel(resultado, impacto)

    resultado.scores_df = audit_df  # para testes
    import pandas as pd
    pd.DataFrame({
        "provider":      audit_df.index,
        "anomaly_score": resultado.scores,
        "flag":          resultado.flags,
        "fraude_real":   y_true.values,
    }).to_csv(OUTPUT_DIR / "scores_prestadores.csv", index=False)
    print("[OK] scores_prestadores.csv exportado.")


if __name__ == "__main__":
    main()
