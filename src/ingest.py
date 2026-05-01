"""
Carga e consolidação dos 4 CSVs do Healthcare Provider Fraud Detection.

Join final: sinistros (inpatient + outpatient) enriquecidos com dados
de beneficiário e label de fraude por prestador.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def carregar() -> dict[str, pd.DataFrame]:
    """
    Carrega e faz join dos 4 arquivos do dataset.

    Returns:
        dict com chaves:
            claims    — todos os sinistros com features básicas
            providers — DataFrame por prestador com label de fraude
    """
    labels   = _ler("train_labels.csv")
    bene     = _ler("beneficiary.csv")
    inpat    = _ler("inpatient.csv")
    outpat   = _ler("outpatient.csv")

    # Padronizar coluna de tipo
    inpat["tipo"]  = "inpatient"
    outpat["tipo"] = "outpatient"

    # Unificar colunas comuns
    cols_comuns = [
        "BeneID", "ClaimID", "ClaimStartDt", "ClaimEndDt",
        "Provider", "InscClaimAmtReimbursed",
        "AttendingPhysician", "tipo",
    ]
    claims = pd.concat(
        [inpat[cols_comuns], outpat[cols_comuns]],
        ignore_index=True,
    )

    # Datas
    for col in ["ClaimStartDt", "ClaimEndDt"]:
        claims[col] = pd.to_datetime(claims[col], errors="coerce")

    claims["dias_internacao"] = (
        (claims["ClaimEndDt"] - claims["ClaimStartDt"]).dt.days.clip(lower=0)
    )

    # Join com beneficiário
    bene_cols = [
        "BeneID", "DOB", "DOD", "Gender", "Race",
        "RenalDiseaseIndicator",
        "IPAnnualReimbursementAmt", "OPAnnualReimbursementAmt",
    ]
    bene_sel = bene[[c for c in bene_cols if c in bene.columns]].copy()
    bene_sel["DOB"] = pd.to_datetime(bene_sel["DOB"], errors="coerce")
    bene_sel["DOD"] = pd.to_datetime(bene_sel["DOD"], errors="coerce")
    bene_sel["obito"] = bene_sel["DOD"].notna().astype("int8")

    claims = claims.merge(bene_sel, on="BeneID", how="left")

    # Normalizar label de fraude
    labels["fraude"] = (labels["PotentialFraud"] == "Yes").astype("int8")
    claims = claims.merge(labels[["Provider", "fraude"]], on="Provider", how="left")

    providers = labels.copy()
    providers["fraude"] = (providers["PotentialFraud"] == "Yes").astype("int8")

    logger.info(
        "Dataset consolidado: %d sinistros | %d prestadores | %.1f%% fraude",
        len(claims),
        len(providers),
        providers["fraude"].mean() * 100,
    )
    return {"claims": claims, "providers": providers}


def _ler(nome: str) -> pd.DataFrame:
    path = DATA_DIR / nome
    if not path.exists():
        raise FileNotFoundError(
            f"{nome} não encontrado em data/.\n"
            "Execute: kaggle datasets download -d rohitrox/healthcare-provider-fraud-detection-analysis"
        )
    df = pd.read_csv(path, low_memory=False)
    logger.info("Lido %s: %d linhas", nome, len(df))
    return df


def resumo(dados: dict) -> None:
    claims    = dados["claims"]
    providers = dados["providers"]
    print(f"\n{'─'*56}")
    print(f"  Healthcare Provider Fraud Detection")
    print(f"{'─'*56}")
    print(f"  Sinistros  : {len(claims):>10,}  (inpat + outpat)")
    print(f"  Prestadores: {len(providers):>10,}")
    print(f"  Fraude     : {providers['fraude'].sum():>10,}  "
          f"({providers['fraude'].mean():.1%})")
    print(f"  Reembolso  : ${claims['InscClaimAmtReimbursed'].sum()/1e6:>8.1f}M total")
    print(f"{'─'*56}\n")
