"""Testes do pipeline de detecção de anomalias."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ingest import carregar
from features import construir, escalonar, FEATURE_COLS
from model import ajustar
from audit import gerar_audit_trail, calcular_impacto_ppng


@pytest.fixture(scope="module")
def dados():
    return carregar()


@pytest.fixture(scope="module")
def feat(dados):
    return construir(dados["claims"])


@pytest.fixture(scope="module")
def modelo(feat):
    X, _ = escalonar(feat)
    y = feat["fraude"]
    return ajustar(X, y, n_estimators=50, random_state=42), X, feat


class TestFeatures:
    def test_shape_correto(self, feat):
        assert len(feat) > 0
        assert "fraude" in feat.columns

    def test_sem_nan_nas_features(self, feat):
        cols = [c for c in FEATURE_COLS if c in feat.columns]
        assert feat[cols].isna().sum().sum() == 0

    def test_n_sinistros_positivo(self, feat):
        assert (feat["n_sinistros"] > 0).all()

    def test_hhi_entre_0_e_1(self, feat):
        assert feat["hhi_beneficiarios"].between(0, 1).all()

    def test_escalonamento_media_zero(self, feat):
        X, _ = escalonar(feat)
        assert abs(X.mean()) < 0.1

    def test_escalonamento_std_um(self, feat):
        X, _ = escalonar(feat)
        assert abs(X.std() - 1.0) < 0.1


class TestIsolationForest:
    def test_flags_apenas_binarios(self, modelo):
        res, _, _ = modelo
        assert set(res.flags).issubset({-1, 1})

    def test_n_anomalias_positivo(self, modelo):
        res, _, _ = modelo
        assert res.n_anomalias > 0

    def test_n_anomalias_menor_total(self, modelo):
        res, X, _ = modelo
        assert res.n_anomalias < len(X)

    def test_roc_auc_acima_random(self, modelo):
        """ROC-AUC deve ser > 0.5 (melhor que aleatório)."""
        res, _, _ = modelo
        assert res.roc_auc > 0.5, f"ROC-AUC abaixo de 0.5: {res.roc_auc:.3f}"

    def test_scores_shape_correto(self, modelo, feat):
        res, _, _ = modelo
        assert len(res.scores) == len(feat)

    def test_scores_negativos_sao_anomalias(self, modelo):
        """Scores mais baixos devem corresponder a flags -1."""
        res, _, _ = modelo
        limiar = np.percentile(res.scores, res.contamination * 100
                               if not np.isnan(res.contamination) else 10)
        mask_baixo  = res.scores < limiar
        mask_anomal = res.flags == -1
        # Alta sobreposição esperada
        overlap = (mask_baixo & mask_anomal).sum() / max(mask_anomal.sum(), 1)
        assert overlap > 0.5

    def test_reproducibilidade(self, feat):
        X, _ = escalonar(feat)
        y = feat["fraude"]
        r1 = ajustar(X, y, n_estimators=50, random_state=7)
        r2 = ajustar(X, y, n_estimators=50, random_state=7)
        np.testing.assert_array_equal(r1.flags, r2.flags)


class TestAudit:
    def test_audit_trail_gerado(self, modelo, dados):
        res, _, feat = modelo
        audit = gerar_audit_trail(feat, res, dados["claims"])
        assert len(audit) == len(feat)
        assert "flag_anomalia" in audit.columns
        assert "anomaly_score" in audit.columns

    def test_ppng_em_risco_positivo(self, modelo, dados):
        res, _, feat = modelo
        audit = gerar_audit_trail(feat, res, dados["claims"])
        impacto = calcular_impacto_ppng(audit)
        assert impacto["ppng_em_risco_fraude"] > 0

    def test_ppng_em_risco_menor_que_total(self, modelo, dados):
        res, _, feat = modelo
        audit = gerar_audit_trail(feat, res, dados["claims"])
        impacto = calcular_impacto_ppng(audit)
        assert impacto["ppng_em_risco_fraude"] <= impacto["ppng_total_estimado"]

    def test_pct_impacto_entre_0_e_1(self, modelo, dados):
        res, _, feat = modelo
        audit = gerar_audit_trail(feat, res, dados["claims"])
        impacto = calcular_impacto_ppng(audit)
        assert 0 <= impacto["pct_ppng_impactado"] <= 1
