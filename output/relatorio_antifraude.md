# Comitê de Antifraude — Relatório Trimestral

## Sumário Executivo

- **Prestadores analisados:** 5,410
- **Fraudes confirmadas (label):** 506 (9.4%)
- **Bloquear imediatamente:** 55
- **Auditar (próx 30 dias):** 4,240
- **Permitir pagamento:** 1,115

![Tiers](tiers_pizza.png)

---

## 1. Multi-Detector Ensemble

Três detectores não-supervisionados combinados via rank-mean:

| Detector | ROC-AUC | PR-AUC |
|---|---|---|
| IFOREST | 0.851 | 0.357 |
| LOF | 0.583 | 0.110 |
| OCSVM | 0.602 | 0.186 |
| ENSEMBLE | 0.741 | 0.222 |

![ROC](multidetector_roc.png)

## 2. Calibração Econômica

- **Custo Falso Positivo (auditoria desnecessária):** R$ 5,000/caso
- **Custo Falso Negativo (leakage médio):** R$ 250,000/caso
- **Threshold ótimo:** 0.327
- **Casos a auditar:** 4295

| Estratégia | Custo Total |
|---|---|
| Auditar todos | R$ 24.52M |
| Auditar nenhum | R$ 126.50M |
| **Modelo (threshold ótimo)** | **R$ 22.00M** |
| **Economia vs. status quo** | **R$ 2.52M** |

**Matriz de Confusão (threshold ótimo):**

- True Positives (fraudes detectadas): 494
- False Positives (auditorias desnecessárias): 3801
- True Negatives (corretamente liberados): 1103
- False Negatives (fraudes não detectadas): 12

![Calibração](calibracao_economica.png)

## 3. Tiers Operacionais

| Tier | Critério | Ação |
|---|---|---|
| 🟢 PERMITIR | Score < auditar_t | Pagamento liberado |
| 🟡 AUDITAR | Score ≥ auditar_t (calibrado) | Investigação 30 dias |
| 🔴 BLOQUEAR | Score ≥ p99 | Suspensão imediata + apuração |

---

## Metodologia

- **Isolation Forest**: isolamento por partição aleatória (path length curto = anômalo).
- **Local Outlier Factor**: densidade local relativa aos k-vizinhos.
- **One-Class SVM**: fronteira RBF em torno dos pontos normais.
- **Ensemble**: rank-mean dos 3 detectores (mais robusto que voting binário).
- **Calibração econômica**: minimiza E[Custo] = FP·C_FP + FN·C_FN sobre 200 thresholds.