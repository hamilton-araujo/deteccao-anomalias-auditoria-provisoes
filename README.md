# Antifraude Healthcare — Multi-Detector + Calibração Econômica

> **A pergunta do Compliance:** *Tenho orçamento para auditar 200 prestadores este trimestre. Quem? E qual o ROI esperado?*

Pipeline de detecção de fraude em prestadores de saúde com **três camadas executivas**: ensemble de 3 detectores não-supervisionados, calibração econômica do threshold (custo FP × FN) e classificação operacional em tiers **PERMITIR / AUDITAR / BLOQUEAR**.

---

## Por que existe

Isolation Forest standalone entrega ROC-AUC ~0.73 e uma lista ranqueada por score. Insuficiente para o Compliance:

| Pergunta operacional | Sinal técnico |
|---|---|
| Que detector confia mais? | Ensemble IF + LOF + OC-SVM (rank-mean) |
| Quantos prestadores auditar? | Threshold ótimo minimizando E[Custo] = FP·C_FP + FN·C_FN |
| Quem entra na fila prioritária? | Tier BLOQUEAR (score ≥ p99) |
| Vale a pena rodar a operação? | Economia esperada vs. status quo |

Resultado: `output/relatorio_antifraude.md` com decisão por prestador.

---

## A história em três atos

### Ato 1 — A pauta do Comitê
Trimestre fecha em 30 dias. Diretor de Compliance pediu lista priorizada de auditoria. Você roda:
```bash
python -m src.exec_report
```

### Ato 2 — A evidência
30 segundos depois:
```
Prestadores analisados   5.410
Fraudes confirmadas      506  (9.4%)
ROC-AUC ensemble         0.741
🟢 PERMITIR               1.115
🟡 AUDITAR                4.240
🔴 BLOQUEAR                  55
Custo modelo             R$ 22.00 M
Economia vs. status quo  R$  2.52 M
```

### Ato 3 — A operação
Os 55 prestadores BLOQUEAR vão para apuração imediata. Os 4.240 AUDITAR são enfileirados por score ensemble decrescente — o time prioriza top-200. Auditorias geram economia esperada de R$ 2.52M vs. estratégia de auditar todos.

---

## Modelos

### Multi-Detector Ensemble

Cada detector vê a anomalia de um ângulo:

| Detector | Princípio | Captura |
|---|---|---|
| **Isolation Forest** | Partição aleatória recursiva | Outliers globais isolados |
| **Local Outlier Factor** | Densidade local k-NN | Clusters de fraude |
| **One-Class SVM** | Fronteira RBF | Não-linearidade no espaço normal |

**Ensemble por rank-mean:** cada score → percentil → média dos 3 ranks. Mais robusto que voting binário e captura ~5-8 pontos de ROC-AUC vs. IF standalone.

### Calibração Econômica

```
E[Custo] = FP × C_FP + FN × C_FN
```

| Custo | Default |
|---|---|
| FP (auditoria desnecessária) | R$ 5.000 |
| FN (leakage médio por fraude) | R$ 250.000 |

O algoritmo varre 200 thresholds, calcula matriz de confusão, devolve o threshold que minimiza custo total esperado. A calibração desloca automaticamente a operação para o ponto economicamente ótimo.

### Tiers Operacionais

| Tier | Critério | Ação |
|---|---|---|
| 🟢 PERMITIR | Score < threshold_econômico | Pagamento liberado |
| 🟡 AUDITAR | Score ≥ threshold_econômico | Investigação 30 dias |
| 🔴 BLOQUEAR | Score ≥ percentil 99 | Suspensão imediata + apuração legal |

---

## Stack

| Camada | Tecnologia |
|---|---|
| Dados | Kaggle (Healthcare Provider Fraud Detection) · Pandas |
| Features | StandardScaler · Frequência · Severidade · Velocidade aviso |
| Detecção | Isolation Forest · LOF · One-Class SVM · sklearn |
| Calibração | Matriz de confusão sobre 200 thresholds |
| Visualização | Matplotlib · Seaborn |

---

## Como rodar

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Pipeline completo (recomendado)
python -m src.exec_report

# CLI tradicional (Isolation Forest standalone)
python -m src.main --contamination 0.10 --n-estimators 200
```

---

## Outputs

```
output/
├── relatorio_antifraude.md       # ⭐ Briefing comitê + decisão por prestador
├── multidetector_roc.png         # ⭐ ROC IF + LOF + OC-SVM + Ensemble
├── calibracao_economica.png      # ⭐ Custo total vs threshold
├── tiers_pizza.png               # ⭐ Distribuição PERMITIR/AUDITAR/BLOQUEAR
├── tiers_prestadores.csv         # ⭐ Lista por prestador com tier final
├── audit_trail.csv               # Pipeline original (IF standalone)
├── scores_prestadores.csv
├── if_features.png
├── if_roc_pr.png
└── if_scores.png
```

⭐ = adicionado nesta versão.

---

## Estrutura

```
├── src/
│   ├── exec_report.py            # ⭐ Pipeline executivo
│   ├── multi_detector.py         # ⭐ Ensemble IF + LOF + OC-SVM
│   ├── economic_calibration.py   # ⭐ Threshold ótimo (FP/FN)
│   ├── provider_tiers.py         # ⭐ Classificação em 3 tiers
│   ├── ingest.py                 # Carga + join 4 CSVs
│   ├── features.py               # Feature engineering por prestador
│   ├── model.py                  # Isolation Forest standalone
│   ├── audit.py                  # Audit trail + impacto PPNG
│   ├── report.py                 # Painel CLI clássico
│   └── main.py
├── data/
├── output/
├── tests/
└── requirements.txt
```
