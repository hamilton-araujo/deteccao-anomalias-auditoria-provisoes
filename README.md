# Detecção de Anomalias e Auditoria Quantitativa de Provisões (IBNR/PPNG)

Pipeline de Machine Learning não supervisionado para identificar prestadores de saúde fraudulentos e vazamentos de caixa (*leakage*) que distorcem o cálculo das provisões técnicas.

## Dataset

**Healthcare Provider Fraud Detection** — Kaggle (`rohitrox/healthcare-provider-fraud-detection-analysis`)

| Arquivo | Registros | Descrição |
|---|---|---|
| train_labels.csv | 5.410 | Prestadores + flag PotentialFraud |
| beneficiary.csv | 138.556 | Dados demográficos e condições crônicas |
| inpatient.csv | 40.474 | Sinistros hospitalares |
| outpatient.csv | 517.737 | Sinistros ambulatoriais |

```bash
kaggle datasets download -d rohitrox/healthcare-provider-fraud-detection-analysis
```

## Stack

| Camada | Tecnologia |
|---|---|
| Dados | Pandas · NumPy |
| Escalonamento | StandardScaler (scikit-learn) |
| Anomalias | Isolation Forest (scikit-learn) |
| Avaliação | ROC-AUC · Precision-Recall · F1 |
| Visualização | Matplotlib · Seaborn |

## Pipeline

```
Ingestão (4 CSVs) 
  → Feature Engineering por Prestador
      → Frequência de Faturamento
      → Desvio de Severidade (vs média do procedimento)
      → Velocidade de Aviso (dias ClaimStart → ClaimEnd)
      → Concentração de Beneficiários
  → StandardScaler (média 0, variância 1)
  → Isolation Forest (n_estimators=200, contamination=auto)
  → Separação Large Losses legítimos
  → Audit Trail CSV com flags e scores
  → Cruzamento com PPNG (provisões flagadas)
```

## Isolation Forest

Isola anomalias por partições aleatórias recursivas. Anomalias requerem **menos cortes** para serem isoladas → path length curto → anomaly score alto.

```
score ∈ [-1, 1]:  -1 = anomalia  |  +1 = normal
contamination: proporção esperada de fraudes no portfólio
```

## Saída

```
══════════════════════════════════════════════
  AUDITORIA — ISOLATION FOREST
  Prestadores analisados : 5.410
  Anomalias detectadas   :   498  (9.2%)
══════════════════════════════════════════════
  ROC-AUC      :  0.731
  Precisão     :  0.512
  Recall       :  0.681
  F1-Score     :  0.584
══════════════════════════════════════════════
  PPNG impactada por fraude: $142.3M
  Large Losses separados   :    23
══════════════════════════════════════════════
```

## Estrutura

```
├── src/
│   ├── ingest.py       # Carga e join dos 4 CSVs
│   ├── features.py     # Feature engineering por prestador
│   ├── model.py        # Isolation Forest + calibração
│   ├── audit.py        # Audit trail + PPNG cruzamento
│   ├── report.py       # Painel CLI + gráficos
│   └── main.py         # CLI argparse
├── data/
├── output/
├── tests/
├── requirements.txt
└── README.md
```
