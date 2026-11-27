# MDDR benchmark — headline results (mean ± SD over 5 seeds)

| Method | Test acc (%) | ECE | OOD AUROC (score) | Err-det AUROC |
|---|---|---|---|---|
| Standard CNN (MSP) | 94.3±0.3 | 0.023±0.003 | 0.649±0.006 | 0.882±0.011 |
| MC-Dropout (MI) | 93.6±0.5 | 0.253±0.007 | 0.430±0.037 | 0.136±0.022 |
| Deep Ensemble (MI) | 94.6±0.2 | 0.023±0.003 | 0.671±0.029 | 0.804±0.027 |
| EDL (u) | 93.3±0.3 | 0.243±0.012 | 0.621±0.008 | 0.854±0.012 |
| MDDR (δe) | — | — | 0.742±0.018 | 0.806±0.019 |
| — MI alone (ablation) | — | — | 0.670±0.029 | — |
| — manifold dist. alone (ablation) | — | — | 0.736±0.000 | — |

| Deployment (test) | Standard | Ensemble | MDDR |
|---|---|---|---|
| Accuracy | 0.943±0.003 | 0.946±0.002 | 0.946±0.002 |
| Agronomic validity | 0.765±0.003 | 0.767±0.000 | 1.000±0.000 |
| Unnecessary actions | 0.057±0.003 | 0.054±0.002 | 0.021±0.003 |
| Missed treatments | 0.002±0.001 | 0.002±0.000 | 0.002±0.000 |
| Escalation rate | 0.000±0.000 | 0.000±0.000 | 0.350±0.032 |
| Top-3 recall | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |
| Escalation precision | — | — | 0.722±0.049 |

| OOD shift set | Standard | Ensemble | MDDR |
|---|---|---|---|
| Accuracy (base classifier) | 0.769±0.008 | 0.774±0.007 | 0.774±0.007 |
| Incorrect autonomous actions | 0.231±0.008 | 0.226±0.007 | 0.094±0.007 |
| Escalation rate | — | — | 0.407±0.018 |
| Escalation precision | — | — | 0.904±0.023 |
| Agronomic validity | — | — | 1.000±0.000 |

| Noise audit (20% label flip) | precision@100 |
|---|---|
| MDDR doubt-guided | 0.281±0.031 |
| Random baseline | 0.106±0.033 |

| Statistical test (MDDR vs baseline, 5 seeds) | W | p | Holm p | Cliff δ |
|---|---|---|---|---|
| ood_auroc_mddr_vs_ens | 0.0 | 0.002 | 0.008 | 1.00 |
| ood_auroc_mddr_vs_msp | 0.0 | 0.002 | 0.006 | 1.00 |
| unnecessary_mddr_vs_std | 0.0 | 0.002 | 0.004 | -1.00 |
| validity_mddr_vs_std | 0.0 | 0.002 | 0.002 | 1.00 |
