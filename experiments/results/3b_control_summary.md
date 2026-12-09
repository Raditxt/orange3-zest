# Claim 3b, ADR 0004: control passed

M = 100, n_min = 2, K = {'iris': 2, 'wine': 3, 'heart_disease': 5}, 10 x stratified 10-fold CV (random_state = r), model seed 100*r + fold (control: + 1000). Difference = A - B per repetition; 90% CI = mean +- t(0.95; 9) * s / sqrt(10).

| Comparison | Dataset | Metric | Mean A | Mean B | Mean diff | 90% CI | delta | Status |
|---|---|---|---|---|---|---|---|---|
| control | iris | CA | 0.9513 | 0.9507 | +0.0007 | [-0.0006, +0.0019] | 0.02 | equivalent |
| control | iris | AUC | 0.9958 | 0.9958 | +0.0000 | [-0.0004, +0.0005] | 0.01 | equivalent |
| control | iris | LogLoss | 0.1045 | 0.1057 | -0.0011 |  |  | reported only |
| control | iris | Brier | 0.0663 | 0.0670 | -0.0006 |  |  | reported only |
| control | wine | CA | 0.9893 | 0.9865 | +0.0028 | [-0.0007, +0.0063] | 0.02 | equivalent |
| control | wine | AUC | 0.9998 | 0.9996 | +0.0001 | [+0.0000, +0.0002] | 0.01 | equivalent |
| control | wine | LogLoss | 0.1365 | 0.1368 | -0.0002 |  |  | reported only |
| control | wine | Brier | 0.0535 | 0.0537 | -0.0002 |  |  | reported only |
| control | heart_disease | CA | 0.8086 | 0.8099 | -0.0013 | [-0.0072, +0.0045] | 0.02 | equivalent |
| control | heart_disease | AUC | 0.8862 | 0.8872 | -0.0011 | [-0.0034, +0.0012] | 0.01 | equivalent |
| control | heart_disease | LogLoss | 0.4614 | 0.4893 | -0.0279 |  |  | reported only |
| control | heart_disease | Brier | 0.2719 | 0.2711 | +0.0008 |  |  | reported only |
