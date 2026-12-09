# Claim 3b, ADR 0004: pass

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
| zest_vs_sklearn | iris | CA | 0.9527 | 0.9507 | +0.0020 | [+0.0001, +0.0039] | 0.02 | equivalent |
| zest_vs_sklearn | iris | AUC | 0.9955 | 0.9958 | -0.0002 | [-0.0006, +0.0002] | 0.01 | equivalent |
| zest_vs_sklearn | iris | LogLoss | 0.1072 | 0.1057 | +0.0015 |  |  | reported only |
| zest_vs_sklearn | iris | Brier | 0.0677 | 0.0670 | +0.0008 |  |  | reported only |
| zest_vs_sklearn | wine | CA | 0.9876 | 0.9865 | +0.0011 | [-0.0029, +0.0051] | 0.02 | equivalent |
| zest_vs_sklearn | wine | AUC | 0.9998 | 0.9996 | +0.0001 | [+0.0000, +0.0003] | 0.01 | equivalent |
| zest_vs_sklearn | wine | LogLoss | 0.1368 | 0.1368 | +0.0001 |  |  | reported only |
| zest_vs_sklearn | wine | Brier | 0.0533 | 0.0537 | -0.0004 |  |  | reported only |
| zest_vs_sklearn | heart_disease | CA | 0.8053 | 0.8099 | -0.0046 | [-0.0133, +0.0041] | 0.02 | equivalent |
| zest_vs_sklearn | heart_disease | AUC | 0.8862 | 0.8872 | -0.0010 | [-0.0031, +0.0011] | 0.01 | equivalent |
| zest_vs_sklearn | heart_disease | LogLoss | 0.5266 | 0.4893 | +0.0373 |  |  | reported only |
| zest_vs_sklearn | heart_disease | Brier | 0.2738 | 0.2711 | +0.0026 |  |  | reported only |
