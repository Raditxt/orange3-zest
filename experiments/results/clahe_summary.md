# CLAHE and HE vs original images

CA in percent, difference = B - A in percentage points. Gained: wrong in A and right in B; lost: the reverse. p: exact two-sided McNemar test, not corrected for multiple comparisons. Setup: see [the experiments README](../README.md).

| Dataset | Classes | n | A | B | CA A | CA B | Diff | Gained | Lost | p |
|---|---|---|---|---|---|---|---|---|---|---|
| APTOS 2019 | 5 | 3662 | original | HE | 75.42 | 72.17 | -3.25 | 336 | 455 | 2.63e-05 |
| APTOS 2019 | 5 | 3662 | original | CLAHE | 75.42 | 74.96 | -0.46 | 332 | 349 | 0.54 |
| APTOS 2019 | 5 | 3662 | HE | CLAHE | 72.17 | 74.96 | +2.79 | 430 | 328 | 0.000239 |
| APTOS 2019 | 2 | 3662 | original | HE | 96.10 | 95.28 | -0.82 | 87 | 117 | 0.0421 |
| APTOS 2019 | 2 | 3662 | original | CLAHE | 96.10 | 96.15 | +0.05 | 73 | 71 | 0.934 |
| APTOS 2019 | 2 | 3662 | HE | CLAHE | 95.28 | 96.15 | +0.87 | 116 | 84 | 0.0281 |
| DDR | 5 | 12522 | original | HE | 69.74 | 69.91 | +0.17 | 1333 | 1312 | 0.697 |
| DDR | 5 | 12522 | original | CLAHE | 69.74 | 70.72 | +0.98 | 1160 | 1037 | 0.00923 |
| DDR | 5 | 12522 | HE | CLAHE | 69.91 | 70.72 | +0.81 | 1255 | 1153 | 0.0395 |
| DDR | 2 | 12522 | original | HE | 79.73 | 80.51 | +0.78 | 1155 | 1057 | 0.0391 |
| DDR | 2 | 12522 | original | CLAHE | 79.73 | 80.19 | +0.46 | 939 | 881 | 0.182 |
| DDR | 2 | 12522 | HE | CLAHE | 80.51 | 80.19 | -0.32 | 950 | 990 | 0.376 |
| Messidor-2 | 5 | 1744 | original | HE | 53.84 | 56.25 | +2.41 | 302 | 260 | 0.0836 |
| Messidor-2 | 5 | 1744 | original | CLAHE | 53.84 | 56.48 | +2.64 | 256 | 210 | 0.037 |
| Messidor-2 | 5 | 1744 | HE | CLAHE | 56.25 | 56.48 | +0.23 | 269 | 265 | 0.897 |
| Messidor-2 | 2 | 1744 | original | HE | 65.14 | 70.24 | +5.10 | 327 | 238 | 0.000208 |
| Messidor-2 | 2 | 1744 | original | CLAHE | 65.14 | 69.21 | +4.07 | 259 | 188 | 0.00091 |
| Messidor-2 | 2 | 1744 | HE | CLAHE | 70.24 | 69.21 | -1.03 | 255 | 273 | 0.459 |
