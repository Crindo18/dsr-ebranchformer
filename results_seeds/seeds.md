# Seed variation (results_seeds)

## Per-seed WER (%)

| Method | Seed | WER all (n=1496) | WER held-out (n=1319) | WER held-out, new prompt (n=110) | CER all |
|---|---|---|---|---|---|
| finetune | 1 | 26.77 | 27.88 | 47.73 | 18.62 |
| finetune | 2 | 27.66 | 28.84 | 46.43 | 19.28 |
| finetune | 42 | 27.33 | 28.42 | 45.45 | 18.81 |
| adapter | 1 | 34.23 | 35.61 | 60.71 | 23.63 |
| adapter | 2 | 36.88 | 37.42 | 57.14 | 25.26 |
| adapter | 42 | 33.99 | 35.34 | 63.31 | 23.90 |

## Mean ± SD across seeds (%)

| Method | Seeds | WER all | WER held-out | WER held-out, new prompt | CER all |
|---|---|---|---|---|---|
| finetune | 3 | 27.25 ± 0.45 | 28.38 ± 0.48 | 46.54 ± 1.14 | 18.90 ± 0.34 |
| adapter | 3 | 35.03 ± 1.61 | 36.12 ± 1.13 | 60.39 ± 3.10 | 24.26 ± 0.87 |

## Paired WER gap adapter − finetune for matched seeds (pp, 95% bootstrap CI)

| Seed | all | held-out | held-out, new prompt |
|---|---|---|---|
| 1 | +7.46 (+5.87 to +9.10) * | +7.73 (+5.97 to +9.48) * | +12.99 (+7.85 to +18.69) * |
| 2 | +9.23 (+7.60 to +10.82) * | +8.58 (+6.80 to +10.24) * | +10.71 (+4.26 to +17.03) * |
| 42 | +6.65 (+5.14 to +8.04) * | +6.92 (+5.20 to +8.58) * | +17.86 (+11.65 to +24.16) * |
| mean ± SD | +7.78 ± 1.32 | +7.74 ± 0.83 | +13.85 ± 3.65 |

\* = the 95% CI excludes zero for that seed.
