# WER (%) by generalisation subset (results_step1)

95% bootstrap CI in brackets. 'New prompt' = reference text never occurs in the training split.

| System | all (n=1496) | held-out (n=1319) | held-out, new prompt (n=110) | seen speakers (n=177) |
|---|---|---|---|---|
| adapter_r128_lr3e-3 | 36.91 [34.2, 39.7] | 38.39 [35.5, 41.5] | 57.79 [49.6, 67.0] | 25.18 [19.8, 31.3] |
| adapter_r128_lr3e-3_ep60 | 36.94 [34.2, 39.6] | 37.72 [34.9, 40.9] | 57.47 [49.3, 67.4] | 30.70 [24.9, 36.7] |
| adapter_r256_lr3e-3_ep60 | 33.99 [31.4, 36.6] | 35.34 [32.7, 38.4] | 63.31 [53.9, 73.6] | 23.26 [18.2, 28.8] |
| baseline | 64.43 [60.6, 68.4] | 61.25 [57.2, 65.3] | 57.14 [48.4, 67.1] | 89.69 [80.7, 99.0] |
| finetune_lr1e-4 | 33.45 [31.0, 36.1] | 33.86 [31.3, 37.0] | 49.35 [42.0, 57.6] | 30.22 [24.9, 36.2] |
| finetune_lr1e-4_ep60 | 30.23 [27.8, 32.9] | 31.23 [28.5, 34.2] | 50.32 [42.5, 58.7] | 22.30 [17.0, 28.6] |
| finetune_lr2e-4_ep60 | 27.33 [24.8, 29.8] | 28.42 [25.9, 31.3] | 45.45 [37.2, 54.6] | 18.71 [14.2, 24.1] |

## Paired WER difference: adapter_r256_lr3e-3_ep60 − finetune_lr2e-4_ep60 (pp)

| Subset | Utts | Diff | 95% CI | Significant |
|---|---|---|---|---|
| all | 1496 | +6.65 | +5.14 to +8.04 | yes |
| held-out | 1319 | +6.92 | +5.20 to +8.58 | yes |
| held-out, new prompt | 110 | +17.86 | +11.65 to +24.16 | yes |
| seen speakers | 177 | +4.56 | +0.43 to +8.93 | yes |

## Paired WER difference: finetune_lr2e-4_ep60 − finetune_lr1e-4 (pp)

| Subset | Utts | Diff | 95% CI | Significant |
|---|---|---|---|---|
| all | 1496 | -6.12 | -7.48 to -4.94 | yes |
| held-out | 1319 | -5.44 | -6.80 to -4.15 | yes |
| held-out, new prompt | 110 | -3.90 | -7.59 to +0.00 | no |
| seen speakers | 177 | -11.51 | -15.52 to -7.85 | yes |

## Paired WER difference: adapter_r256_lr3e-3_ep60 − adapter_r128_lr3e-3 (pp)

| Subset | Utts | Diff | 95% CI | Significant |
|---|---|---|---|---|
| all | 1496 | -2.92 | -4.41 to -1.47 | yes |
| held-out | 1319 | -3.05 | -4.53 to -1.55 | yes |
| held-out, new prompt | 110 | +5.52 | +0.00 to +10.66 | no |
| seen speakers | 177 | -1.92 | -5.95 to +2.60 | no |
