# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| finetune_s42 | 27.33 | 24.84–29.83 | 18.81 | 16.96–20.56 | 21.83 | 2.15 | 3.35 | 60.90 |
| finetune_s1 | 26.77 | 24.36–29.14 | 18.62 | 16.82–20.28 | 21.83 | 2.28 | 2.66 | 60.29 |
| finetune_s2 | 27.66 | 25.38–30.02 | 19.28 | 17.44–21.01 | 22.40 | 2.04 | 3.22 | 59.29 |
| adapter_s42 | 33.99 | 31.39–36.62 | 23.90 | 21.94–25.87 | 27.44 | 3.57 | 2.98 | 54.41 |
| adapter_s1 | 34.23 | 31.49–36.98 | 23.63 | 21.71–25.74 | 27.68 | 3.22 | 3.33 | 53.41 |
| adapter_s2 | 36.88 | 34.17–39.53 | 25.26 | 23.24–27.17 | 29.72 | 2.82 | 4.35 | 53.28 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| finetune_s42 | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.12 | 0.286 | 0.089 |
| finetune_s1 | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.14 | 0.277 | 0.086 |
| finetune_s2 | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.12 | 0.325 | 0.101 |
| adapter_s42 | 40,057,104 | 1,585,152 | 3.96 | 6.07 | 0.18 | 0.267 | 0.083 |
| adapter_s1 | 40,057,104 | 1,585,152 | 3.96 | 6.07 | 0.14 | 0.313 | 0.098 |
| adapter_s2 | 40,057,104 | 1,585,152 | 3.96 | 6.07 | 0.10 | 0.288 | 0.090 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| finetune_s42 → finetune_s1 | WER | -0.56 | -1.75 to +0.57 | no |
| finetune_s42 → finetune_s1 | CER | -0.20 | -1.10 to +0.62 | no |
| finetune_s42 → finetune_s2 | WER | +0.32 | -0.83 to +1.38 | no |
| finetune_s42 → finetune_s2 | CER | +0.47 | -0.31 to +1.21 | no |
| finetune_s42 → adapter_s42 | WER | +6.65 | +5.14 to +8.04 | yes |
| finetune_s42 → adapter_s42 | CER | +5.09 | +3.99 to +6.21 | yes |
| finetune_s42 → adapter_s1 | WER | +6.89 | +5.33 to +8.40 | yes |
| finetune_s42 → adapter_s1 | CER | +4.82 | +3.68 to +5.97 | yes |
| finetune_s42 → adapter_s2 | WER | +9.55 | +7.95 to +11.11 | yes |
| finetune_s42 → adapter_s2 | CER | +6.44 | +5.26 to +7.66 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | finetune_s42 | finetune_s1 | finetune_s2 | adapter_s42 | adapter_s1 | adapter_s2 | Utts |
|---|---|---|---|---|---|---|---|
| 0 | 28.42 | 27.88 | 28.84 | 35.34 | 35.61 | 37.42 | 1319 |
| 1 | 18.71 | 17.99 | 18.23 | 23.26 | 23.26 | 32.61 | 177 |

## WER (%) By severity

| severity | finetune_s42 | finetune_s1 | finetune_s2 | adapter_s42 | adapter_s1 | adapter_s2 | Utts |
|---|---|---|---|---|---|---|---|
| mild | 4.45 | 5.00 | 5.45 | 8.81 | 8.08 | 9.26 | 444 |
| moderate | 25.66 | 25.23 | 25.31 | 32.71 | 33.79 | 34.15 | 540 |
| moderate-severe | 26.73 | 23.76 | 22.77 | 28.71 | 30.69 | 32.67 | 46 |
| severe | 51.63 | 50.04 | 52.51 | 60.44 | 60.44 | 67.40 | 466 |

## WER (%) By speaker

| speaker | finetune_s42 | finetune_s1 | finetune_s2 | adapter_s42 | adapter_s1 | adapter_s2 | Utts |
|---|---|---|---|---|---|---|---|
| F01 | 26.00 | 22.00 | 24.00 | 28.00 | 22.00 | 34.00 | 12 |
| F03 | 25.66 | 25.23 | 25.31 | 32.71 | 33.79 | 34.15 | 540 |
| F04 | 4.44 | 5.56 | 6.67 | 5.56 | 10.00 | 12.22 | 43 |
| M01 | 22.47 | 22.47 | 21.35 | 31.46 | 23.60 | 39.33 | 37 |
| M02 | 16.09 | 17.24 | 18.39 | 24.14 | 28.74 | 45.98 | 39 |
| M03 | 4.45 | 4.95 | 5.34 | 9.10 | 7.91 | 9.00 | 401 |
| M04 | 59.30 | 57.43 | 60.40 | 68.54 | 69.20 | 74.04 | 378 |
| M05 | 26.73 | 23.76 | 22.77 | 28.71 | 30.69 | 32.67 | 46 |

## WER (%) By utterance type

| utt_type | finetune_s42 | finetune_s1 | finetune_s2 | adapter_s42 | adapter_s1 | adapter_s2 | Utts |
|---|---|---|---|---|---|---|---|
| sentence | 23.80 | 22.72 | 23.57 | 31.15 | 30.42 | 35.02 | 352 |
| word | 35.31 | 35.93 | 36.89 | 40.38 | 42.83 | 41.08 | 1144 |
