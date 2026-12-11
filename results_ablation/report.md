# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| Adapter r=16 | 45.92 | 43.08–48.68 | 29.11 | 27.13–31.12 | 37.42 | 2.44 | 6.06 | 44.85 |
| Adapter r=32 | 44.21 | 41.50–46.95 | 28.11 | 26.14–30.08 | 36.59 | 2.39 | 5.23 | 46.46 |
| Adapter-enhanced | 41.90 | 39.26–44.53 | 27.20 | 25.33–29.06 | 34.68 | 2.92 | 4.29 | 48.60 |
| Adapter r=128 | 38.55 | 35.78–41.36 | 25.51 | 23.54–27.42 | 31.52 | 2.52 | 4.51 | 52.54 |
| Adapter r=64, blocks 6-11 | 43.43 | 40.71–46.29 | 28.32 | 26.22–30.43 | 35.49 | 3.22 | 4.72 | 46.06 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| Adapter r=16 | 38,579,664 | 107,712 | 0.28 | 0.43 | 0.09 | 0.325 | 0.101 |
| Adapter r=32 | 38,678,160 | 206,208 | 0.53 | 0.81 | 0.10 | 0.238 | 0.074 |
| Adapter-enhanced | 38,875,152 | 403,200 | 1.04 | 1.56 | 0.09 | 0.234 | 0.073 |
| Adapter r=128 | 39,269,136 | 797,184 | 2.03 | 3.06 | 0.09 | 0.247 | 0.077 |
| Adapter r=64, blocks 6-11 | 38,673,552 | 201,600 | 0.52 | 0.78 | 0.08 | 0.268 | 0.084 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| Adapter-enhanced → Adapter r=16 | WER | +4.02 | +2.73 to +5.28 | yes |
| Adapter-enhanced → Adapter r=16 | CER | +1.92 | +1.05 to +2.81 | yes |
| Adapter-enhanced → Adapter r=32 | WER | +2.31 | +1.18 to +3.40 | yes |
| Adapter-enhanced → Adapter r=32 | CER | +0.92 | +0.22 to +1.68 | yes |
| Adapter-enhanced → Adapter r=128 | WER | -3.35 | -4.47 to -2.14 | yes |
| Adapter-enhanced → Adapter r=128 | CER | -1.68 | -2.53 to -0.89 | yes |
| Adapter-enhanced → Adapter r=64, blocks 6-11 | WER | +1.53 | -0.08 to +3.15 | no |
| Adapter-enhanced → Adapter r=64, blocks 6-11 | CER | +1.12 | +0.08 to +2.23 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | Adapter r=16 | Adapter r=32 | Adapter-enhanced | Adapter r=128 | Adapter r=64, blocks 6-11 | Utts |
|---|---|---|---|---|---|---|
| 0 | 44.91 | 43.43 | 41.68 | 38.72 | 41.80 | 1319 |
| 1 | 53.96 | 50.36 | 43.65 | 37.17 | 56.35 | 177 |

## WER (%) By severity

| severity | Adapter r=16 | Adapter r=32 | Adapter-enhanced | Adapter r=128 | Adapter r=64, blocks 6-11 | Utts |
|---|---|---|---|---|---|---|
| mild | 13.44 | 12.72 | 12.35 | 9.08 | 12.26 | 444 |
| moderate | 42.92 | 42.63 | 39.90 | 37.17 | 40.47 | 540 |
| moderate-severe | 56.44 | 60.40 | 53.47 | 44.55 | 62.38 | 46 |
| severe | 80.18 | 75.24 | 71.98 | 68.28 | 75.59 | 466 |

## WER (%) By speaker

| speaker | Adapter r=16 | Adapter r=32 | Adapter-enhanced | Adapter r=128 | Adapter r=64, blocks 6-11 | Utts |
|---|---|---|---|---|---|---|
| F01 | 68.00 | 62.00 | 54.00 | 42.00 | 68.00 | 12 |
| F03 | 42.92 | 42.63 | 39.90 | 37.17 | 40.47 | 540 |
| F04 | 20.00 | 20.00 | 17.78 | 13.33 | 17.78 | 43 |
| M01 | 59.55 | 52.81 | 46.07 | 39.33 | 64.04 | 37 |
| M02 | 72.41 | 60.92 | 50.57 | 48.28 | 74.71 | 39 |
| M03 | 12.86 | 12.07 | 11.87 | 8.70 | 11.77 | 401 |
| M04 | 83.61 | 79.54 | 77.56 | 74.48 | 77.23 | 378 |
| M05 | 56.44 | 60.40 | 53.47 | 44.55 | 62.38 | 46 |

## WER (%) By utterance type

| utt_type | Adapter r=16 | Adapter r=32 | Adapter-enhanced | Adapter r=128 | Adapter r=64, blocks 6-11 | Utts |
|---|---|---|---|---|---|---|
| sentence | 44.70 | 43.23 | 41.22 | 38.12 | 41.80 | 352 |
| word | 48.69 | 46.42 | 43.44 | 39.51 | 47.12 | 1144 |
