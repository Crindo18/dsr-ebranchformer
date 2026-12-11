# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| Fine-tuned | 46.14 | 43.31–49.12 | 29.32 | 27.29–31.43 | 37.02 | 2.49 | 6.63 | 43.72 |
| Fine-tuned lr=1e-4 | 33.45 | 31.00–36.07 | 22.36 | 20.56–24.30 | 27.23 | 2.12 | 4.10 | 55.95 |
| Fine-tuned 60 epochs | 40.93 | 38.31–43.64 | 26.38 | 24.47–28.43 | 33.45 | 2.04 | 5.45 | 48.53 |
| Adapter-enhanced | 41.90 | 39.26–44.53 | 27.20 | 25.33–29.06 | 34.68 | 2.92 | 4.29 | 48.60 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| Fine-tuned | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.11 | 0.324 | 0.101 |
| Fine-tuned lr=1e-4 | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.11 | 0.292 | 0.091 |
| Fine-tuned 60 epochs | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.23 | 0.298 | 0.093 |
| Adapter-enhanced | 38,875,152 | 403,200 | 1.04 | 1.56 | 0.09 | 0.298 | 0.093 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| Adapter-enhanced → Fine-tuned | WER | +4.24 | +2.62 to +5.87 | yes |
| Adapter-enhanced → Fine-tuned | CER | +2.12 | +1.07 to +3.14 | yes |
| Adapter-enhanced → Fine-tuned lr=1e-4 | WER | -8.45 | -9.97 to -6.95 | yes |
| Adapter-enhanced → Fine-tuned lr=1e-4 | CER | -4.84 | -5.97 to -3.80 | yes |
| Adapter-enhanced → Fine-tuned 60 epochs | WER | -0.97 | -2.34 to +0.49 | no |
| Adapter-enhanced → Fine-tuned 60 epochs | CER | -0.82 | -1.80 to +0.16 | no |
| Fine-tuned → Adapter-enhanced | WER | -4.24 | -5.87 to -2.62 | yes |
| Fine-tuned → Adapter-enhanced | CER | -2.12 | -3.14 to -1.07 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | Fine-tuned | Fine-tuned lr=1e-4 | Fine-tuned 60 epochs | Adapter-enhanced | Utts |
|---|---|---|---|---|---|
| 0 | 44.88 | 33.86 | 40.44 | 41.68 | 1319 |
| 1 | 56.12 | 30.22 | 44.84 | 43.65 | 177 |

## WER (%) By severity

| severity | Fine-tuned | Fine-tuned lr=1e-4 | Fine-tuned 60 epochs | Adapter-enhanced | Utts |
|---|---|---|---|---|---|
| mild | 12.81 | 6.72 | 10.54 | 12.35 | 444 |
| moderate | 42.27 | 31.49 | 37.38 | 39.90 | 540 |
| moderate-severe | 64.36 | 37.62 | 51.49 | 53.47 | 46 |
| severe | 81.59 | 61.41 | 73.83 | 71.98 | 466 |

## WER (%) By speaker

| speaker | Fine-tuned | Fine-tuned lr=1e-4 | Fine-tuned 60 epochs | Adapter-enhanced | Utts |
|---|---|---|---|---|---|
| F01 | 64.00 | 36.00 | 56.00 | 54.00 | 12 |
| F03 | 42.27 | 31.49 | 37.38 | 39.90 | 540 |
| F04 | 20.00 | 12.22 | 17.78 | 17.78 | 43 |
| M01 | 59.55 | 34.83 | 47.19 | 46.07 | 37 |
| M02 | 75.86 | 32.18 | 56.32 | 50.57 | 39 |
| M03 | 12.17 | 6.23 | 9.89 | 11.87 | 401 |
| M04 | 85.26 | 68.21 | 79.10 | 77.56 | 378 |
| M05 | 64.36 | 37.62 | 51.49 | 53.47 | 46 |

## WER (%) By utterance type

| utt_type | Fine-tuned | Fine-tuned lr=1e-4 | Fine-tuned 60 epochs | Adapter-enhanced | Utts |
|---|---|---|---|---|---|
| sentence | 43.73 | 31.42 | 39.05 | 41.22 | 352 |
| word | 51.57 | 38.02 | 45.19 | 43.44 | 1144 |
