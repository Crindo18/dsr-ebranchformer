# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| Baseline | 64.43 | 60.58–68.39 | 39.97 | 37.56–42.57 | 47.59 | 1.58 | 15.26 | 28.34 |
| Fine-tuned | 46.14 | 43.31–49.12 | 29.32 | 27.29–31.43 | 37.02 | 2.49 | 6.63 | 43.72 |
| Adapter-enhanced | 41.90 | 39.26–44.53 | 27.20 | 25.33–29.06 | 34.68 | 2.92 | 4.29 | 48.60 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| Baseline | 38,471,952 | 0 | 0.00 | 0.00 | 0.00 | 0.304 | 0.095 |
| Fine-tuned | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.11 | 0.299 | 0.093 |
| Adapter-enhanced | 38,875,152 | 403,200 | 1.04 | 1.56 | 0.09 | 0.288 | 0.090 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| Baseline → Fine-tuned | WER | -18.29 | -20.29 to -16.26 | yes |
| Baseline → Fine-tuned | CER | -10.65 | -11.87 to -9.43 | yes |
| Baseline → Adapter-enhanced | WER | -22.53 | -24.91 to -20.22 | yes |
| Baseline → Adapter-enhanced | CER | -12.77 | -14.35 to -11.30 | yes |
| Fine-tuned → Adapter-enhanced | WER | -4.24 | -5.87 to -2.62 | yes |
| Fine-tuned → Adapter-enhanced | CER | -2.12 | -3.14 to -1.07 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| 0 | 61.25 | 44.88 | 41.68 | 1319 |
| 1 | 89.69 | 56.12 | 43.65 | 177 |

## WER (%) By severity

| severity | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| mild | 21.98 | 12.81 | 12.35 | 444 |
| moderate | 53.85 | 42.27 | 39.90 | 540 |
| moderate-severe | 116.83 | 64.36 | 53.47 | 46 |
| severe | 113.92 | 81.59 | 71.98 | 466 |

## WER (%) By speaker

| speaker | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| F01 | 88.00 | 64.00 | 54.00 | 12 |
| F03 | 53.85 | 42.27 | 39.90 | 540 |
| F04 | 36.67 | 20.00 | 17.78 | 43 |
| M01 | 100.00 | 59.55 | 46.07 | 37 |
| M02 | 103.45 | 75.86 | 50.57 | 39 |
| M03 | 20.67 | 12.17 | 11.87 | 401 |
| M04 | 117.71 | 85.26 | 77.56 | 378 |
| M05 | 116.83 | 64.36 | 53.47 | 46 |

## WER (%) By utterance type

| utt_type | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| sentence | 58.24 | 43.73 | 41.22 | 352 |
| word | 78.41 | 51.57 | 43.44 | 1144 |
