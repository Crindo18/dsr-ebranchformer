# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| Baseline | 64.43 | 60.58–68.39 | 39.97 | 37.56–42.57 | 47.59 | 1.58 | 15.26 | 28.34 |
| Fine-tuned | 27.33 | 24.84–29.83 | 18.81 | 16.96–20.56 | 21.83 | 2.15 | 3.35 | 60.90 |
| Adapter-enhanced | 33.99 | 31.39–36.62 | 23.90 | 21.94–25.87 | 27.44 | 3.57 | 2.98 | 54.41 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| Baseline | 38,471,952 | 0 | 0.00 | 0.00 | 0.00 | 0.297 | 0.093 |
| Fine-tuned | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.12 | 0.284 | 0.089 |
| Adapter-enhanced | 40,057,104 | 1,585,152 | 3.96 | 6.07 | 0.18 | 0.287 | 0.090 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| Baseline → Fine-tuned | WER | -37.10 | -40.16 to -34.45 | yes |
| Baseline → Fine-tuned | CER | -21.16 | -23.04 to -19.48 | yes |
| Baseline → Adapter-enhanced | WER | -30.45 | -33.30 to -27.70 | yes |
| Baseline → Adapter-enhanced | CER | -16.07 | -18.01 to -14.33 | yes |
| Fine-tuned → Adapter-enhanced | WER | +6.65 | +5.14 to +8.04 | yes |
| Fine-tuned → Adapter-enhanced | CER | +5.09 | +3.99 to +6.21 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| 0 | 61.25 | 28.42 | 35.34 | 1319 |
| 1 | 89.69 | 18.71 | 23.26 | 177 |

## WER (%) By severity

| severity | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| mild | 21.98 | 4.45 | 8.81 | 444 |
| moderate | 53.85 | 25.66 | 32.71 | 540 |
| moderate-severe | 116.83 | 26.73 | 28.71 | 46 |
| severe | 113.92 | 51.63 | 60.44 | 466 |

## WER (%) By speaker

| speaker | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| F01 | 88.00 | 26.00 | 28.00 | 12 |
| F03 | 53.85 | 25.66 | 32.71 | 540 |
| F04 | 36.67 | 4.44 | 5.56 | 43 |
| M01 | 100.00 | 22.47 | 31.46 | 37 |
| M02 | 103.45 | 16.09 | 24.14 | 39 |
| M03 | 20.67 | 4.45 | 9.10 | 401 |
| M04 | 117.71 | 59.30 | 68.54 | 378 |
| M05 | 116.83 | 26.73 | 28.71 | 46 |

## WER (%) By utterance type

| utt_type | Baseline | Fine-tuned | Adapter-enhanced | Utts |
|---|---|---|---|---|
| sentence | 58.24 | 23.80 | 31.15 | 352 |
| word | 78.41 | 35.31 | 40.38 | 1144 |
