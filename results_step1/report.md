# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| Baseline | 64.43 | 60.58–68.39 | 39.97 | 37.56–42.57 | 47.59 | 1.58 | 15.26 | 28.34 |
| Fine-tuned lr=1e-4 | 33.45 | 31.00–36.07 | 22.36 | 20.56–24.30 | 27.23 | 2.12 | 4.10 | 55.95 |
| Fine-tuned lr=1e-4, 60 ep | 30.23 | 27.78–32.90 | 20.61 | 18.68–22.50 | 24.62 | 2.23 | 3.38 | 59.09 |
| Fine-tuned lr=2e-4, 60 ep | 27.33 | 24.84–29.83 | 18.81 | 16.96–20.56 | 21.83 | 2.15 | 3.35 | 60.90 |
| Adapter r=128 lr=3e-3 | 36.91 | 34.23–39.69 | 25.13 | 23.13–27.11 | 29.96 | 3.11 | 3.84 | 52.07 |
| Adapter r=128 lr=3e-3, 60 ep | 36.94 | 34.22–39.60 | 25.26 | 23.26–27.09 | 29.83 | 2.41 | 4.69 | 52.27 |
| Adapter r=256 lr=3e-3, 60 ep | 33.99 | 31.39–36.62 | 23.90 | 21.94–25.87 | 27.44 | 3.57 | 2.98 | 54.41 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| Baseline | 38,471,952 | 0 | 0.00 | 0.00 | 0.00 | 0.306 | 0.095 |
| Fine-tuned lr=1e-4 | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.11 | 0.284 | 0.088 |
| Fine-tuned lr=1e-4, 60 ep | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.16 | 0.280 | 0.087 |
| Fine-tuned lr=2e-4, 60 ep | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.12 | 0.282 | 0.088 |
| Adapter r=128 lr=3e-3 | 39,269,136 | 797,184 | 2.03 | 3.06 | 0.10 | 0.285 | 0.089 |
| Adapter r=128 lr=3e-3, 60 ep | 39,269,136 | 797,184 | 2.03 | 3.06 | 0.10 | 0.289 | 0.090 |
| Adapter r=256 lr=3e-3, 60 ep | 40,057,104 | 1,585,152 | 3.96 | 6.07 | 0.18 | 0.267 | 0.083 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| Baseline → Fine-tuned lr=1e-4 | WER | -30.98 | -33.72 to -28.51 | yes |
| Baseline → Fine-tuned lr=1e-4 | CER | -17.61 | -19.35 to -16.09 | yes |
| Baseline → Fine-tuned lr=1e-4, 60 ep | WER | -34.20 | -37.26 to -31.54 | yes |
| Baseline → Fine-tuned lr=1e-4, 60 ep | CER | -19.36 | -21.28 to -17.74 | yes |
| Baseline → Fine-tuned lr=2e-4, 60 ep | WER | -37.10 | -40.16 to -34.45 | yes |
| Baseline → Fine-tuned lr=2e-4, 60 ep | CER | -21.16 | -23.04 to -19.48 | yes |
| Baseline → Adapter r=128 lr=3e-3 | WER | -27.52 | -30.32 to -24.72 | yes |
| Baseline → Adapter r=128 lr=3e-3 | CER | -14.84 | -16.64 to -13.21 | yes |
| Baseline → Adapter r=128 lr=3e-3, 60 ep | WER | -27.49 | -30.22 to -24.96 | yes |
| Baseline → Adapter r=128 lr=3e-3, 60 ep | CER | -14.71 | -16.57 to -13.12 | yes |
| Baseline → Adapter r=256 lr=3e-3, 60 ep | WER | -30.45 | -33.30 to -27.70 | yes |
| Baseline → Adapter r=256 lr=3e-3, 60 ep | CER | -16.07 | -18.01 to -14.33 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | Baseline | Fine-tuned lr=1e-4 | Fine-tuned lr=1e-4, 60 ep | Fine-tuned lr=2e-4, 60 ep | Adapter r=128 lr=3e-3 | Adapter r=128 lr=3e-3, 60 ep | Adapter r=256 lr=3e-3, 60 ep | Utts |
|---|---|---|---|---|---|---|---|---|
| 0 | 61.25 | 33.86 | 31.23 | 28.42 | 38.39 | 37.72 | 35.34 | 1319 |
| 1 | 89.69 | 30.22 | 22.30 | 18.71 | 25.18 | 30.70 | 23.26 | 177 |

## WER (%) By severity

| severity | Baseline | Fine-tuned lr=1e-4 | Fine-tuned lr=1e-4, 60 ep | Fine-tuned lr=2e-4, 60 ep | Adapter r=128 lr=3e-3 | Adapter r=128 lr=3e-3, 60 ep | Adapter r=256 lr=3e-3, 60 ep | Utts |
|---|---|---|---|---|---|---|---|---|
| mild | 21.98 | 6.72 | 5.27 | 4.45 | 9.99 | 10.17 | 8.81 | 444 |
| moderate | 53.85 | 31.49 | 28.47 | 25.66 | 36.02 | 35.51 | 32.71 | 540 |
| moderate-severe | 116.83 | 37.62 | 27.72 | 26.73 | 32.67 | 36.63 | 28.71 | 46 |
| severe | 113.92 | 61.41 | 56.83 | 51.63 | 64.49 | 64.67 | 60.44 | 466 |

## WER (%) By speaker

| speaker | Baseline | Fine-tuned lr=1e-4 | Fine-tuned lr=1e-4, 60 ep | Fine-tuned lr=2e-4, 60 ep | Adapter r=128 lr=3e-3 | Adapter r=128 lr=3e-3, 60 ep | Adapter r=256 lr=3e-3, 60 ep | Utts |
|---|---|---|---|---|---|---|---|---|
| F01 | 88.00 | 36.00 | 28.00 | 26.00 | 22.00 | 30.00 | 28.00 | 12 |
| F03 | 53.85 | 31.49 | 28.47 | 25.66 | 36.02 | 35.51 | 32.71 | 540 |
| F04 | 36.67 | 12.22 | 5.56 | 4.44 | 8.89 | 11.11 | 5.56 | 43 |
| M01 | 100.00 | 34.83 | 30.34 | 22.47 | 28.09 | 38.20 | 31.46 | 37 |
| M02 | 103.45 | 32.18 | 21.84 | 16.09 | 32.18 | 36.78 | 24.14 | 39 |
| M03 | 20.67 | 6.23 | 5.24 | 4.45 | 10.09 | 10.09 | 9.10 | 401 |
| M04 | 117.71 | 68.21 | 64.36 | 59.30 | 73.49 | 71.84 | 68.54 | 378 |
| M05 | 116.83 | 37.62 | 27.72 | 26.73 | 32.67 | 36.63 | 28.71 | 46 |

## WER (%) By utterance type

| utt_type | Baseline | Fine-tuned lr=1e-4 | Fine-tuned lr=1e-4, 60 ep | Fine-tuned lr=2e-4, 60 ep | Adapter r=128 lr=3e-3 | Adapter r=128 lr=3e-3, 60 ep | Adapter r=256 lr=3e-3, 60 ep | Utts |
|---|---|---|---|---|---|---|---|---|
| sentence | 58.24 | 31.42 | 27.75 | 23.80 | 35.10 | 34.71 | 31.15 | 352 |
| word | 78.41 | 38.02 | 35.84 | 35.31 | 41.00 | 41.96 | 40.38 | 1144 |
