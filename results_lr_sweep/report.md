# Results (1496 held-out test utterances)

## Recognition accuracy

| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |
|---|---|---|---|---|---|---|---|---|
| Fine-tuned lr=1e-4 | 33.45 | 31.00–36.07 | 22.36 | 20.56–24.30 | 27.23 | 2.12 | 4.10 | 55.95 |
| Adapter-enhanced | 41.90 | 39.26–44.53 | 27.20 | 25.33–29.06 | 34.68 | 2.92 | 4.29 | 48.60 |
| Adapter r=64 lr=3e-3 | 37.69 | 34.98–40.41 | 25.26 | 23.29–27.20 | 30.93 | 3.14 | 3.62 | 52.21 |
| Adapter r=64 lr=5e-3 | 37.15 | 34.38–39.92 | 25.19 | 23.25–27.16 | 30.15 | 3.00 | 4.00 | 52.61 |
| Adapter r=128 | 38.55 | 35.78–41.36 | 25.51 | 23.54–27.42 | 31.52 | 2.52 | 4.51 | 52.54 |
| Adapter r=128 lr=3e-3 | 36.91 | 34.23–39.69 | 25.13 | 23.13–27.11 | 29.96 | 3.11 | 3.84 | 52.07 |
| Adapter r=128 lr=5e-3 | 36.86 | 34.13–39.45 | 25.05 | 23.11–27.05 | 29.77 | 3.49 | 3.59 | 52.01 |

## Computational efficiency

| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |
|---|---|---|---|---|---|---|---|
| Fine-tuned lr=1e-4 | 38,471,952 | 38,471,952 | 100.00 | 147.04 | 0.11 | 0.304 | 0.095 |
| Adapter-enhanced | 38,875,152 | 403,200 | 1.04 | 1.56 | 0.09 | 0.306 | 0.095 |
| Adapter r=64 lr=3e-3 | 38,875,152 | 403,200 | 1.04 | 1.56 | 0.09 | 0.309 | 0.096 |
| Adapter r=64 lr=5e-3 | 38,875,152 | 403,200 | 1.04 | 1.56 | 0.11 | 0.312 | 0.097 |
| Adapter r=128 | 39,269,136 | 797,184 | 2.03 | 3.06 | 0.09 | 0.313 | 0.097 |
| Adapter r=128 lr=3e-3 | 39,269,136 | 797,184 | 2.03 | 3.06 | 0.10 | 0.286 | 0.089 |
| Adapter r=128 lr=5e-3 | 39,269,136 | 797,184 | 2.03 | 3.06 | 0.11 | 0.292 | 0.091 |

Latency and RTF measured on `cuda` with identical decoding settings: {'beam_size': 10, 'ctc_weight': 0.3, 'penalty': 0.0, 'maxlenratio': 0.0, 'minlenratio': 0.0}.

## Paired comparisons (bootstrap over test utterances)

| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |
|---|---|---|---|---|
| Fine-tuned lr=1e-4 → Adapter-enhanced | WER | +8.45 | +6.95 to +9.97 | yes |
| Fine-tuned lr=1e-4 → Adapter-enhanced | CER | +4.84 | +3.80 to +5.97 | yes |
| Fine-tuned lr=1e-4 → Adapter r=64 lr=3e-3 | WER | +4.24 | +2.58 to +5.69 | yes |
| Fine-tuned lr=1e-4 → Adapter r=64 lr=3e-3 | CER | +2.91 | +1.77 to +4.00 | yes |
| Fine-tuned lr=1e-4 → Adapter r=64 lr=5e-3 | WER | +3.70 | +1.99 to +5.25 | yes |
| Fine-tuned lr=1e-4 → Adapter r=64 lr=5e-3 | CER | +2.83 | +1.73 to +3.88 | yes |
| Fine-tuned lr=1e-4 → Adapter r=128 | WER | +5.10 | +3.59 to +6.52 | yes |
| Fine-tuned lr=1e-4 → Adapter r=128 | CER | +3.16 | +2.21 to +4.13 | yes |
| Fine-tuned lr=1e-4 → Adapter r=128 lr=3e-3 | WER | +3.46 | +1.77 to +5.18 | yes |
| Fine-tuned lr=1e-4 → Adapter r=128 lr=3e-3 | CER | +2.78 | +1.55 to +4.03 | yes |
| Fine-tuned lr=1e-4 → Adapter r=128 lr=5e-3 | WER | +3.41 | +1.62 to +4.92 | yes |
| Fine-tuned lr=1e-4 → Adapter r=128 lr=5e-3 | CER | +2.70 | +1.57 to +3.81 | yes |

## WER (%) Seen vs unseen speakers (1 = speaker also in training)

| seen | Fine-tuned lr=1e-4 | Adapter-enhanced | Adapter r=64 lr=3e-3 | Adapter r=64 lr=5e-3 | Adapter r=128 | Adapter r=128 lr=3e-3 | Adapter r=128 lr=5e-3 | Utts |
|---|---|---|---|---|---|---|---|---|
| 0 | 33.86 | 41.68 | 38.36 | 38.02 | 38.72 | 38.39 | 37.81 | 1319 |
| 1 | 30.22 | 43.65 | 32.37 | 30.22 | 37.17 | 25.18 | 29.26 | 177 |

## WER (%) By severity

| severity | Fine-tuned lr=1e-4 | Adapter-enhanced | Adapter r=64 lr=3e-3 | Adapter r=64 lr=5e-3 | Adapter r=128 | Adapter r=128 lr=3e-3 | Adapter r=128 lr=5e-3 | Utts |
|---|---|---|---|---|---|---|---|---|
| mild | 6.72 | 12.35 | 9.99 | 10.26 | 9.08 | 9.99 | 10.54 | 444 |
| moderate | 31.49 | 39.90 | 36.52 | 34.65 | 37.17 | 36.02 | 36.45 | 540 |
| moderate-severe | 37.62 | 53.47 | 32.67 | 37.62 | 44.55 | 32.67 | 33.66 | 46 |
| severe | 61.41 | 71.98 | 66.43 | 66.26 | 68.28 | 64.49 | 63.17 | 466 |

## WER (%) By speaker

| speaker | Fine-tuned lr=1e-4 | Adapter-enhanced | Adapter r=64 lr=3e-3 | Adapter r=64 lr=5e-3 | Adapter r=128 | Adapter r=128 lr=3e-3 | Adapter r=128 lr=5e-3 | Utts |
|---|---|---|---|---|---|---|---|---|
| F01 | 36.00 | 54.00 | 34.00 | 38.00 | 42.00 | 22.00 | 30.00 | 12 |
| F03 | 31.49 | 39.90 | 36.52 | 34.65 | 37.17 | 36.02 | 36.45 | 540 |
| F04 | 12.22 | 17.78 | 13.33 | 10.00 | 13.33 | 8.89 | 11.11 | 43 |
| M01 | 34.83 | 46.07 | 40.45 | 31.46 | 39.33 | 28.09 | 34.83 | 37 |
| M02 | 32.18 | 50.57 | 42.53 | 36.78 | 48.28 | 32.18 | 36.78 | 39 |
| M03 | 6.23 | 11.87 | 9.69 | 10.29 | 8.70 | 10.09 | 10.48 | 401 |
| M04 | 68.21 | 77.56 | 73.05 | 74.04 | 74.48 | 73.49 | 70.30 | 378 |
| M05 | 37.62 | 53.47 | 32.67 | 37.62 | 44.55 | 32.67 | 33.66 | 46 |

## WER (%) By utterance type

| utt_type | Fine-tuned lr=1e-4 | Adapter-enhanced | Adapter r=64 lr=3e-3 | Adapter r=64 lr=5e-3 | Adapter r=128 | Adapter r=128 lr=3e-3 | Adapter r=128 lr=5e-3 | Utts |
|---|---|---|---|---|---|---|---|---|
| sentence | 31.42 | 41.22 | 36.57 | 35.64 | 38.12 | 35.10 | 35.02 | 352 |
| word | 38.02 | 43.44 | 40.21 | 40.56 | 39.51 | 41.00 | 41.00 | 1144 |
