# Results guide for the paper

All numbers come from TORGO, scored on the same 1,496 held-out test utterances
(8 dysarthric speakers, 1.33 h) with identical beam search (beam 10, CTC weight 0.3).
F03, M03 and M04 are unseen speakers (1,319 test utterances); the other five are
split 80/10/10. Each folder has a `report.md` with paste-ready tables and three figures.

| Folder | Use it for |
|---|---|
| [`results/`](results/report.md) | The three approaches as first specified (README default settings) |
| [`results_fairness/`](results_fairness/report.md) | Fine-tuning with a tuned learning rate (lr 1e-4) and with 60 epochs |
| [`results_lr_sweep/`](results_lr_sweep/report.md) | **Main comparison:** adapter learning-rate sweep vs tuned fine-tuning |
| [`results_ablation/`](results_ablation/report.md) | Adapter size (r = 16/32/64/128) and placement (all blocks vs blocks 6-11) |

## Headline comparison (use this one)

Both adapted systems tuned on validation loss, same data and 30-epoch budget:

| System | WER | CER | Trained params | Extra storage |
|---|---|---|---|---|
| Baseline (no training) | 64.4% | 40.0% | 0 | 0 MB |
| Fine-tuned, lr 1e-4 | **33.5%** | **22.4%** | 38.5M (100%) | 147 MB |
| Adapter-enhanced, r=128, lr 3e-3 | 36.9% | 25.1% | 797K (2.0%) | 3.1 MB |

* Both adapted systems are far better than the baseline. Even the untuned runs in
  `results/` (46.1% and 41.9% WER) are significant improvements of 18-23 points.
* Tuned fine-tuning is significantly better than the best adapter: −3.5 WER points
  (95% CI −5.2 to −1.8, paired bootstrap).
* The adapter gets within that margin while training 2% of the parameters and storing
  3.1 MB instead of a 147 MB model copy: an accuracy vs. efficiency trade-off.

## Supporting findings

* **Adapter size:** WER falls with each doubling of the bottleneck
  (r=16 45.9%, r=32 44.2%, r=64 41.9%, r=128 38.6% at lr 1e-3).
* **Placement:** adapters on all 12 blocks beat adapters on blocks 6-11 only
  (41.9% vs 43.4% WER at r=64; CER difference significant).
* **Learning rate matters for both methods:** the README defaults (fine-tune lr 2e-5,
  adapter lr 1e-3) undertrain both. With them, the adapter (41.9%) looks better than
  fine-tuning (46.1%); that ordering reverses once both are tuned. Report the tuned
  comparison as the main result.

## Caveats to state in the paper

* 92.3% of test prompts also occur in training (TORGO reuses prompts across speakers).
* 30 empty recordings (M05 Session 2 head mic, about 0.01 s) were excluded.
* The adapter runs were still improving at epoch 30; tuned fine-tuning had levelled off
  by about epoch 24. Longer adapter training might narrow the gap.
* Latency differences between systems (0.23-0.33 s per utterance on an RTX 4080 Laptop)
  are within GPU noise; all systems decode at a similar real-time factor (0.07-0.10).

Per-utterance transcripts (`hyps_*.csv`) are not in the repository because they contain
TORGO prompt texts; rerun `python -m dsr.evaluate` with the matching config to regenerate them.
