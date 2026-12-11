# Results guide for the paper

All numbers come from TORGO, scored on the same 1,496 held-out test utterances
(8 dysarthric speakers, 1.33 h) with identical beam search (beam 10, CTC weight 0.3).
F03, M03 and M04 are unseen speakers (1,319 test utterances); the other five are
split 80/10/10. Each folder has a `report.md` with paste-ready tables and three figures.

| Folder | Use it for |
|---|---|
| [`results_final/`](results_final/report.md) | **Main comparison:** baseline vs the selected fine-tuned and adapter systems. Also `paper_extras.md` (Table II, Table IV, prompt overlap, sample transcripts) and `paper_figs/` (Figs. 3-5) |
| [`results_seeds/`](results_seeds/seeds.md) | **Seed check:** the two selected settings retrained with seeds 42, 1 and 2 |
| [`results_step1/`](results_step1/report.md) | 60-epoch runs of both methods (selection round that produced the final pair); `subsets.md` has the new-prompt breakdown |
| [`results/`](results/report.md) | The three approaches as first specified (README default settings) |
| [`results_fairness/`](results_fairness/report.md) | Fine-tuning with lr 1e-4 and with 60 epochs (30-epoch round) |
| [`results_lr_sweep/`](results_lr_sweep/report.md) | Adapter learning-rate sweep (30-epoch round) |
| [`results_ablation/`](results_ablation/report.md) | Adapter size (r = 16/32/64/128) and placement (all blocks vs blocks 6-11) |

## How the final systems were chosen

Every setting was chosen on **validation loss only**; the test set was never used for
selection, and every run is reported (Table IV in `results_final/paper_extras.md`).
Training used up to 60 epochs with early stopping (patience 5).

| Method | Setting | Best valid loss | Test WER |
|---|---|---|---|
| Fine-tuned | lr 1e-4, 30 epochs | 4.386 | 33.45% |
| Fine-tuned | lr 1e-4, 60 epochs | 3.732 | 30.23% |
| Fine-tuned | **lr 2e-4, 60 epochs (selected)** | **3.326** | **27.33%** |
| Adapter | r=128, lr 3e-3, 30 epochs | 4.438 | 36.91% |
| Adapter | r=128, lr 3e-3, 60 epochs | 5.091 | 36.94% |
| Adapter | **r=256, lr 3e-3, 60 epochs (selected)** | **3.670** | **33.99%** |

## Headline comparison (use this one)

Mean ± standard deviation over three training seeds (42, 1, 2) of each selected setting:

| System | WER | CER | Trained params | Extra storage |
|---|---|---|---|---|
| Baseline (no training) | 64.43% | 39.97% | 0 | 0 MB |
| Fine-tuned, lr 2e-4 | **27.25 ± 0.45%** | **18.90 ± 0.34%** | 38.5M (100%) | 147 MB |
| Adapter-enhanced, r=256, lr 3e-3 | 35.03 ± 1.61% | 24.26 ± 0.87% | 1.59M (4.0%) | 6.1 MB |

* Both adapted systems are far better than the baseline (seed 42: −37.1 WER points for
  fine-tuning, 95% CI −40.2 to −34.5; −30.5 for the adapter, CI −33.3 to −27.7).
* Fine-tuning is significantly better than the adapter for **every** seed: the gap is
  +6.65, +7.46 and +9.23 WER points (mean +7.78 ± 1.32), each with a 95% paired-bootstrap
  CI that excludes zero.
* The adapter trains 4% of the parameters and stores 6.1 MB instead of a 147 MB model
  copy: an accuracy vs. efficiency trade-off.
* The adapter is less stable across seeds (SD 1.61 vs 0.45 WER points). Seed 2 stopped
  early at epoch 30 with a clearly worse validation loss (4.47 vs 3.67 for seed 42).
* Figures 3 and 4 and the CIs in `results_final/` are for seed 42, the run the settings
  were selected on. Seed 42 was the adapter's best seed, so quote the 3-seed means above
  as the headline numbers.

## Generalisation to new prompts

92.3% of test prompts also occur in training (TORGO reuses prompts across speakers).
On the 110 held-out-speaker utterances whose prompt never occurs in training:

| System | WER, new prompts (3-seed mean ± SD) |
|---|---|
| Baseline | 57.14% |
| Fine-tuned | 46.54 ± 1.14% |
| Adapter | 60.39 ± 3.10% |

Fine-tuning still helps on unseen text; the adapter does not beat the unadapted baseline
there. Its gains come mostly from prompts it has seen in training, which suggests
lexical memorisation rather than better acoustic modelling. The fine-tuned lead is
+13.85 ± 3.65 points on this subset (significant for every seed) vs +7.74 on all
held-out-speaker utterances. The subset is small, so its CIs are about ±9 points.

## Supporting findings

* **Adapter size:** WER falls with each doubling of the bottleneck
  (r=16 45.9%, r=32 44.2%, r=64 41.9%, r=128 38.5% at lr 1e-3, 30 epochs), and r=256
  gives the best adapter overall (above).
* **Placement:** adapters on all 12 blocks beat adapters on blocks 6-11 only
  (41.9% vs 43.4% WER at r=64; CER difference significant).
* **Learning rate and training length matter for both methods:** the README defaults
  (fine-tune lr 2e-5, adapter lr 1e-3, 30 epochs) undertrain both. With them, the adapter
  (41.9%) looks better than fine-tuning (46.1%); that ordering reverses once both are
  tuned. Report the tuned comparison as the main result.

## Caveats to state in the paper

* 30 empty recordings (M05 Session 2 head mic, about 0.01 s) were excluded; that session
  has no array-mic recording to substitute.
* Adapter training is sensitive to early stopping: r=128 at 60 epochs was stopped at
  epoch 30 by a validation-loss plateau and ended no better than its 30-epoch run.
* Latency differences between systems (0.28-0.30 s per utterance on an RTX 4080 Laptop)
  are within GPU noise; all systems decode at a similar real-time factor (about 0.09).

Per-utterance transcripts (`hyps_*.csv`) are not in the repository because they contain
TORGO prompt texts; rerun `python -m dsr.evaluate` with the matching config to regenerate them.
