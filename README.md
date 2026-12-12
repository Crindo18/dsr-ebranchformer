# Fine-Tuned vs Adapter-Enhanced E-Branchformer for Dysarthric Speech Recognition

LBYCPH3 Design Project, Group 2 (E27): Alado, Gregorio, Lim, Millares, Narte.

All three systems start from the same pretrained **LibriSpeech-100h E-Branchformer** (ESPnet):

| Approach | What is trained | Code |
|---|---|---|
| 1. Baseline | nothing (pretrained model as is) | `dsr.decode` (`kind: baseline`) |
| 2. Conventional fine-tuning | **all** parameters, on dysarthric speech | `dsr.train` with `configs/finetune.yaml` |
| 3. Adapter-enhanced | pretrained weights **frozen**; a bottleneck adapter added after every encoder block is trained | `dsr.adapters` + `dsr.train` with `configs/adapter.yaml` |

The adapter (`src/dsr/adapters.py`) is `y = x + W_up·ReLU(W_down·LayerNorm(x))` with bottleneck `r`
(256 in the final system). `W_up` starts at zero, so before training the adapter model gives exactly
the baseline's output (checked by `test_adapter_zero_init_is_identity`). Only the adapter weights
are saved, so each adapted model costs a few MB on top of the shared base model instead of a full copy.

## Member contributions

The project is divided into five equal areas, one lead per member. All members contributed to the
paper (each drafting the sections for their area), review of the results and the presentation.

| Member | Area | Work | Paper sections |
|---|---|---|---|
| Christian John Alado | Demo and reproducibility | "Speak and Compare" demo, tests, documentation, repository  | training setup |
| Angelica Gregorio | Data preparation | TORGO access, transcript cleaning, manifest, speaker splits, prompt-overlap check | dataset and preprocessing |
| Andrei Gyles Lim | Adapter design | bottleneck adapter implementation, size, placement and learning-rate experiments | adapter architecture, related literature |
| Brendan Lou Millares | Evaluation and analysis | WER/CER metrics, bootstrap tests, efficiency measures, tables and figures | results and discussion |
| Nicholaus P. Narte | Fine-tuning and training runs | training pipeline, fine-tuning learning-rate and epoch tuning, seed runs, GPU runs | introduction, conclusion |

## Results

TORGO test set (1,496 utterances), mean ± standard deviation over three training seeds:

| System | WER | CER | Trained parameters | Extra storage |
|---|---|---|---|---|
| Baseline | 64.43% | 39.97% | 0 | 0 MB |
| Fine-tuned (lr 2e-4) | 27.25 ± 0.45% | 18.90 ± 0.34% | 38.5M (100%) | 147 MB |
| Adapter (r=256, lr 3e-3) | 35.03 ± 1.61% | 24.26 ± 0.87% | 1.59M (4.0%) | 6.1 MB |

[RESULTS.md](RESULTS.md) explains how these settings were chosen, what each `results*/` folder holds,
and the limitations (in particular, the adapter does not beat the baseline on prompts that never
occur in training).

## Project layout

```
configs/        model.yaml (pretrained paths), finetune.yaml, adapter.yaml, eval*.yaml
scripts/        download_model.py, prepare_data.py, run_all.sh, make_report.py,
                subset_report.py, seed_summary.py, paper_extras.py, make_paper_figs.py
src/dsr/        data.py, model.py, adapters.py, train.py, decode.py, metrics.py, evaluate.py
demo/app.py     "Speak and Compare" web demo (Gradio)
tests/          tiny-model end-to-end tests (no download needed)
results*/       reports, tables and figures of every evaluation
```

## Setup

The results were produced on Windows 11 with an NVIDIA RTX 4080 Laptop GPU (12 GB) and these versions:

| Package | Version |
|---|---|
| Python | 3.12.2 |
| torch / torchaudio | 2.14.1+cu126 / 2.11.0+cu126 |
| espnet / espnet_model_zoo | 202612.post1 / 0.1.13 |
| numpy / scipy | 2.5.5 / 1.18.1 |
| soundfile | 0.14.0 |
| PyYAML / matplotlib | 6.0.4 / 3.11.2 |
| gradio | 6.33.0 |

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.14.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONIOENCODING = "utf-8"
pytest -q tests          # 12 tests, about 1 minute
```

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
export PYTHONPATH=$(pwd)/src
pytest -q tests
```

The commands below work in both shells once the environment is set up.

## 1. Pretrained model

```bash
python scripts/download_model.py          # pyf98/librispeech_100_e_branchformer
```

**Run this first.** It writes the local paths of the downloaded model to `configs/model.yaml`, which
every other config points to; the copy in git holds the paths of the machine that produced the results.
To reuse a copy you already have:
`python scripts/download_model.py --config /path/to/config.yaml --weights /path/to/model.pth`.

## 2. Data

### Getting TORGO

TORGO is not included in this repository and must not be redistributed with it.

* University of Toronto:
  <https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html>. Download `F.tar.bz2` and
  `M.tar.bz2` (the speakers with dysarthria). The control archives `FC` and `MC` are not needed.
* Also catalogued by the Linguistic Data Consortium as **LDC2012S02**.

**Terms:** the Toronto page states that the database is free for academic (non-profit) purposes,
is provided as-is, and that publications using it must cite at least one of the papers listed there:

> F. Rudzicz, A. K. Namasivayam, and T. Wolff, "The TORGO database of acoustic and articulatory
> speech from speakers with dysarthria," *Language Resources and Evaluation*, vol. 46, no. 4,
> pp. 523-541, 2012.

### Expected folder layout

Extract the archives so that the speaker folders sit directly under one root folder:

```
TORGO/
  F01/
    Session1/
      prompts/        0001.txt, 0002.txt, ...   (transcripts)
      wav_headMic/    0001.wav, ...             (used first)
      wav_arrayMic/   0001.wav, ...             (used if the head-mic file is missing or < 0.1 s)
  F03/  F04/  M01/  M02/  M03/  M04/  M05/
```

### Build the manifest

```bash
python scripts/prepare_data.py --dataset torgo --root /path/to/TORGO --out data/torgo/manifest.csv
```

All three systems use this one manifest (3,072 utterances in our runs).

* **Held-out speakers** F03, M03 and M04 (`--test_speakers`) go entirely to `test` (`seen=0`).
* Every other dysarthric speaker is split 80/10/10 into `train`/`valid`/`test` (`seen=1`, seed 13).
* Tasks without an exact transcript (non-verbal tasks, picture descriptions) are skipped, as are
  recordings shorter than 0.1 s or longer than 20 s. This drops 30 empty head-mic files in M05
  Session 2, which has no array-mic recording to substitute.
* TORGO reuses prompts across speakers: 92.3% of test prompts also occur in training.

`--dataset uaspeech` and `--dataset manifest --input file.csv` are also supported, but no reported
result uses them.

## 3. Train

`configs/finetune.yaml` and `configs/adapter.yaml` hold the **starting defaults** (fine-tuning
lr 2e-5, adapter r=64 and lr 1e-3, 30 epochs). The reported systems override them on the command line.

### Final systems

```bash
# fine-tuned: lr 2e-4, up to 60 epochs
python -m dsr.train --config configs/finetune.yaml --override lr=2.0e-4 epochs=60 out_dir=exp/finetune_lr2e-4_ep60

# adapter: r=256, lr 3e-3, up to 60 epochs
python -m dsr.train --config configs/adapter.yaml --override "adapter={bottleneck: 256}" lr=3.0e-3 epochs=60 out_dir=exp/adapter_r256_lr3e-3_ep60
```

For the seed check, repeat both with `seed=1` and `seed=2` (the default is 42) and add `_s1` / `_s2`
to `out_dir`.

### Every other run (tuning sweep, ablation)

Each row is `python -m dsr.train --config configs/<config> --override <overrides> out_dir=exp/<run>`.

| Run (`out_dir=exp/...`) | Config | `--override` values |
|---|---|---|
| `finetune` | finetune.yaml | (none) |
| `finetune_ep60` | finetune.yaml | `epochs=60` |
| `finetune_lr1e-4` | finetune.yaml | `lr=1.0e-4` |
| `finetune_lr1e-4_ep60` | finetune.yaml | `lr=1.0e-4 epochs=60` |
| `adapter` | adapter.yaml | (none) |
| `adapter_r16` | adapter.yaml | `"adapter={bottleneck: 16}"` |
| `adapter_r32` | adapter.yaml | `"adapter={bottleneck: 32}"` |
| `adapter_r128` | adapter.yaml | `"adapter={bottleneck: 128}"` |
| `adapter_upper` | adapter.yaml | `"adapter={bottleneck: 64, layers: [6, 7, 8, 9, 10, 11]}"` |
| `adapter_lr3e-3` | adapter.yaml | `lr=3.0e-3` |
| `adapter_lr5e-3` | adapter.yaml | `lr=5.0e-3` |
| `adapter_r128_lr3e-3` | adapter.yaml | `"adapter={bottleneck: 128}" lr=3.0e-3` |
| `adapter_r128_lr5e-3` | adapter.yaml | `"adapter={bottleneck: 128}" lr=5.0e-3` |
| `adapter_r128_lr3e-3_ep60` | adapter.yaml | `"adapter={bottleneck: 128}" lr=3.0e-3 epochs=60` |

Settings were chosen on validation loss only. All runs share the manifest, loss (ESPnet hybrid
CTC/attention with SpecAugment), warm-up + cosine schedule, `max_batch_seconds: 120`, mixed precision
and early stopping (best validation loss, patience 5). On a 12 GB RTX 4080 Laptop each run took about
6-15 minutes; lower `max_batch_seconds` if you run out of memory, and add `--resume` to continue an
interrupted run.

Each run writes its checkpoint, `train_log.jsonl` and `train_summary.json` (trainable parameters,
checkpoint size, best epoch, validation loss, training time, peak GPU memory) to `exp/<run>/`.

### Trained weights

`exp/` is not in git, so the checkpoints are not part of this repository. They are distributed
separately as `final_weights.zip` (about 450 MB): the fine-tuned and adapter checkpoints for seeds
42, 1 and 2, with their training logs. Extract it at the repository root so the files land in
`exp/<run>/`. To retrain instead, use the commands above; exact numbers can differ slightly between machines.

## 4. Evaluate

The main comparison (after training the two final systems):

```bash
python -m dsr.evaluate --config configs/eval_final.yaml    # add --limit 50 for a quick check
python scripts/make_report.py --results results_final
python scripts/paper_extras.py
```

The other result folders (each needs the runs named in its config):

| Config | Output | Contents | Extra step |
|---|---|---|---|
| `eval.yaml` | `results/` | default settings | |
| `eval_fairness.yaml` | `results_fairness/` | fine-tuning lr and epochs | |
| `eval_lr_sweep.yaml` | `results_lr_sweep/` | adapter lr sweep | |
| `eval_ablation.yaml` | `results_ablation/` | adapter size and placement | |
| `eval_step1.yaml` | `results_step1/` | 60-epoch runs | `python scripts/subset_report.py --results results_step1` |
| `eval_seeds.yaml` | `results_seeds/` | three seeds | `python scripts/seed_summary.py --results results_seeds` |

Run `python scripts/make_report.py --results <folder>` after each one. `make_paper_figs.py` reads all
of the result folders: `python scripts/make_paper_figs.py . results_final/paper_figs`.

Every system uses identical beam search settings (`decode:` in each config: beam 10, CTC weight 0.3).
The outputs are:

* `metrics_overall.csv`: WER and CER with 95% bootstrap CIs, substitutions/deletions/insertions, exact-match rate
* `metrics_by_{speaker,severity,seen,utt_type}.csv`
* `efficiency.csv`: total and trained parameters, extra storage, training time, mean and p90 latency, real-time factor
* `comparisons.csv`: paired bootstrap of WER/CER differences
* `report.md` with paste-ready tables and three figures
* `hyps_<system>.csv`: per-utterance transcripts. These are **not in git** because they contain TORGO
  prompt texts; evaluation regenerates them.

## 5. Speak and Compare demo

After training the two final systems:

```bash
python demo/app.py --config configs/eval_final.yaml           # http://localhost:7860
python demo/app.py --config configs/eval_final.yaml --share   # temporary public link
```

Record or upload audio to see the three transcriptions side by side with their latency. Type what
was said to also see each model's WER and CER for that recording; without it those columns stay empty.

## Default-settings pipeline

```bash
bash scripts/run_all.sh /path/to/TORGO
```

This runs data preparation, both training runs with the **default** settings and `eval.yaml`. It
reproduces `results/`, not the final systems; use the commands in sections 3 and 4 for those.
