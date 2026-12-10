# Fine-Tuned vs Adapter-Enhanced E-Branchformer for Dysarthric Speech Recognition

LBYCPH3 Design Project, Group 2 (E27): Alado, Gregorio, Lim, Millares, Narte.

All three systems start from the same pretrained **LibriSpeech-100h E-Branchformer** (ESPnet):

| Approach | What is trained | Code |
|---|---|---|
| 1. Baseline | nothing (pretrained model as is) | `dsr.decode` (`kind: baseline`) |
| 2. Conventional fine-tuning | **all** parameters, on dysarthric speech | `dsr.train` with `configs/finetune.yaml` |
| 3. Adapter-enhanced | pretrained weights **frozen**; a bottleneck adapter added after every encoder block is trained | `dsr.adapters` + `dsr.train` with `configs/adapter.yaml` |

The adapter (`src/dsr/adapters.py`) is `y = x + W_up·ReLU(W_down·LayerNorm(x))` with bottleneck `r` (default 64).
`W_up` starts at zero, so before training the adapter model gives exactly the baseline's output
(checked by `test_adapter_zero_init_is_identity`). Only the adapter weights are saved, so each
adapted model costs a few MB on top of the shared base model instead of a full copy.

## Project layout

```
configs/        model.yaml (pretrained paths), finetune.yaml, adapter.yaml, eval.yaml
scripts/        download_model.py, prepare_data.py, make_report.py, run_all.sh
src/dsr/        data.py, model.py, adapters.py, train.py, decode.py, metrics.py, evaluate.py
demo/app.py     "Speak and Compare" web demo (Gradio)
tests/          tiny-model end-to-end tests (no download needed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
export PYTHONPATH=$(pwd)/src                            # Windows: set PYTHONPATH=%cd%\src
pytest -q tests                                         # 12 tests, ~1 min on CPU
```

## 1. Pretrained model

```bash
python scripts/download_model.py                        # pyf98/librispeech_100_e_branchformer
# or reuse a copy you already have (e.g. the one ECHO-Bench uses):
python scripts/download_model.py --config /path/to/config.yaml --weights /path/to/valid.acc.ave.pth
```

This writes `configs/model.yaml`, which every other config points to.

## 2. Data: one manifest for all three systems

```bash
python scripts/prepare_data.py --dataset torgo --root /data/TORGO --out data/torgo/manifest.csv
```

Split rules (printed as a per-speaker table when the script runs):

* **Held-out speakers** (`--test_speakers`, TORGO default `F03,M03,M04`, one per severity) go
  entirely to `test` (`seen=0`), so you get speaker-independent results.
* Every other dysarthric speaker is split 80/10/10 into `train`/`valid`/`test` (`seen=1`).
* Control speakers are excluded (training uses dysarthric speech only); add `--include_controls` to change that.
* TORGO tasks without an exact transcript (non-verbal tasks, picture descriptions) are skipped.
* The script reports how many test prompts also appear in training. TORGO reuses prompts
  across speakers, so put this number next to the WER.

UASpeech (isolated words, microphone M5 only so channels are not mixed):
`--dataset uaspeech --root /data/UASpeech`. An existing CSV (path, text, speaker columns) can be
converted with `--dataset manifest --input file.csv` (column names via `--col_*`).

## 3. Train the two adapted systems

```bash
python -m dsr.train --config configs/finetune.yaml      # -> exp/finetune/model.pth
python -m dsr.train --config configs/adapter.yaml       # -> exp/adapter/adapter.pth
python -m dsr.train --config configs/adapter.yaml --resume   # continue after a Colab disconnect
python -m dsr.train --config configs/adapter.yaml --override adapter="{bottleneck: 32}" out_dir=exp/adapter_r32
```

Both runs share the manifest, splits, loss (ESPnet hybrid CTC/attention with SpecAugment), schedule
(warm-up + cosine), batch size, seed and early stopping (best validation loss, patience 5). Only the
trainable parameters and the learning rate differ (2e-5 for full fine-tuning, 1e-3 for adapters).
Each run writes `train_log.jsonl` and `train_summary.json`, which hold the trainable parameter count,
checkpoint size, training time and peak GPU memory.

On a Colab T4, use `max_batch_seconds: 120` with `amp: true`. Lower it if you run out of memory.

## 4. Evaluate on the same test recordings

```bash
python -m dsr.evaluate --config configs/eval.yaml       # add --limit 50 for a quick check
python scripts/make_report.py --results results
```

Every system uses identical beam search settings (`decode:` in `eval.yaml`). The outputs are:

* `metrics_overall.csv`: WER and CER with 95% bootstrap CIs, substitutions/deletions/insertions, exact-match rate
* `metrics_by_{speaker,severity,seen,utt_type}.csv`
* `efficiency.csv`: total and trained parameters, extra storage, training time, mean and p90 latency, real-time factor
* `comparisons.csv`: paired bootstrap of WER/CER differences (baseline→fine-tuned, baseline→adapter, fine-tuned→adapter)
* `report.md` with paste-ready tables, plus `fig_wer_cer_overall.png`, `fig_wer_by_severity.png` and `fig_wer_vs_trainable.png`

## 5. Speak and Compare demo

```bash
python demo/app.py --config configs/eval.yaml           # http://localhost:7860
python demo/app.py --config configs/eval.yaml --share   # public link, e.g. from Colab
```

Record or upload audio to see the three transcriptions side by side with their latency. If you
type what was said, the demo also shows each model's WER and CER for that recording.

## Everything at once

```bash
bash scripts/run_all.sh /data/TORGO
```

## Suggested experiments for the paper

* Adapter size: `bottleneck` 16 / 32 / 64 / 128, to show the accuracy vs trained-parameter trade-off.
* Adapter placement: all blocks vs upper half (`layers: [6, 7, 8, 9, 10, 11]`).
* Seen vs unseen speakers, read from `metrics_by_seen.csv`.
