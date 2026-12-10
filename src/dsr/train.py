"""Shared training loop for Approach 2 (fine-tune) and Approach 3 (adapter).

Both approaches use this same script, the same manifest, the same train/valid
splits, the same loss (ESPnet hybrid CTC/attention, SpecAugment on) and the same
early-stopping rule. Only ``mode`` and the learning rate differ, so differences in
results come from the adaptation method and not from the training setup.

Usage:
    python -m dsr.train --config configs/finetune.yaml
    python -m dsr.train --config configs/adapter.yaml
    python -m dsr.train --config configs/adapter.yaml --resume
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .adapters import (AdapterConfig, freeze_batchnorm_stats, inject_adapters,
                       set_trainable, trainable_state_dict)
from .data import make_loader, read_manifest
from .model import (build_text_tokenizer, count_parameters, file_size_mb,
                    load_asr_model, load_yaml, resolve_model_paths)

DEFAULTS = {
    "mode": "finetune",
    "seed": 42,
    "epochs": 30,
    "lr": 2.0e-5,
    "weight_decay": 0.01,
    "warmup_steps": 500,
    "max_batch_seconds": 120.0,
    "grad_accum": 1,
    "clip_grad": 1.0,
    "patience": 5,
    "select_metric": "loss",   # loss | cer_ctc | acc
    "num_workers": 2,
    "amp": True,
    "device": "auto",
    "max_steps": None,         # optional hard cap (debug)
    "train_splits": ["train"],
    "valid_splits": ["valid"],
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _to(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def run_epoch(model, loader, device, optimizer=None, scheduler=None, scaler=None,
              amp=False, grad_accum=1, clip_grad=1.0, max_steps=None, step0=0):
    """One pass over ``loader``. Trains if an optimizer is given, else evaluates."""
    train = optimizer is not None
    model.train(train)
    if train:
        freeze_batchnorm_stats(model)
    sums, total_w, step = defaultdict(float), 0.0, step0
    params = [p for p in model.parameters() if p.requires_grad]
    use_cuda_amp = amp and device.startswith("cuda")
    if train:
        optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        b = _to(batch, device)
        with torch.set_grad_enabled(train), torch.autocast("cuda", enabled=use_cuda_amp):
            loss, stats, weight = model(
                speech=b["speech"], speech_lengths=b["speech_lengths"],
                text=b["text"], text_lengths=b["text_lengths"],
            )
        if train:
            loss_s = loss / grad_accum
            (scaler.scale(loss_s) if scaler else loss_s).backward()
            if (i + 1) % grad_accum == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(params, clip_grad)
                if torch.isfinite(gnorm):
                    (scaler.step(optimizer) if scaler else optimizer.step())
                if scaler:
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
        w = float(weight) if weight is not None else float(b["speech"].size(0))
        total_w += w
        for k, v in stats.items():
            if v is not None:
                sums[k] += float(v) * w
        if max_steps and step >= max_steps:
            break
    return {k: v / max(total_w, 1e-8) for k, v in sums.items()}, step


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt")
    ap.add_argument("--override", nargs="*", default=[], help="key=value pairs, e.g. lr=1e-4 epochs=2")
    a = ap.parse_args(argv)

    cfg = dict(DEFAULTS)
    cfg.update(load_yaml(a.config))
    for kv in a.override:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    mode = cfg["mode"]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg["device"])
    set_seed(cfg["seed"])

    base_config, base_model = resolve_model_paths(cfg)
    model, train_args = load_asr_model(base_config, base_model, device)
    tok = build_text_tokenizer(train_args)

    adapter_cfg = None
    if mode == "adapter":
        adapter_cfg = AdapterConfig.from_dict(cfg.get("adapter"))
        layers = inject_adapters(model, adapter_cfg)
        print(f"Adapters added to encoder blocks {layers}")
    set_trainable(model, mode, adapter_cfg)
    total, trainable = count_parameters(model)
    print(f"[{mode}] parameters: total={total:,} trainable={trainable:,} ({100*trainable/total:.2f}%)")

    train_rows = read_manifest(cfg["manifest"], cfg["train_splits"])
    valid_rows = read_manifest(cfg["manifest"], cfg["valid_splits"])
    ignore_id = getattr(model, "ignore_id", -1)
    train_loader, train_sampler = make_loader(train_rows, tok.text_to_ids, cfg["max_batch_seconds"],
                                              True, cfg["num_workers"], cfg["seed"], ignore_id)
    valid_loader, _ = make_loader(valid_rows, tok.text_to_ids, cfg["max_batch_seconds"],
                                  False, cfg["num_workers"], cfg["seed"], ignore_id)
    print(f"train: {len(train_rows)} utts / {sum(u.duration for u in train_rows)/3600:.2f} h, "
          f"valid: {len(valid_rows)} utts")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    steps_per_epoch = max(1, len(train_loader) // cfg["grad_accum"])
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, cfg["warmup_steps"], total_steps))
    scaler = torch.amp.GradScaler("cuda") if (cfg["amp"] and device.startswith("cuda")) else None

    sel = cfg["select_metric"]
    higher_better = sel == "acc"
    best, best_epoch, bad, start_epoch, step, elapsed = None, -1, 0, 0, 0, 0.0
    history = []
    last_path = out / "last.pt"
    if a.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["trainable"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        best, best_epoch, bad = ck["best"], ck["best_epoch"], ck["bad"]
        start_epoch, step, elapsed, history = ck["epoch"] + 1, ck["step"], ck["elapsed"], ck["history"]
        print(f"Resumed from epoch {ck['epoch']}")
    elif (out / "train_log.jsonl").exists():
        (out / "train_log.jsonl").unlink()  # fresh run: do not mix logs

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, cfg["epochs"]):
        train_sampler.set_epoch(epoch)
        t0 = time.time()
        tr, step = run_epoch(model, train_loader, device, optimizer, scheduler, scaler, cfg["amp"],
                             cfg["grad_accum"], cfg["clip_grad"], cfg["max_steps"], step)
        train_time = time.time() - t0
        elapsed += train_time
        va, _ = run_epoch(model, valid_loader, device, amp=cfg["amp"])
        score = va.get(sel)
        if score is None:
            raise KeyError(f"select_metric '{sel}' not in validation stats {list(va)}")
        improved = best is None or (score > best if higher_better else score < best)
        rec = {"epoch": epoch, "step": step, "train_seconds": round(train_time, 1),
               "lr": scheduler.get_last_lr()[0],
               **{f"train_{k}": round(v, 5) for k, v in tr.items()},
               **{f"valid_{k}": round(v, 5) for k, v in va.items()}}
        history.append(rec)
        with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch}: train_loss={tr.get('loss', float('nan')):.3f} "
              f"valid_loss={va.get('loss', float('nan')):.3f} valid_{sel}={score:.4f} "
              f"({train_time:.0f}s){' *' if improved else ''}")

        if improved:
            best, best_epoch, bad = score, epoch, 0
            if mode == "finetune":
                torch.save(model.state_dict(), out / "model.pth")
            else:
                torch.save(trainable_state_dict(model), out / "adapter.pth")
                with open(out / "adapter_config.yaml", "w", encoding="utf-8") as f:
                    yaml.safe_dump(adapter_cfg.to_dict(), f)
        else:
            bad += 1

        torch.save({"trainable": trainable_state_dict(model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best": best, "best_epoch": best_epoch,
                    "bad": bad, "epoch": epoch, "step": step, "elapsed": elapsed,
                    "history": history}, last_path)
        if bad >= cfg["patience"] or (cfg["max_steps"] and step >= cfg["max_steps"]):
            print(f"Stopping early at epoch {epoch} (best epoch {best_epoch})")
            break

    ckpt = out / ("model.pth" if mode == "finetune" else "adapter.pth")
    summary = {
        "mode": mode,
        "base_config": base_config,
        "base_model": base_model,
        "checkpoint": str(ckpt),
        "checkpoint_mb": round(file_size_mb(ckpt), 3),
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / total, 4),
        "best_epoch": best_epoch,
        f"best_valid_{sel}": best,
        "epochs_run": len(history),
        "train_seconds": round(elapsed, 1),
        "train_hours": round(elapsed / 3600, 3),
        "peak_gpu_mem_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                            if device.startswith("cuda") else None),
        "device": device,
        "train_utts": len(train_rows),
        "valid_utts": len(valid_rows),
        "config": {k: v for k, v in cfg.items()},
    }
    if adapter_cfg:
        summary["adapter"] = adapter_cfg.to_dict()
    with open(out / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ["mode", "trainable_params", "trainable_pct",
                                               "checkpoint_mb", "best_epoch", "train_hours"]}))


if __name__ == "__main__":
    main()
