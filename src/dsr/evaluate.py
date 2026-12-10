"""Score all three systems on the same held-out test recordings.

Outputs (in ``results_dir``):
    hyps_<system>.csv     per-utterance reference, hypothesis, errors, latency
    metrics_overall.csv   WER, CER (+95% bootstrap CI), S/D/I, sentence accuracy
    metrics_by_<group>.csv  same metrics split by speaker / severity / seen / utt_type
    efficiency.csv        parameters, trainable parameters, storage, latency, RTF
    comparisons.csv       paired bootstrap of WER/CER differences vs the baseline
    summary.json          everything above in one file (used by scripts/make_report.py)

Usage:
    python -m dsr.evaluate --config configs/eval.yaml
    python -m dsr.evaluate --config configs/eval.yaml --limit 50   # quick check
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import load_audio, normalize_text, read_manifest
from .decode import load_systems_from_config
from .metrics import paired_bootstrap, summarise, utterance_errors
from .model import load_yaml
from .train import pick_device

GROUPS = ["speaker", "severity", "seen", "utt_type", "dataset"]


def write_csv(path: Path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def train_summary_for(system_cfg: dict) -> dict:
    ck = system_cfg.get("checkpoint")
    if not ck:
        return {}
    p = Path(ck)
    p = (p if p.is_dir() else p.parent) / "train_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test utterances")
    ap.add_argument("--systems", nargs="*", default=None, help="subset of system names")
    a = ap.parse_args(argv)

    cfg = load_yaml(a.config)
    if a.systems:
        cfg["systems"] = [s for s in cfg["systems"] if s["name"] in a.systems]
    device = pick_device(cfg.get("device", "auto"))
    out = Path(cfg.get("results_dir", "results"))
    out.mkdir(parents=True, exist_ok=True)
    n_boot = int(cfg.get("bootstrap", 1000))

    test = read_manifest(cfg["manifest"], cfg.get("test_splits", ["test"]))
    if a.limit:
        test = test[: a.limit]
    print(f"test set: {len(test)} utterances, {len({u.speaker for u in test})} speakers")

    systems = load_systems_from_config(cfg, device)
    sys_cfgs = {s["name"]: s for s in cfg["systems"]}

    # Warm-up so first-call overhead does not count toward latency.
    warm = load_audio(test[0].path)
    for s in systems.values():
        s.transcribe(warm)

    per_sys = {}
    for name, s in systems.items():
        rows = []
        for i, u in enumerate(test):
            wav = load_audio(u.path)
            r = s.transcribe(wav)
            ref = normalize_text(u.text, s.case)
            e = utterance_errors(ref, r["text"])
            dur = len(wav) / 16000
            rows.append({"utt_id": u.utt_id, "speaker": u.speaker, "severity": u.severity,
                         "seen": u.seen, "utt_type": u.utt_type, "dataset": u.dataset,
                         "ref": ref, "hyp": r["text"], **e,
                         "duration": dur, "latency": r["latency"]})
            if (i + 1) % 200 == 0:
                print(f"  {name}: {i+1}/{len(test)}")
        per_sys[name] = rows
        write_csv(out / f"hyps_{name}.csv", rows)

    # ---------------------------------------------------------------- accuracy
    overall = []
    for name, rows in per_sys.items():
        overall.append({"system": name, "kind": systems[name].kind, **summarise(rows, n_boot)})
    write_csv(out / "metrics_overall.csv", overall)

    by_group = {}
    for g in GROUPS:
        table = []
        for name, rows in per_sys.items():
            buckets = defaultdict(list)
            for r in rows:
                buckets[str(r[g])].append(r)
            if len(buckets) == 1 and "" in buckets:
                continue
            for key in sorted(buckets):
                table.append({"system": name, g: key, **summarise(buckets[key], n_boot)})
        if table:
            by_group[g] = table
            write_csv(out / f"metrics_by_{g}.csv", table)

    # -------------------------------------------------------------- efficiency
    eff = []
    for name, s in systems.items():
        rows = per_sys[name]
        lat = np.array([r["latency"] for r in rows])
        dur = np.array([r["duration"] for r in rows])
        ts = train_summary_for(sys_cfgs[name])
        eff.append({
            "system": name, "kind": s.kind,
            "total_params": s.total_params,
            "trainable_params": s.trainable_params,
            "trainable_pct": round(100 * s.trainable_params / s.total_params, 4),
            "stored_mb": s.stored_mb,
            "train_hours": ts.get("train_hours", 0.0),
            "peak_train_gpu_mb": ts.get("peak_gpu_mem_mb"),
            "latency_mean_s": float(lat.mean()),
            "latency_p90_s": float(np.quantile(lat, 0.9)),
            "rtf": float(lat.sum() / max(dur.sum(), 1e-9)),
            "device": device,
        })
    write_csv(out / "efficiency.csv", eff)

    # ------------------------------------------------------------- comparisons
    comps = []
    ref_name = cfg.get("reference_system", "baseline")
    names = list(per_sys)
    pairs = [(ref_name, n) for n in names if n != ref_name and ref_name in per_sys]
    if "finetune" in per_sys and "adapter" in per_sys:
        pairs.append(("finetune", "adapter"))
    for a_name, b_name in pairs:
        A = {r["utt_id"]: r for r in per_sys[a_name]}
        B = [r for r in per_sys[b_name]]
        for unit, ek, nk in [("wer", "word_errors", "word_ref"), ("cer", "char_errors", "char_ref")]:
            res = paired_bootstrap([A[r["utt_id"]][ek] for r in B], [r[ek] for r in B],
                                   [r[nk] for r in B], n_boot)
            comps.append({"a": a_name, "b": b_name, "metric": unit, **res,
                          "significant": res["ci_high"] < 0 or res["ci_low"] > 0})
    write_csv(out / "comparisons.csv", comps)

    summary = {"test_utts": len(test), "overall": overall, "by_group": by_group,
               "efficiency": eff, "comparisons": comps, "decode": cfg.get("decode", {})}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n system      WER     CER   trainable   stored MB   RTF")
    for o, e in zip(overall, eff):
        print(f" {o['system']:<10} {o['wer']*100:6.2f}% {o['cer']*100:6.2f}%  "
              f"{e['trainable_params']:>10,}  {e['stored_mb']:>9.2f}  {e['rtf']:.3f}")
    print(f"\nResults written to {out}/")


if __name__ == "__main__":
    main()
