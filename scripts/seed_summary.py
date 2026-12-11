"""Summarise a multi-seed evaluation (configs/eval_seeds.yaml).

Expects systems named <method>_s<seed> in <results>/hyps_*.csv, e.g. finetune_s42,
adapter_s1. Writes <results>/seeds.md with:
  * per-seed WER/CER on all test utterances, held-out speakers and held-out new prompts
  * mean and sample standard deviation across seeds for each method
  * the paired bootstrap WER gap (B - A) for every matched seed, plus the mean gap

Usage:
    python scripts/seed_summary.py --results results_seeds [--a finetune --b adapter]
"""
import argparse
import csv
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsr.metrics import paired_bootstrap  # noqa: E402

INT_FIELDS = ("word_errors", "word_ref", "char_errors", "char_ref", "w_sub", "w_del", "w_ins")
NAME = re.compile(r"^(?P<method>.+)_s(?P<seed>\d+)$")


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in INT_FIELDS:
            r[k] = int(r[k])
    return {r["utt_id"]: r for r in rows}


def rate(rows, err, ref):
    """Corpus-level error rate in %: total errors / total reference length."""
    return 100 * sum(r[err] for r in rows) / max(sum(r[ref] for r in rows), 1)


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_seeds")
    ap.add_argument("--manifest", default="data/torgo/manifest.csv")
    ap.add_argument("--a", default="finetune", help="method A (gap is B - A)")
    ap.add_argument("--b", default="adapter", help="method B")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()

    res = Path(a.results)
    with open(a.manifest, encoding="utf-8") as f:
        train_texts = {r["text"] for r in csv.DictReader(f) if r["split"] == "train"}

    runs = defaultdict(dict)  # method -> seed -> hyps
    for p in sorted(res.glob("hyps_*.csv")):
        m = NAME.match(p.stem[len("hyps_"):])
        if m:
            runs[m["method"]][int(m["seed"])] = load(p)
    if a.a not in runs or a.b not in runs:
        sys.exit(f"need hyps_{a.a}_s<seed>.csv and hyps_{a.b}_s<seed>.csv in {res}")

    ids = list(next(iter(runs[a.a].values())))
    first = next(iter(runs[a.a].values()))
    subsets = {
        "all": ids,
        "held-out": [u for u in ids if first[u]["seen"] == "0"],
        "held-out, new prompt": [u for u in ids if first[u]["seen"] == "0" and first[u]["ref"] not in train_texts],
    }

    md = [f"# Seed variation ({res})\n", "## Per-seed WER (%)\n",
          "| Method | Seed | " + " | ".join(f"WER {k} (n={len(v)})" for k, v in subsets.items()) + " | CER all |",
          "|---" * (len(subsets) + 3) + "|"]
    agg = defaultdict(lambda: defaultdict(list))
    for method in (a.a, a.b):
        for seed, h in sorted(runs[method].items()):
            cells = []
            for sub, us in subsets.items():
                w = rate([h[u] for u in us], "word_errors", "word_ref")
                agg[method][sub].append(w)
                cells.append(f"{w:.2f}")
            c = rate([h[u] for u in ids], "char_errors", "char_ref")
            agg[method]["cer"].append(c)
            md.append(f"| {method} | {seed} | " + " | ".join(cells) + f" | {c:.2f} |")

    md += ["", "## Mean ± SD across seeds (%)\n",
           "| Method | Seeds | " + " | ".join(f"WER {k}" for k in subsets) + " | CER all |",
           "|---" * (len(subsets) + 3) + "|"]
    for method in (a.a, a.b):
        n = len(runs[method])
        cells = [f"{st.mean(agg[method][k]):.2f} ± {sd(agg[method][k]):.2f}" for k in list(subsets) + ["cer"]]
        md.append(f"| {method} | {n} | " + " | ".join(cells) + " |")

    seeds = sorted(set(runs[a.a]) & set(runs[a.b]))
    md += ["", f"## Paired WER gap {a.b} − {a.a} for matched seeds (pp, 95% bootstrap CI)\n",
           "| Seed | " + " | ".join(subsets) + " |", "|---" * (len(subsets) + 1) + "|"]
    gaps = defaultdict(list)
    for seed in seeds:
        A, B = runs[a.a][seed], runs[a.b][seed]
        cells = []
        for sub, us in subsets.items():
            d = paired_bootstrap([A[u]["word_errors"] for u in us], [B[u]["word_errors"] for u in us],
                                 [A[u]["word_ref"] for u in us], a.bootstrap)
            gaps[sub].append(100 * d["diff"])
            sig = "" if (d["ci_low"] <= 0 <= d["ci_high"]) else " *"
            cells.append(f"{100*d['diff']:+.2f} ({100*d['ci_low']:+.2f} to {100*d['ci_high']:+.2f}){sig}")
        md.append(f"| {seed} | " + " | ".join(cells) + " |")
    md.append("| mean ± SD | " + " | ".join(f"{st.mean(gaps[k]):+.2f} ± {sd(gaps[k]):.2f}" for k in subsets) + " |")
    md += ["", "\\* = the 95% CI excludes zero for that seed."]

    out = res / "seeds.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
