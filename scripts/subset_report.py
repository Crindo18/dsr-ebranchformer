"""WER on the generalisation subsets, for every system in a results folder.

Subsets (test split only):
    all                  every test utterance
    held-out             speakers never seen in training (seen = 0)
    held-out, new prompt held-out speakers AND the prompt text never occurs in training
    seen speakers        speakers that also appear in training (seen = 1)

The new-prompt subset is small (about 110 utterances), so its 95% bootstrap CIs are wide.
Report it; do not use it to choose settings (it is test data).

Usage:
    python scripts/subset_report.py --results results_step1
    python scripts/subset_report.py --results results_step1 --pair finetune_lr1e-4_ep60 adapter_r256_lr3e-3_ep60
Writes <results>/subsets.md.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsr.metrics import paired_bootstrap, summarise  # noqa: E402

INT_FIELDS = ("word_errors", "word_ref", "char_errors", "char_ref", "w_sub", "w_del", "w_ins")


def load_hyps(path: Path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in INT_FIELDS:
                r[k] = int(r[k])
            rows[r["utt_id"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_step1")
    ap.add_argument("--manifest", default="data/torgo/manifest.csv")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"), action="append", default=[],
                    help="also report the paired WER difference B - A on every subset")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()

    res = Path(a.results)
    with open(a.manifest, encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    train_texts = {r["text"] for r in manifest if r["split"] == "train"}

    hyps = {p.stem[len("hyps_"):]: load_hyps(p) for p in sorted(res.glob("hyps_*.csv"))}
    if not hyps:
        sys.exit(f"no hyps_*.csv in {res} - run python -m dsr.evaluate first")
    first = next(iter(hyps.values()))
    ids = list(first)
    subsets = {
        "all": ids,
        "held-out": [u for u in ids if first[u]["seen"] == "0"],
        "held-out, new prompt": [u for u in ids if first[u]["seen"] == "0" and first[u]["ref"] not in train_texts],
        "seen speakers": [u for u in ids if first[u]["seen"] == "1"],
    }

    md = [f"# WER (%) by generalisation subset ({res})\n",
          "95% bootstrap CI in brackets. 'New prompt' = reference text never occurs in the training split.\n",
          "| System | " + " | ".join(f"{k} (n={len(v)})" for k, v in subsets.items()) + " |",
          "|---" * (len(subsets) + 1) + "|"]
    for name, h in hyps.items():
        cells = []
        for us in subsets.values():
            s = summarise([h[u] for u in us], a.bootstrap)
            cells.append(f"{100*s['wer']:.2f} [{100*s['wer_ci_low']:.1f}, {100*s['wer_ci_high']:.1f}]")
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    for an, bn in a.pair:
        md += ["", f"## Paired WER difference: {bn} − {an} (pp)\n",
               "| Subset | Utts | Diff | 95% CI | Significant |", "|---|---|---|---|---|"]
        for sub, us in subsets.items():
            d = paired_bootstrap([hyps[an][u]["word_errors"] for u in us],
                                 [hyps[bn][u]["word_errors"] for u in us],
                                 [hyps[an][u]["word_ref"] for u in us], a.bootstrap)
            sig = d["ci_high"] < 0 or d["ci_low"] > 0
            md.append(f"| {sub} | {len(us)} | {100*d['diff']:+.2f} | "
                      f"{100*d['ci_low']:+.2f} to {100*d['ci_high']:+.2f} | {'yes' if sig else 'no'} |")

    out = res / "subsets.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
