"""Numbers the paper needs that dsr.evaluate does not print.

Run after:  python -m dsr.evaluate --config configs/eval_final.yaml
Usage:      python scripts/paper_extras.py [--manifest data/torgo/manifest.csv]
                                           [--results results_final] [--exp exp]
Writes <results>/paper_extras.md with:
  1. Table II  - utterances and hours per speaker and split
  2. Table IV  - best epoch / epochs run / best validation loss of every training run
                 (documents that the tuned settings were picked on validation loss)
  3. Prompt-overlap check - WER on test prompts that also occur in training vs. new prompts
  4. Table IX candidates - held-out utterances where the three systems differ
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsr.metrics import paired_bootstrap, summarise  # noqa: E402

SYSTEMS = ["baseline", "finetune", "adapter"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/torgo/manifest.csv")
    ap.add_argument("--results", default="results_final")
    ap.add_argument("--exp", default="exp")
    ap.add_argument("--samples", type=int, default=4, help="candidates per held-out speaker")
    a = ap.parse_args()
    res = Path(a.results)
    md = []

    # 1. Table II --------------------------------------------------------------
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    cnt = defaultdict(lambda: defaultdict(int))
    hrs = defaultdict(float)
    sev = {}
    for r in rows:
        cnt[r["speaker"]][r["split"]] += 1
        hrs[r["split"]] += float(r["duration"]) / 3600
        sev[r["speaker"]] = r["severity"]
    md += ["## Table II: utterances per speaker\n",
           "| Speaker | Severity | Train | Valid | Test | Total |", "|---|---|---|---|---|---|"]
    tot = defaultdict(int)
    for spk in sorted(cnt):
        c = cnt[spk]
        n = sum(c.values())
        for k in ("train", "valid", "test"):
            tot[k] += c[k]
        md.append(f"| {spk} | {sev[spk]} | {c['train']} | {c['valid']} | {c['test']} | {n} |")
    all_h = sum(hrs.values())
    md += [f"| **Total** | | {tot['train']} | {tot['valid']} | {tot['test']} | {sum(tot.values())} |", "",
           f"Hours: train {hrs['train']:.2f} h, valid {hrs['valid']:.2f} h, test {hrs['test']:.2f} h, "
           f"total {all_h:.2f} h", ""]
    train_texts = {r["text"] for r in rows if r["split"] == "train"}

    # 2. Training runs ----------------------------------------------------------
    md += ["## Table IV: training runs (selection = lowest validation loss)\n",
           "| Run | Mode | Peak lr | Best epoch | Epochs run | Best valid loss | Train h | Peak GPU MB |",
           "|---|---|---|---|---|---|---|---|"]
    for ts in sorted(Path(a.exp).glob("*/train_summary.json")):
        s = json.loads(ts.read_text())
        loss = next((v for k, v in s.items() if k.startswith("best_valid_")), None)
        md.append(f"| {ts.parent.name} | {s['mode']} | {s['config'].get('lr')} | {s['best_epoch']} | "
                  f"{s['epochs_run']} | {loss:.4f} | {s['train_hours']:.3f} | {s.get('peak_gpu_mem_mb')} |")
    md.append("")

    # 3. Prompt overlap -----------------------------------------------------------
    hyps = {}
    for name in SYSTEMS:
        p = res / f"hyps_{name}.csv"
        if not p.exists():
            sys.exit(f"{p} missing - run: python -m dsr.evaluate --config configs/eval_final.yaml")
        hyps[name] = {r["utt_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}
    ids = list(hyps["baseline"])
    for name in SYSTEMS:
        for r in hyps[name].values():
            for k in ("word_errors", "word_ref", "char_errors", "char_ref", "w_sub", "w_del", "w_ins"):
                r[k] = int(r[k])
    md += ["## Prompt overlap: WER (%) on prompts seen vs not seen in training\n",
           "| Test group | Prompt in train? | Utts | Baseline | Fine-tuned | Adapter | Adapter − FT (95% CI) |",
           "|---|---|---|---|---|---|---|"]
    for grp_name, grp in [("All", lambda r: True), ("Held-out speakers", lambda r: r["seen"] == "0"),
                          ("Seen speakers", lambda r: r["seen"] == "1")]:
        for ov_name, ov in [("any", None), ("yes", True), ("no", False)]:
            sel = [u for u in ids if grp(hyps["baseline"][u])
                   and (ov is None or (hyps["baseline"][u]["ref"] in train_texts) == ov)]
            if not sel:
                continue
            w = {n: summarise([hyps[n][u] for u in sel], 200)["wer"] * 100 for n in SYSTEMS}
            d = paired_bootstrap([hyps["finetune"][u]["word_errors"] for u in sel],
                                 [hyps["adapter"][u]["word_errors"] for u in sel],
                                 [hyps["finetune"][u]["word_ref"] for u in sel])
            md.append(f"| {grp_name} | {ov_name} | {len(sel)} | {w['baseline']:.2f} | {w['finetune']:.2f} | "
                      f"{w['adapter']:.2f} | {100*d['diff']:+.2f} ({100*d['ci_low']:+.2f} to {100*d['ci_high']:+.2f}) |")
    md += ["", "If fine-tuning's lead over the adapter shrinks or disappears on new prompts, the lead comes "
           "from the fine-tuned decoder learning the TORGO prompt list rather than from better acoustics.", ""]

    # 4. Sample candidates ----------------------------------------------------------
    md += ["## Table IX candidates (held-out speakers, systems disagree)\n"]
    by_spk = defaultdict(list)
    for u in ids:
        b, f, ad = (hyps[n][u] for n in SYSTEMS)
        if b["seen"] != "0" or len({b["hyp"], f["hyp"], ad["hyp"]}) < 3 or b["word_ref"] < 3:
            continue
        by_spk[b["speaker"]].append(u)
    for spk, us in sorted(by_spk.items()):
        us.sort(key=lambda u: -(hyps["baseline"][u]["word_errors"] - min(hyps["finetune"][u]["word_errors"],
                                                                       hyps["adapter"][u]["word_errors"])))
        for u in us[: a.samples]:
            md += [f"**{u}** ({spk}, {hyps['baseline'][u]['severity']})", "",
                   f"- Reference: {hyps['baseline'][u]['ref']}"]
            md += [f"- {n}: {hyps[n][u]['hyp']}  ({hyps[n][u]['word_errors']} word errors)" for n in SYSTEMS]
            md.append("")

    out = res / "paper_extras.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
