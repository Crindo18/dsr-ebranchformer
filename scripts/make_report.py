"""Turn results/summary.json into report tables and figures.

Outputs (next to summary.json):
    report.md                    markdown tables, ready to paste into the paper
    fig_wer_cer_overall.png      WER and CER per system with 95% bootstrap CIs
    fig_wer_by_severity.png      WER per severity group per system
    fig_wer_vs_trainable.png     accuracy vs number of trained parameters

Usage:
    python scripts/make_report.py --results results
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order (validated palette slots 1-3): the same system always
# gets the same color in every figure.
COLORS = {"baseline": "#257de0", "finetune": "#f47230", "adapter": "#00b894"}
LABELS = {"baseline": "Baseline", "finetune": "Fine-tuned", "adapter": "Adapter-enhanced",
          # adapter ablation (configs/eval_ablation.yaml); "adapter" above is r=64, all blocks
          "adapter_r16": "Adapter r=16", "adapter_r32": "Adapter r=32",
          "adapter_r128": "Adapter r=128", "adapter_upper": "Adapter r=64, blocks 6-11",
          # fine-tuning fairness check (configs/eval_fairness.yaml)
          "finetune_lr1e-4": "Fine-tuned lr=1e-4", "finetune_ep60": "Fine-tuned 60 epochs",
          # adapter learning-rate sweep (configs/eval_lr_sweep.yaml); plain "adapter" is r=64, lr=1e-3
          "adapter_lr3e-3": "Adapter r=64 lr=3e-3", "adapter_lr5e-3": "Adapter r=64 lr=5e-3",
          "adapter_r128_lr3e-3": "Adapter r=128 lr=3e-3", "adapter_r128_lr5e-3": "Adapter r=128 lr=5e-3",
          # step 1: 60-epoch runs (configs/eval_step1.yaml)
          "finetune_lr1e-4_ep60": "Fine-tuned lr=1e-4, 60 ep", "finetune_lr2e-4_ep60": "Fine-tuned lr=2e-4, 60 ep",
          "adapter_r128_lr3e-3_ep60": "Adapter r=128 lr=3e-3, 60 ep",
          "adapter_r256_lr3e-3_ep60": "Adapter r=256 lr=3e-3, 60 ep"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SEV_ORDER = ["mild", "moderate", "moderate-severe", "severe", "high", "mid", "low", "very-low"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
           "#7b61d1", "#2bb3c0", "#8c6d46", "#5a6270", "#c23b5a"]
ASSIGNED: dict = {}


def assign_colors(systems):
    """Fixed colors for the three main systems; every other system gets the next
    palette color not already in use, so no two systems in a figure share a color."""
    ASSIGNED.clear()
    used = {COLORS[s] for s in systems if s in COLORS}
    free = [c for c in PALETTE if c not in used]
    for s in systems:
        ASSIGNED[s] = COLORS.get(s) or (free.pop(0) if free else "#999999")


def color(name, i):
    return ASSIGNED.get(name) or COLORS.get(name) or PALETTE[i % len(PALETTE)]


def legend_cols(systems):
    return len(systems) if len(systems) <= 4 else 3


def pct(x):
    return f"{100 * x:.2f}"


def bars(ax, groups, systems, values, lows, highs):
    n = len(systems)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(systems):
        v = np.array(values[s]) * 100
        err = np.array([v - np.array(lows[s]) * 100, np.array(highs[s]) * 100 - v])
        ax.bar(x + (i - (n - 1) / 2) * width, v, width * 0.92, color=color(s, i),
               label=LABELS.get(s, s), yerr=err, error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.set_xticks(x, groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    out = Path(a.results)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    systems = [o["system"] for o in s["overall"]]
    assign_colors(systems)
    ov = {o["system"]: o for o in s["overall"]}
    eff = {e["system"]: e for e in s["efficiency"]}

    # ---------------------------------------------------------------- tables
    md = [f"# Results ({s['test_utts']} held-out test utterances)\n",
          "## Recognition accuracy\n",
          "| System | WER (%) | 95% CI | CER (%) | 95% CI | Sub | Del | Ins | Exact match (%) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in systems:
        o = ov[n]
        md.append(f"| {LABELS.get(n, n)} | {pct(o['wer'])} | {pct(o['wer_ci_low'])}–{pct(o['wer_ci_high'])} | "
                  f"{pct(o['cer'])} | {pct(o['cer_ci_low'])}–{pct(o['cer_ci_high'])} | {pct(o['sub'])} | "
                  f"{pct(o['del'])} | {pct(o['ins'])} | {pct(o['sentence_acc'])} |")
    md += ["", "## Computational efficiency\n",
           "| System | Total params | Trained params | Trained (%) | Extra storage (MB) | Training time (h) | Mean latency (s) | RTF |",
           "|---|---|---|---|---|---|---|---|"]
    for n in systems:
        e = eff[n]
        md.append(f"| {LABELS.get(n, n)} | {e['total_params']:,} | {e['trainable_params']:,} | "
                  f"{e['trainable_pct']:.2f} | {e['stored_mb']:.2f} | {e['train_hours'] or 0:.2f} | "
                  f"{e['latency_mean_s']:.3f} | {e['rtf']:.3f} |")
    md += ["", f"Latency and RTF measured on `{eff[systems[0]]['device']}` with identical decoding "
           f"settings: {s.get('decode', {})}.", "",
           "## Paired comparisons (bootstrap over test utterances)\n",
           "| A → B | Metric | Change (pp) | 95% CI (pp) | Significant |", "|---|---|---|---|---|"]
    for c in s["comparisons"]:
        md.append(f"| {LABELS.get(c['a'], c['a'])} → {LABELS.get(c['b'], c['b'])} | {c['metric'].upper()} | "
                  f"{100*c['diff']:+.2f} | {100*c['ci_low']:+.2f} to {100*c['ci_high']:+.2f} | "
                  f"{'yes' if c['significant'] else 'no'} |")
    for g, title in [("seen", "Seen vs unseen speakers (1 = speaker also in training)"),
                     ("severity", "By severity"), ("speaker", "By speaker"), ("utt_type", "By utterance type")]:
        rows = s["by_group"].get(g)
        if not rows:
            continue
        keys = sorted({r[g] for r in rows}, key=lambda k: (SEV_ORDER.index(k) if k in SEV_ORDER else 99, k))
        md += ["", f"## WER (%) {title}\n", "| " + g + " | " + " | ".join(LABELS.get(n, n) for n in systems) + " | Utts |",
               "|---" * (len(systems) + 2) + "|"]
        for k in keys:
            cells = {r["system"]: r for r in rows if r[g] == k}
            md.append(f"| {k} | " + " | ".join(pct(cells[n]["wer"]) if n in cells else "–" for n in systems)
                      + f" | {next(iter(cells.values()))['utts']} |")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # --------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT})

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
    bars(ax, ["WER", "CER"], systems,
         {n: [ov[n]["wer"], ov[n]["cer"]] for n in systems},
         {n: [ov[n]["wer_ci_low"], ov[n]["cer_ci_low"]] for n in systems},
         {n: [ov[n]["wer_ci_high"], ov[n]["cer_ci_high"]] for n in systems})
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Error rate on held-out test set (95% CI)", loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, ncol=legend_cols(systems), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out / "fig_wer_cer_overall.png", bbox_inches="tight")
    plt.close(fig)

    sev = s["by_group"].get("severity", [])
    if sev:
        keys = sorted({r["severity"] for r in sev}, key=lambda k: (SEV_ORDER.index(k) if k in SEV_ORDER else 99, k))
        cell = {(r["system"], r["severity"]): r for r in sev}
        get = lambda f: {n: [cell[(n, k)][f] if (n, k) in cell else np.nan for k in keys] for n in systems}
        fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(keys) + 2), 3.6), dpi=200)
        bars(ax, keys, systems, get("wer"), get("wer_ci_low"), get("wer_ci_high"))
        ax.set_ylabel("WER (%)")
        ax.set_title("Word error rate by dysarthria severity", loc="left", fontsize=11)
        style(ax)
        ax.legend(frameon=False, ncol=legend_cols(systems), loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(out / "fig_wer_by_severity.png", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=200)
    for i, n in enumerate(systems):
        x = max(eff[n]["trainable_params"], 1)
        y = ov[n]["wer"] * 100
        ax.scatter([x], [y], s=60, color=color(n, i), edgecolor="white", linewidth=2, zorder=3,
                   label=LABELS.get(n, n))
        if len(systems) <= 4:  # with more systems, near-identical points make labels collide
            ax.annotate(LABELS.get(n, n), (x, y), xytext=(8, 4), textcoords="offset points", color=TEXT)
    if len(systems) > 4:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
    ax.set_xscale("log")
    xlabel = "Trained parameters (log scale"
    xlabel += "; baseline plotted at 1)" if "baseline" in systems else ")"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("WER (%)")
    ax.set_title("Accuracy vs. trained parameters", loc="left", fontsize=11)
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig_wer_vs_trainable.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out/'report.md'} and figures")


if __name__ == "__main__":
    main()
