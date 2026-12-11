"""Paper figures for the final three systems, from committed summary.json files."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
load = lambda d: json.loads((R / d / "summary.json").read_text())
main, sweep, abl, fair = load("results"), load("results_lr_sweep"), load("results_ablation"), load("results_fairness")
PICK = {"Baseline": (main, "baseline"), "Fine-tuned": (sweep, "finetune_lr1e-4"),
        "Adapter": (sweep, "adapter_r128_lr3e-3")}
COL = {"Baseline": "#257de0", "Fine-tuned": "#f47230", "Adapter": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "text.color": TEXT, "axes.labelcolor": TEXT})

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

def row(src, name, group=None, key=None):
    rows = src["overall"] if group is None else src["by_group"][group]
    return next(r for r in rows if r["system"] == name and (group is None or r[group] == key))

def grouped(ax, cats, getter, metric):
    n = len(PICK); w = 0.8 / n; x = np.arange(len(cats))
    for i, (lab, (src, name)) in enumerate(PICK.items()):
        rs = [getter(src, name, c) for c in cats]
        v = np.array([r[metric] for r in rs]) * 100
        lo = v - np.array([r[f"{metric}_ci_low"] for r in rs]) * 100
        hi = np.array([r[f"{metric}_ci_high"] for r in rs]) * 100 - v
        ax.bar(x + (i - (n - 1) / 2) * w, v, w * 0.9, color=COL[lab], label=lab,
               yerr=[lo, hi], error_kw={"ecolor": TEXT2, "elinewidth": 0.7, "capsize": 1.5})
    return x

# Fig. 3: overall WER / CER
fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
x = np.arange(2); w = 0.8 / 3
for i, (lab, (src, name)) in enumerate(PICK.items()):
    r = row(src, name)
    v = np.array([r["wer"], r["cer"]]) * 100
    lo = v - np.array([r["wer_ci_low"], r["cer_ci_low"]]) * 100
    hi = np.array([r["wer_ci_high"], r["cer_ci_high"]]) * 100 - v
    b = ax.bar(x + (i - 1) * w, v, w * 0.9, color=COL[lab], label=lab,
               yerr=[lo, hi], error_kw={"ecolor": TEXT2, "elinewidth": 0.7, "capsize": 1.5})
    for xi, vi in zip(x + (i - 1) * w, v):
        ax.text(xi, vi + hi.max() + 1.2, f"{vi+1e-6:.1f}", ha="center", fontsize=6.5, color=TEXT)
ax.set_xticks(x, ["WER", "CER"]); ax.set_ylabel("Error rate (%)"); ax.set_ylim(0, 78)
style(ax); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig3_wer_cer_overall.png"); plt.close(fig)

# Fig. 4: WER by severity
sev = ["mild", "moderate", "moderate-severe", "severe"]
labels = ["Mild\n(M03, F04)", "Moderate\n(F03)", "Mod.-severe\n(M05)", "Severe\n(F01, M01,\nM02, M04)"]
fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
x = grouped(ax, sev, lambda s, n, c: row(s, n, "severity", c), "wer")
ax.set_xticks(x, labels, fontsize=7); ax.set_ylabel("WER (%)")
ax.axhline(100, color=TEXT2, lw=0.6, ls=(0, (3, 3)))
style(ax); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=7)
ax.set_ylim(0, 140)
fig.tight_layout(); fig.savefig(OUT / "fig4_wer_by_severity.png"); plt.close(fig)

# Fig. 5: WER vs trained parameters, every run
pts = [("Baseline", main, "baseline", "", 0, -6),
       ("Fine-tuned", main, "finetune", "FT, lr 2e-5", 6, 2),
       ("Fine-tuned", fair, "finetune_ep60", "FT, lr 2e-5, 60 ep", 6, -6),
       ("Fine-tuned", sweep, "finetune_lr1e-4", "FT, lr 1e-4", 6, -3),
       ("Adapter", abl, "adapter_r16", "r=16", 5, 3),
       ("Adapter", abl, "adapter_r32", "r=32", 5, 3),
       ("Adapter", abl, "adapter", "r=64", 5, 3),
       ("Adapter", abl, "adapter_r128", "r=128", 5, 2),
       ("Adapter", sweep, "adapter_r128_lr3e-3", "r=128, lr 3e-3", 5, -7)]
fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
for kind, src, name, lab, dx, dy in pts:
    e = next(r for r in src["efficiency"] if r["system"] == name)
    o = row(src, name)
    xv = max(e["trainable_params"], 1e4)
    ax.scatter([xv], [o["wer"] * 100], s=22, color=COL[kind], edgecolor="white", lw=1, zorder=3)
    ax.annotate(lab, (xv, o["wer"] * 100), xytext=(dx, dy), textcoords="offset points",
                fontsize=6, color=TEXT, ha="right" if dx < 0 else "left")
ax.set_xscale("log"); ax.set_xlim(6e3, 2e8)
ax.set_xlabel("Trained parameters (log scale; baseline shown at 10$^4$)"); ax.set_ylabel("WER (%)")
style(ax); ax.xaxis.grid(True, color=GRID, lw=0.6)
for lab in COL:
    ax.scatter([], [], s=22, color=COL[lab], label=lab)
ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=3)
ax.set_ylim(30, 70)
fig.tight_layout(); fig.savefig(OUT / "fig5_wer_vs_trained_params.png"); plt.close(fig)
print("ok")
