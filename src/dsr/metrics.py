"""WER / CER and paired bootstrap confidence intervals.

Errors are counted per utterance (substitutions + deletions + insertions) so the
corpus-level rate is sum(errors) / sum(reference length), and the same
per-utterance counts can be resampled for bootstrap intervals.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int, int]:
    """Levenshtein alignment counts: (substitutions, deletions, insertions, hits)."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                diag = prev[j - 1]
            else:
                c, s, d, ins = prev[j - 1]
                diag = (c + 1, s + 1, d, ins)
            c, s, d, ins = prev[j]
            dele = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur[j - 1]
            inse = (c + 1, s, d, ins + 1)
            cur[j] = min(diag, dele, inse, key=lambda t: t[0])
        prev = cur
    cost, s, d, ins = prev[m]
    return s, d, ins, n - s - d


def utterance_errors(ref: str, hyp: str) -> Dict[str, int]:
    rw, hw = ref.split(), hyp.split()
    rc, hc = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    ws, wd, wi, _ = edit_ops(rw, hw)
    cs, cd, ci, _ = edit_ops(rc, hc)
    return {
        "word_errors": ws + wd + wi, "word_ref": len(rw), "w_sub": ws, "w_del": wd, "w_ins": wi,
        "char_errors": cs + cd + ci, "char_ref": len(rc),
    }


def rate(errors: Sequence[int], ref_len: Sequence[int]) -> float:
    total = float(np.sum(ref_len))
    return float(np.sum(errors)) / total if total > 0 else float("nan")


def bootstrap_ci(errors, ref_len, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    e, n = np.asarray(errors, float), np.asarray(ref_len, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), size=(n_boot, len(e)))
    stats = e[idx].sum(1) / np.maximum(n[idx].sum(1), 1e-9)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap(errors_a, errors_b, ref_len, n_boot: int = 1000, seed: int = 0,
                     alpha: float = 0.05) -> Dict[str, float]:
    """Difference rate(b) - rate(a) on the same utterances (negative = b is better).

    ``p_b_not_better`` is the share of resamples where b is not better than a."""
    a, b, n = (np.asarray(x, float) for x in (errors_a, errors_b, ref_len))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    tot = np.maximum(n[idx].sum(1), 1e-9)
    diff = b[idx].sum(1) / tot - a[idx].sum(1) / tot
    return {
        "diff": rate(b, n) - rate(a, n),
        "ci_low": float(np.quantile(diff, alpha / 2)),
        "ci_high": float(np.quantile(diff, 1 - alpha / 2)),
        "p_b_not_better": float(np.mean(diff >= 0)),
    }


def summarise(rows: List[Dict], n_boot: int = 1000) -> Dict[str, float]:
    we = [r["word_errors"] for r in rows]
    wn = [r["word_ref"] for r in rows]
    ce = [r["char_errors"] for r in rows]
    cn = [r["char_ref"] for r in rows]
    wl, wh = bootstrap_ci(we, wn, n_boot)
    cl, ch = bootstrap_ci(ce, cn, n_boot)
    return {
        "utts": len(rows),
        "wer": rate(we, wn), "wer_ci_low": wl, "wer_ci_high": wh,
        "cer": rate(ce, cn), "cer_ci_low": cl, "cer_ci_high": ch,
        "sub": rate([r["w_sub"] for r in rows], wn),
        "del": rate([r["w_del"] for r in rows], wn),
        "ins": rate([r["w_ins"] for r in rows], wn),
        "sentence_acc": float(np.mean([r["word_errors"] == 0 for r in rows])),
    }
