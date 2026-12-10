"""Build the single manifest CSV that all three systems share.

Split design (fair evaluation, per the proposal):
  * Dysarthric speakers listed in --test_speakers are held out completely
    -> test utterances with seen=0 (speaker-independent results).
  * The remaining dysarthric speakers are split per speaker into
    train / valid / test (default 80/10/10) -> test utterances with seen=1.
  * Control (typical) speakers are excluded unless --include_controls.
  * Both adapted systems train on 'train', select checkpoints on 'valid';
    all three systems are scored on 'test'.

Sources:
  --dataset torgo     --root /data/TORGO           (F01/Session1/wav_headMic/0001.wav + prompts/0001.txt)
  --dataset uaspeech  --root /data/UASpeech        (audio/F02/F02_B1_C1_M5.wav + speaker_wordlist.xls)
  --dataset manifest  --input existing.csv          (any CSV with path,text,speaker columns,
                                                     e.g. an ECHO-Bench manifest; see --col_* options)

Usage:
  python scripts/prepare_data.py --dataset torgo --root /data/TORGO --out data/torgo/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsr.data import Utterance, normalize_text, write_manifest  # noqa: E402

# Severity labels as reported for each corpus (TORGO: Rudzicz et al. 2012;
# UASpeech: intelligibility groups, Kim et al. 2008). Check against your copy.
TORGO_SEVERITY = {
    "F01": "severe", "M01": "severe", "M02": "severe", "M04": "severe",
    "M05": "moderate-severe", "F03": "moderate", "F04": "mild", "M03": "mild",
}
UASPEECH_SEVERITY = {
    "M04": "very-low", "F03": "very-low", "M12": "very-low", "M01": "very-low",
    "M07": "low", "F02": "low", "M16": "low",
    "M05": "mid", "F04": "mid", "M11": "mid",
    "M09": "high", "M14": "high", "M10": "high", "M08": "high", "F05": "high",
}
TORGO_DEFAULT_TEST = ["F03", "M03", "M04"]      # one moderate, one mild, one severe speaker
UASPEECH_DEFAULT_TEST = ["M04", "M05", "M14"]   # very-low, mid, high intelligibility


def is_control(spk: str) -> bool:
    return bool(re.match(r"^[FM]C\d+", spk)) or spk.startswith("C")


def duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:
        return -1.0


# ------------------------------------------------------------------------ TORGO

def scan_torgo(root: Path, mics, min_seconds: float = 0.0):
    """Yield utterances from the TORGO directory layout.

    Some TORGO head-mic files are empty (~0.01 s, e.g. M05 Session2); for those the
    next microphone in ``mics`` is used instead."""
    skip = re.compile(r"\[|\]|\.jpg|/|xxx", re.I)
    for spk_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        spk = spk_dir.name
        for sess in sorted(spk_dir.glob("Session*")):
            prompts = sess / "prompts"
            if not prompts.is_dir():
                continue
            for ptxt in sorted(prompts.glob("*.txt")):
                text = ptxt.read_text(encoding="utf-8", errors="ignore").strip()
                if not text or skip.search(text):
                    continue  # non-verbal tasks and picture descriptions have no exact transcript
                wav = None
                for mic in mics:
                    cand = sess / f"wav_{mic}Mic" / f"{ptxt.stem}.wav"
                    if cand.exists() and duration(cand) >= min_seconds:
                        wav = cand
                        break
                if wav is None:
                    continue
                norm = normalize_text(text)
                if not norm:
                    continue
                yield Utterance(
                    utt_id=f"{spk}_{sess.name}_{wav.parent.name.replace('wav_', '')}_{ptxt.stem}",
                    path=str(wav), text=norm, speaker=spk, split="",
                    severity="control" if is_control(spk) else TORGO_SEVERITY.get(spk, ""),
                    utt_type="word" if len(norm.split()) == 1 else "sentence",
                    dataset="torgo",
                )


# --------------------------------------------------------------------- UASpeech

def load_uaspeech_wordlist(root: Path):
    import pandas as pd

    for name in ["speaker_wordlist.xls", "speaker_wordlist.xlsx", "doc/speaker_wordlist.xls"]:
        p = root / name
        if p.exists():
            df = pd.read_excel(p, sheet_name=0)
            cols = {c.lower().strip(): c for c in df.columns}
            wcol = cols.get("words") or cols.get("word")
            fcol = cols.get("file name") or cols.get("filename")
            return {str(r[fcol]).strip(): str(r[wcol]).strip() for _, r in df.iterrows()}
    raise FileNotFoundError("speaker_wordlist.xls not found under the UASpeech root")


def scan_uaspeech(root: Path, mics):
    words = load_uaspeech_wordlist(root)
    audio = root / "audio" if (root / "audio").is_dir() else root
    pat = re.compile(r"^(?P<spk>[A-Z]+\d+)_(?P<blk>B\d)_(?P<wid>[A-Z]+\d+)_(?P<mic>M\d)$")
    for wav in sorted(audio.rglob("*.wav")):
        m = pat.match(wav.stem)
        if not m or m["mic"] not in mics:
            continue
        wid = m["wid"]
        key = f"{m['blk']}_{wid}" if wid.startswith("UW") else wid
        text = words.get(key)
        if not text:
            continue
        spk = m["spk"]
        yield Utterance(
            utt_id=wav.stem, path=str(wav), text=normalize_text(text), speaker=spk, split="",
            severity="control" if is_control(spk) else UASPEECH_SEVERITY.get(spk, ""),
            utt_type="word", dataset="uaspeech",
        )


# ---------------------------------------------------------------- existing CSV

def scan_manifest(path: Path, a):
    base = path.resolve().parent
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            p = Path(r[a.col_path])
            if not p.is_absolute():
                p = base / p
            spk = r[a.col_speaker]
            text = normalize_text(r[a.col_text])
            if not text:
                continue
            sev = r.get(a.col_severity, "") if a.col_severity else ""
            yield Utterance(
                utt_id=r.get(a.col_id) or f"{spk}_{i:06d}", path=str(p), text=text, speaker=spk,
                split=r.get(a.col_split, "") if a.col_split else "",
                severity=sev or ("control" if is_control(spk) else ""),
                utt_type="word" if len(text.split()) == 1 else "sentence",
                dataset=r.get("dataset", "") or a.dataset_name,
            )


# --------------------------------------------------------------------- splits

def assign_splits(utts, test_speakers, ratios, seed, include_controls, keep_existing):
    rng = random.Random(seed)
    out = []
    by_spk = defaultdict(list)
    for u in utts:
        if is_control(u.speaker) and not include_controls:
            continue
        by_spk[u.speaker].append(u)
    train_speakers = set()
    for spk, rows in sorted(by_spk.items()):
        if keep_existing and all(r.split for r in rows):
            out.extend(rows)
            if any(r.split == "train" for r in rows):
                train_speakers.add(spk)
            continue
        if spk in test_speakers:
            for r in rows:
                r.split = "test"
            out.extend(rows)
            continue
        rng.shuffle(rows)
        n = len(rows)
        n_tr, n_va = int(round(ratios[0] * n)), int(round(ratios[1] * n))
        for j, r in enumerate(rows):
            r.split = "train" if j < n_tr else ("valid" if j < n_tr + n_va else "test")
        train_speakers.add(spk)
        out.extend(rows)
    for r in out:
        r.seen = "1" if r.speaker in train_speakers else "0"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["torgo", "uaspeech", "manifest"])
    ap.add_argument("--root", type=Path, help="corpus root (torgo / uaspeech)")
    ap.add_argument("--input", type=Path, help="existing CSV (dataset=manifest)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test_speakers", default=None,
                    help="comma list of held-out dysarthric speakers ('none' to disable)")
    ap.add_argument("--ratios", default="0.8,0.1,0.1", help="train,valid,test share for seen speakers")
    ap.add_argument("--mics", default=None,
                    help="TORGO: head,array (first found wins). UASpeech: M5 (default) - do not mix channels")
    ap.add_argument("--include_controls", action="store_true")
    ap.add_argument("--keep_existing_splits", action="store_true",
                    help="dataset=manifest: keep the split column of the input CSV")
    ap.add_argument("--max_seconds", type=float, default=20.0)
    ap.add_argument("--min_seconds", type=float, default=0.1,
                    help="drop (TORGO: replace with the next mic) recordings shorter than this")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--relative_paths", action="store_true", help="store paths relative to --out")
    # column mapping for dataset=manifest
    ap.add_argument("--col_path", default="path")
    ap.add_argument("--col_text", default="text")
    ap.add_argument("--col_speaker", default="speaker")
    ap.add_argument("--col_id", default="utt_id")
    ap.add_argument("--col_split", default="split")
    ap.add_argument("--col_severity", default="severity")
    ap.add_argument("--dataset_name", default="")
    a = ap.parse_args()

    if a.dataset == "torgo":
        mics = (a.mics or "head,array").split(",")
        utts = list(scan_torgo(a.root, mics, a.min_seconds))
        default_test = TORGO_DEFAULT_TEST
    elif a.dataset == "uaspeech":
        mics = (a.mics or "M5").split(",")
        utts = list(scan_uaspeech(a.root, mics))
        default_test = UASPEECH_DEFAULT_TEST
    else:
        utts = list(scan_manifest(a.input, a))
        default_test = []
    if not utts:
        sys.exit("No utterances found - check --root / --input and the directory layout.")

    # dedupe ids, attach durations, drop unreadable/too long files
    seen_ids, kept, dropped = set(), [], Counter()
    for u in utts:
        if u.utt_id in seen_ids:
            dropped["duplicate id"] += 1
            continue
        seen_ids.add(u.utt_id)
        u.duration = duration(Path(u.path))
        if u.duration <= 0:
            dropped["unreadable"] += 1
        elif u.duration < a.min_seconds:
            dropped[f"<{a.min_seconds}s"] += 1
        elif u.duration > a.max_seconds:
            dropped[f">{a.max_seconds}s"] += 1
        else:
            kept.append(u)

    if a.test_speakers is None:
        test_speakers = set(default_test)
    elif a.test_speakers.lower() == "none":
        test_speakers = set()
    else:
        test_speakers = set(a.test_speakers.split(","))
    ratios = [float(x) for x in a.ratios.split(",")]
    rows = assign_splits(kept, test_speakers, ratios, a.seed, a.include_controls, a.keep_existing_splits)

    if a.relative_paths:
        import os

        for r in rows:
            r.path = os.path.relpath(r.path, a.out.resolve().parent)
    write_manifest(rows, a.out)

    # ---- report
    print(f"Wrote {len(rows)} utterances to {a.out}  (dropped: {dict(dropped) or 'none'})")
    tab = defaultdict(Counter)
    for r in rows:
        tab[r.speaker][r.split] += 1
    print(f"{'speaker':<8}{'severity':<17}{'train':>7}{'valid':>7}{'test':>7}")
    sev = {r.speaker: r.severity for r in rows}
    for spk in sorted(tab):
        c = tab[spk]
        print(f"{spk:<8}{sev[spk]:<17}{c['train']:>7}{c['valid']:>7}{c['test']:>7}")
    train_texts = {r.text for r in rows if r.split == "train"}
    test_rows = [r for r in rows if r.split == "test"]
    if test_rows:
        overlap = sum(r.text in train_texts for r in test_rows) / len(test_rows)
        hours = {s: sum(r.duration for r in rows if r.split == s) / 3600 for s in ("train", "valid", "test")}
        print(f"hours: " + ", ".join(f"{k}={v:.2f}" for k, v in hours.items()))
        print(f"test prompts whose exact text also occurs in train: {overlap:.1%} "
              "(TORGO reuses prompts across speakers; report this alongside WER)")


if __name__ == "__main__":
    main()
