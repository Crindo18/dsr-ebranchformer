"""Manifest handling, audio loading, text normalisation and batching.

Every split used by the three systems comes from ONE manifest CSV so that the
fine-tuned and adapter models see exactly the same training/validation data and
all three systems are scored on exactly the same test recordings.

Manifest columns
----------------
utt_id     unique utterance id
path       path to the audio file (wav/flac, any sample rate, mono or stereo)
text       reference transcript (raw; normalised on load)
speaker    speaker id (e.g. F03, M04)
split      train | valid | test
duration   seconds (filled in by scripts/prepare_data.py)
severity   optional: mild | moderate | moderate-severe | severe | very-low ... | control
seen       optional: 1 if the speaker also appears in train, else 0 (test only)
utt_type   optional: word | sentence
dataset    optional: torgo | uaspeech | ...
"""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 16000

# --------------------------------------------------------------------------- text

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>")
_NON_WORD = re.compile(r"[^A-Za-z' ]+")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str, case: str = "upper") -> str:
    """Normalise a transcript the same way for references and hypotheses.

    Removes bracketed annotations ("[cough]", "(noise)"), drops punctuation other
    than apostrophes, collapses whitespace and applies the case used by the
    pretrained model's token list (LibriSpeech recipes are upper-case).
    """
    text = _BRACKETS.sub(" ", text or "")
    text = text.replace("-", " ")
    text = _NON_WORD.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text.upper() if case == "upper" else text.lower()


# ----------------------------------------------------------------------- manifest

@dataclass
class Utterance:
    utt_id: str
    path: str
    text: str
    speaker: str
    split: str
    duration: float = 0.0
    severity: str = ""
    seen: str = ""
    utt_type: str = ""
    dataset: str = ""


MANIFEST_FIELDS = [
    "utt_id", "path", "text", "speaker", "split", "duration",
    "severity", "seen", "utt_type", "dataset",
]


def read_manifest(path: str | Path, splits: Optional[Sequence[str]] = None) -> List[Utterance]:
    rows: List[Utterance] = []
    base = Path(path).resolve().parent
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if splits and r["split"] not in splits:
                continue
            audio = Path(r["path"])
            if not audio.is_absolute():
                audio = base / audio
            rows.append(
                Utterance(
                    utt_id=r["utt_id"],
                    path=str(audio),
                    text=r["text"],
                    speaker=r["speaker"],
                    split=r["split"],
                    duration=float(r.get("duration") or 0.0),
                    severity=r.get("severity", "") or "",
                    seen=r.get("seen", "") or "",
                    utt_type=r.get("utt_type", "") or "",
                    dataset=r.get("dataset", "") or "",
                )
            )
    if not rows:
        raise ValueError(f"No utterances found in {path} for splits={splits}")
    return rows


def write_manifest(rows: Sequence[Utterance], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for u in rows:
            w.writerow({k: getattr(u, k) for k in MANIFEST_FIELDS})


# -------------------------------------------------------------------------- audio

def load_audio(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read an audio file as mono float32 at ``target_sr``."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != target_sr:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav


# ------------------------------------------------------------------------ dataset

class ASRDataset(torch.utils.data.Dataset):
    """Returns (utt_id, waveform, token_ids) for ESPnet training."""

    def __init__(self, rows: Sequence[Utterance], text_to_ids: Callable[[str], List[int]]):
        self.rows = list(rows)
        # Tokenise once here, in the main process: the tokenizer is a closure that
        # cannot be pickled, and Windows DataLoader workers are spawned (pickled).
        self.token_ids = [text_to_ids(u.text) for u in self.rows]
        self.durations = [u.duration for u in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        u = self.rows[i]
        wav = load_audio(u.path)
        ids = self.token_ids[i]
        return u.utt_id, torch.from_numpy(wav), torch.tensor(ids, dtype=torch.long)


def collate(batch, ignore_id: int = -1) -> Dict[str, torch.Tensor]:
    """Pad a batch into the tensors ``ESPnetASRModel.forward`` expects."""
    ids, wavs, toks = zip(*batch)
    speech_lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    text_lengths = torch.tensor([t.numel() for t in toks], dtype=torch.long)
    speech = torch.zeros(len(wavs), int(speech_lengths.max()))
    text = torch.full((len(toks), max(1, int(text_lengths.max()))), ignore_id, dtype=torch.long)
    for i, (w, t) in enumerate(zip(wavs, toks)):
        speech[i, : w.numel()] = w
        text[i, : t.numel()] = t
    return {
        "utt_id": list(ids),
        "speech": speech,
        "speech_lengths": speech_lengths,
        "text": text,
        "text_lengths": text_lengths,
    }


class DurationBatchSampler(torch.utils.data.Sampler):
    """Groups utterances of similar length so each batch holds at most
    ``max_batch_seconds`` of padded audio. Shuffles batch order each epoch."""

    def __init__(self, durations: Sequence[float], max_batch_seconds: float,
                 shuffle: bool = True, seed: int = 0):
        self.durations = list(durations)
        self.max_batch_seconds = max_batch_seconds
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._batches = self._make_batches()

    def _make_batches(self) -> List[List[int]]:
        order = sorted(range(len(self.durations)), key=lambda i: self.durations[i])
        batches, cur, cur_max = [], [], 0.0
        for i in order:
            d = max(self.durations[i], 1e-3)
            new_max = max(cur_max, d)
            if cur and new_max * (len(cur) + 1) > self.max_batch_seconds:
                batches.append(cur)
                cur, new_max = [], d
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
        return batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        batches = list(self._batches)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return len(self._batches)


def make_loader(rows, text_to_ids, max_batch_seconds: float, shuffle: bool,
                num_workers: int = 2, seed: int = 0, ignore_id: int = -1):
    ds = ASRDataset(rows, text_to_ids)
    sampler = DurationBatchSampler(ds.durations, max_batch_seconds, shuffle=shuffle, seed=seed)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=partial(collate, ignore_id=ignore_id),  # picklable for Windows workers
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, sampler
