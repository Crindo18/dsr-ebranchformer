"""Loading the shared pretrained E-Branchformer and its tokenizer.

All three systems start from the same files:
    base_config  - the ESPnet ``config.yaml`` of the LibriSpeech-100h E-Branchformer
    base_model   - its ``*.pth`` weights
(see scripts/download_model.py, which writes both paths to configs/model.yaml).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple

import torch
import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_model_paths(cfg: dict) -> Tuple[str, str]:
    """Return (base_config, base_model) from a run config, following an optional
    ``model_yaml`` indirection (configs/model.yaml)."""
    if "model_yaml" in cfg:
        m = load_yaml(cfg["model_yaml"])
        return m["base_config"], m["base_model"]
    return cfg["base_config"], cfg["base_model"]


def load_asr_model(base_config: str, model_file: str | None, device: str = "cpu"):
    """Build an ``ESPnetASRModel`` from the pretrained config and load weights.

    Returns (model, train_args). ``model_file`` may be the base weights or a full
    fine-tuned state dict (same architecture)."""
    from espnet2.tasks.asr import ASRTask

    model, train_args = ASRTask.build_model_from_file(base_config, model_file, device)
    return model, train_args


@dataclass
class Tokenizer:
    text_to_ids: Callable[[str], List[int]]
    case: str  # "upper" or "lower" - how references must be normalised


def build_text_tokenizer(train_args) -> Tokenizer:
    """Tokenizer identical to the one the pretrained model was trained with."""
    from espnet2.text.build_tokenizer import build_tokenizer
    from espnet2.text.token_id_converter import TokenIDConverter

    from .data import normalize_text

    token_list = train_args.token_list
    if isinstance(token_list, (str, Path)):
        token_list = [t.rstrip("\n") for t in open(token_list, encoding="utf-8")]
    import inspect

    kwargs = {
        "token_type": train_args.token_type,
        "bpemodel": getattr(train_args, "bpemodel", None),
        "non_linguistic_symbols": getattr(train_args, "non_linguistic_symbols", None),
        "g2p_type": getattr(train_args, "g2p", None),
    }
    accepted = inspect.signature(build_tokenizer).parameters  # differs across ESPnet versions
    tok = build_tokenizer(**{k: v for k, v in kwargs.items() if k in accepted})
    conv = TokenIDConverter(token_list=token_list, unk_symbol="<unk>")
    case = detect_case(token_list)

    def text_to_ids(text: str) -> List[int]:
        return conv.tokens2ids(tok.text2tokens(normalize_text(text, case)))

    return Tokenizer(text_to_ids=text_to_ids, case=case)


def detect_case(token_list: List[str]) -> str:
    """LibriSpeech ESPnet recipes use upper-case text; detect it from the vocab."""
    upper = sum(c.isupper() for t in token_list for c in t if c.isalpha())
    lower = sum(c.islower() for t in token_list for c in t if c.isalpha())
    return "upper" if upper >= lower else "lower"


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def file_size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / 2**20
