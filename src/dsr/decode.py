"""Loading the three systems for inference with identical decoding settings.

    baseline : pretrained config + pretrained weights
    finetune : pretrained config + exp/finetune/model.pth (full state dict)
    adapter  : pretrained config + pretrained weights + exp/adapter/adapter.pth

Every system uses the same beam size, CTC weight and length limits so that the
comparison isolates the effect of adaptation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml

from .adapters import AdapterConfig, inject_adapters, load_adapter_state
from .data import normalize_text
from .model import count_parameters, detect_case, file_size_mb

DECODE_DEFAULTS = {"beam_size": 10, "ctc_weight": 0.3, "penalty": 0.0,
                   "maxlenratio": 0.0, "minlenratio": 0.0, "nbest": 1}
MIN_SAMPLES = 1600  # 0.1 s at 16 kHz; shorter input is zero-padded before decoding


@dataclass
class System:
    name: str
    kind: str
    s2t: object               # espnet2.bin.asr_inference.Speech2Text
    case: str
    total_params: int
    trainable_params: int     # parameters that had to be trained for this system
    stored_mb: float          # extra storage needed for this system on top of the base model
    device: str

    @torch.no_grad()
    def transcribe(self, wav: np.ndarray) -> Dict[str, float | str]:
        speech = torch.as_tensor(wav, dtype=torch.float32)
        if speech.numel() < MIN_SAMPLES:  # STFT reflect-padding needs > n_fft/2 samples
            speech = torch.nn.functional.pad(speech, (0, MIN_SAMPLES - speech.numel()))
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = self.s2t(speech)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        text = results[0][0] if results else ""
        return {"text": normalize_text(text, self.case), "latency": latency}


def _speech2text(base_config: str, model_file: str, device: str, decode: dict):
    from espnet2.bin.asr_inference import Speech2Text

    d = dict(DECODE_DEFAULTS)
    d.update(decode or {})
    return Speech2Text(asr_train_config=base_config, asr_model_file=model_file, device=device,
                       lm_weight=0.0, **d)


def load_system(name: str, kind: str, base_config: str, base_model: str,
                checkpoint: Optional[str] = None, device: str = "cpu",
                decode: Optional[dict] = None) -> System:
    if kind == "baseline":
        s2t = _speech2text(base_config, base_model, device, decode)
        trained, stored = 0, 0.0
    elif kind == "finetune":
        ckpt = Path(checkpoint) / "model.pth" if Path(checkpoint).is_dir() else Path(checkpoint)
        s2t = _speech2text(base_config, str(ckpt), device, decode)
        trained = count_parameters(s2t.asr_model)[0]
        stored = file_size_mb(ckpt)
    elif kind == "adapter":
        ckdir = Path(checkpoint) if Path(checkpoint).is_dir() else Path(checkpoint).parent
        s2t = _speech2text(base_config, base_model, device, decode)
        with open(ckdir / "adapter_config.yaml", encoding="utf-8") as f:
            acfg = AdapterConfig.from_dict(yaml.safe_load(f))
        inject_adapters(s2t.asr_model, acfg)
        state = torch.load(ckdir / "adapter.pth", map_location=device)
        load_adapter_state(s2t.asr_model, state)
        trained = sum(v.numel() for v in state.values())
        stored = file_size_mb(ckdir / "adapter.pth")
    else:
        raise ValueError(f"Unknown system kind '{kind}'")
    s2t.asr_model.eval()
    total = count_parameters(s2t.asr_model)[0]
    case = detect_case(list(s2t.asr_model.token_list))
    return System(name, kind, s2t, case, total, trained, round(stored, 3), device)


def load_systems_from_config(cfg: dict, device: str) -> Dict[str, System]:
    from .model import resolve_model_paths

    base_config, base_model = resolve_model_paths(cfg)
    systems = {}
    for s in cfg["systems"]:
        systems[s["name"]] = load_system(s["name"], s["kind"], base_config, base_model,
                                         s.get("checkpoint"), device, cfg.get("decode"))
        print(f"loaded {s['name']} ({s['kind']})")
    return systems
