"""Bottleneck adapters for the ESPnet E-Branchformer encoder (Approach 3).

Each encoder block keeps its pretrained weights frozen. A small residual
bottleneck module is placed after the block's output:

    y = x + s * W_up( act( W_down( LayerNorm(x) ) ) )

W_up is initialised to zero, so before training the adapted model produces
exactly the same outputs as the baseline. Only the adapters are trained, which
keeps the number of trainable (and stored) parameters small.

Adapters are added to the encoder only: dysarthria mainly changes the acoustics
(articulation, rate, voicing), while the decoder's English language knowledge
from LibriSpeech is kept intact.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Union

import torch
from torch import nn

ADAPTER_KEY = ".adapter."


@dataclass
class AdapterConfig:
    bottleneck: int = 64              # r, adapter hidden size
    layers: Union[str, List[int]] = "all"   # "all" or list of 0-based block indices
    dropout: float = 0.1
    scale: float = 1.0                # s, residual scaling
    activation: str = "relu"          # relu | gelu | swish
    train_layer_norms: bool = False   # also unfreeze the final encoder LayerNorm(s)
    extra: Dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "AdapterConfig":
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        return cls(**known, extra=d)

    def to_dict(self) -> dict:
        out = asdict(self)
        out.pop("extra", None)
        return out


_ACTS = {"relu": nn.ReLU, "gelu": nn.GELU, "swish": nn.SiLU}


class BottleneckAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int, dropout: float = 0.1,
                 scale: float = 1.0, activation: str = "relu"):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.act = _ACTS[activation]()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)
        self.scale = scale
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.up(self.dropout(self.act(self.down(self.norm(x)))))


class AdaptedEncoderLayer(nn.Module):
    """Wraps one ``EBranchformerEncoderLayer``; same call signature."""

    def __init__(self, layer: nn.Module, adapter: BottleneckAdapter):
        super().__init__()
        self.layer = layer
        self.adapter = adapter

    def forward(self, x_input, mask, cache=None):
        out, mask = self.layer(x_input, mask, cache) if cache is not None else self.layer(x_input, mask)
        if isinstance(out, tuple):  # (x, pos_emb) when relative positional encoding is used
            return (self.adapter(out[0]),) + tuple(out[1:]), mask
        return self.adapter(out), mask


def _encoder_dim(encoder: nn.Module) -> int:
    if hasattr(encoder, "output_size"):
        return int(encoder.output_size())
    raise ValueError("Cannot determine encoder output size")


def inject_adapters(asr_model: nn.Module, cfg: AdapterConfig) -> List[int]:
    """Insert adapters into ``asr_model.encoder.encoders`` in place.

    Must be called AFTER the pretrained weights are loaded (wrapping renames the
    block parameters). Returns the block indices that received an adapter."""
    encoder = asr_model.encoder
    blocks = encoder.encoders
    n = len(blocks)
    idx = list(range(n)) if cfg.layers in ("all", None) else [int(i) for i in cfg.layers]
    for i in idx:
        if not 0 <= i < n:
            raise ValueError(f"Adapter layer {i} out of range (encoder has {n} blocks)")
    dim = _encoder_dim(encoder)
    device = next(asr_model.parameters()).device
    for i in idx:
        if isinstance(blocks[i], AdaptedEncoderLayer):
            continue
        ad = BottleneckAdapter(dim, cfg.bottleneck, cfg.dropout, cfg.scale, cfg.activation).to(device)
        blocks[i] = AdaptedEncoderLayer(blocks[i], ad)
    asr_model.adapter_config = cfg
    return idx


def set_trainable(asr_model: nn.Module, mode: str, adapter_cfg: Optional[AdapterConfig] = None) -> None:
    """finetune: every parameter trainable.  adapter: only adapter parameters
    (plus the encoder's final LayerNorm if ``train_layer_norms``)."""
    if mode == "finetune":
        for p in asr_model.parameters():
            p.requires_grad = True
        return
    if mode != "adapter":
        raise ValueError(f"Unknown mode {mode}")
    for name, p in asr_model.named_parameters():
        p.requires_grad = ADAPTER_KEY in name
    if adapter_cfg and adapter_cfg.train_layer_norms:
        for name, p in asr_model.named_parameters():
            if name.startswith("encoder.after_norm"):
                p.requires_grad = True


def freeze_batchnorm_stats(model: nn.Module) -> None:
    """Keep running statistics of frozen BatchNorm layers fixed during training."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def trainable_state_dict(asr_model: nn.Module) -> Dict[str, torch.Tensor]:
    """State dict of only the trained parameters (what an adapter checkpoint stores)."""
    names = {n for n, p in asr_model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in asr_model.state_dict().items() if k in names}


def load_adapter_state(asr_model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    missing = [k for k in state if k not in asr_model.state_dict()]
    if missing:
        raise KeyError(f"Adapter checkpoint has keys not in model: {missing[:5]}")
    asr_model.load_state_dict(state, strict=False)
