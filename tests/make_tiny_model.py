"""Build a tiny, randomly initialised ESPnet E-Branchformer ASR model for smoke tests.

It mirrors the structure of the LibriSpeech-100h E-Branchformer recipe
(E-Branchformer encoder + Transformer decoder, hybrid CTC/attention, SpecAugment)
but with very small dimensions and character tokens, so the whole pipeline can be
exercised on CPU in seconds without downloading the real checkpoint.

Usage:
    python tests/make_tiny_model.py --out_dir tests/_tiny_model
"""
import argparse
from pathlib import Path

import torch
import yaml

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")
TOKEN_LIST = ["<blank>", "<unk>", "<space>"] + LETTERS + ["<sos/eos>"]


def build_config(token_list_path: str) -> dict:
    from espnet2.tasks.asr import ASRTask

    parser = ASRTask.get_parser()
    args = parser.parse_args(["--output_dir", "unused", "--token_list", token_list_path])
    cfg = vars(args)
    cfg.update(
        {
            "token_list": TOKEN_LIST,
            "token_type": "char",
            "bpemodel": None,
            "input_size": None,
            "frontend": "default",
            "frontend_conf": {"n_fft": 512, "hop_length": 160, "n_mels": 20},
            "specaug": "specaug",
            "specaug_conf": {
                "apply_time_warp": False,
                "apply_freq_mask": True,
                "freq_mask_width_range": [0, 4],
                "num_freq_mask": 1,
                "apply_time_mask": True,
                "time_mask_width_ratio_range": [0.0, 0.05],
                "num_time_mask": 1,
            },
            "normalize": "utterance_mvn",
            "normalize_conf": {},
            "model": "espnet",
            "model_conf": {"ctc_weight": 0.3, "lsm_weight": 0.1, "length_normalized_loss": False},
            "encoder": "e_branchformer",
            "encoder_conf": {
                "output_size": 32,
                "attention_heads": 2,
                "attention_layer_type": "rel_selfattn",
                "pos_enc_layer_type": "rel_pos",
                "rel_pos_type": "latest",
                "cgmlp_linear_units": 64,
                "cgmlp_conv_kernel": 7,
                "use_linear_after_conv": False,
                "gate_activation": "identity",
                "num_blocks": 3,
                "dropout_rate": 0.1,
                "positional_dropout_rate": 0.1,
                "attention_dropout_rate": 0.1,
                "input_layer": "conv2d",
                "layer_drop_rate": 0.0,
                "linear_units": 64,
                "positionwise_layer_type": "linear",
                "use_ffn": True,
                "macaron_ffn": True,
                "merge_conv_kernel": 3,
            },
            "decoder": "transformer",
            "decoder_conf": {
                "attention_heads": 2,
                "linear_units": 64,
                "num_blocks": 2,
                "dropout_rate": 0.1,
                "positional_dropout_rate": 0.1,
                "self_attention_dropout_rate": 0.1,
                "src_attention_dropout_rate": 0.1,
            },
        }
    )
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="tests/_tiny_model")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from espnet2.tasks.asr import ASRTask

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokens.txt"
    tok_path.write_text("\n".join(TOKEN_LIST) + "\n")

    cfg = build_config(str(tok_path))
    cfg_path = out / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    torch.manual_seed(a.seed)
    model, _ = ASRTask.build_model_from_file(str(cfg_path), None, "cpu")
    torch.save(model.state_dict(), out / "model.pth")
    n = sum(p.numel() for p in model.parameters())
    print(f"Tiny model written to {out} ({n:,} params)")


if __name__ == "__main__":
    main()
