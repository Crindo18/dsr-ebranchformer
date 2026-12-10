"""Download the pretrained LibriSpeech-100h E-Branchformer and record its paths.

Writes configs/model.yaml:
    base_config: <.../config.yaml>
    base_model:  <.../valid.acc.ave.pth>

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --model pyf98/librispeech_100_e_branchformer --cache ~/.cache/espnet
    # Already have the files (e.g. from ECHO-Bench)? Point to them instead:
    python scripts/download_model.py --config /path/config.yaml --weights /path/model.pth
"""
import argparse
from pathlib import Path

import yaml

DEFAULT_MODEL = "pyf98/librispeech_100_e_branchformer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face / ESPnet model zoo id")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--config", default=None, help="use an existing ESPnet config.yaml")
    ap.add_argument("--weights", default=None, help="use an existing .pth")
    ap.add_argument("--out", default="configs/model.yaml")
    a = ap.parse_args()

    if a.config and a.weights:
        cfg, pth = str(Path(a.config).resolve()), str(Path(a.weights).resolve())
    else:
        from espnet_model_zoo.downloader import ModelDownloader

        d = ModelDownloader(a.cache) if a.cache else ModelDownloader()
        paths = d.download_and_unpack(a.model)
        cfg, pth = paths["asr_train_config"], paths["asr_model_file"]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        yaml.safe_dump({"model_id": a.model, "base_config": cfg, "base_model": pth}, f, sort_keys=False)
    print(f"base_config: {cfg}\nbase_model:  {pth}\nwritten to {a.out}")

    # Sanity check: architecture summary
    from espnet2.tasks.asr import ASRTask

    model, args = ASRTask.build_model_from_file(cfg, pth, "cpu")
    n = sum(p.numel() for p in model.parameters())
    print(f"encoder={args.encoder} blocks={len(model.encoder.encoders)} "
          f"d={model.encoder.output_size()} decoder={args.decoder} "
          f"token_type={args.token_type} vocab={len(args.token_list)} params={n/1e6:.1f}M")


if __name__ == "__main__":
    main()
