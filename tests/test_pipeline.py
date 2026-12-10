"""End-to-end smoke tests on a tiny E-Branchformer and synthetic audio.

Run:  pytest -q tests
These check that the code paths work (data -> train -> decode -> evaluate),
not that the models are accurate.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsr.adapters import (AdapterConfig, inject_adapters, set_trainable,  # noqa: E402
                          trainable_state_dict)
from dsr.data import normalize_text, read_manifest  # noqa: E402
from dsr.metrics import paired_bootstrap, summarise, utterance_errors  # noqa: E402
from dsr.model import build_text_tokenizer, count_parameters, load_asr_model  # noqa: E402

WORDS = ["YES", "NO", "HELLO", "WATER", "HELP", "STOP", "THE CAT SAT", "I NEED WATER"]


def run(args, cwd):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    w = tmp_path_factory.mktemp("work")
    run([str(ROOT / "tests/make_tiny_model.py"), "--out_dir", str(w / "tiny")], ROOT)
    # synthetic corpus: 3 dysarthric speakers + 1 control, 16 utterances each
    rng = np.random.default_rng(0)
    rows = []
    for spk, sev in [("F01", "severe"), ("M03", "mild"), ("F03", "moderate"), ("FC01", "control")]:
        for i in range(16):
            text = WORDS[i % len(WORDS)]
            n = int(16000 * (0.6 + 0.15 * len(text.split())))
            t = np.arange(n) / 16000
            wav = 0.1 * np.sin(2 * np.pi * (200 + 40 * (i % 8)) * t) + 0.02 * rng.standard_normal(n)
            p = w / "wav" / spk / f"{i:03d}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            sr = 22050 if i == 0 else 16000  # one file needs resampling
            if sr != 16000:
                from scipy.signal import resample_poly
                wav = resample_poly(wav, 441, 320)
            sf.write(p, wav.astype(np.float32), sr)
            rows.append({"path": str(p), "text": text.lower() + "!", "speaker": spk, "severity": sev})
    raw = w / "raw.csv"
    with open(raw, "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0]))
        cw.writeheader()
        cw.writerows(rows)
    out = run([str(ROOT / "scripts/prepare_data.py"), "--dataset", "manifest", "--input", str(raw),
               "--out", str(w / "manifest.csv"), "--test_speakers", "F03", "--col_split", ""], ROOT)
    print(out)
    (w / "model.yaml").write_text(yaml.safe_dump({
        "base_config": str(w / "tiny/config.yaml"), "base_model": str(w / "tiny/model.pth")}))
    common = {"model_yaml": str(w / "model.yaml"), "manifest": str(w / "manifest.csv"),
              "epochs": 2, "warmup_steps": 2, "max_batch_seconds": 8, "num_workers": 0,
              "device": "cpu", "patience": 5, "amp": False}
    (w / "ft.yaml").write_text(yaml.safe_dump({**common, "mode": "finetune", "lr": 1e-3,
                                               "out_dir": str(w / "exp/finetune")}))
    (w / "ad.yaml").write_text(yaml.safe_dump({**common, "mode": "adapter", "lr": 1e-2,
                                               "out_dir": str(w / "exp/adapter"),
                                               "adapter": {"bottleneck": 8, "layers": "all"}}))
    (w / "eval.yaml").write_text(yaml.safe_dump({
        "model_yaml": str(w / "model.yaml"), "manifest": str(w / "manifest.csv"),
        "results_dir": str(w / "results"), "device": "cpu", "bootstrap": 200,
        "decode": {"beam_size": 2, "ctc_weight": 0.3, "maxlenratio": 0.0, "minlenratio": 0.0},
        "systems": [{"name": "baseline", "kind": "baseline"},
                    {"name": "finetune", "kind": "finetune", "checkpoint": str(w / "exp/finetune")},
                    {"name": "adapter", "kind": "adapter", "checkpoint": str(w / "exp/adapter")}]}))
    return w


# ------------------------------------------------------------------- unit tests

def test_normalize_text():
    assert normalize_text("Hello, world! [cough]") == "HELLO WORLD"
    assert normalize_text("don't  stop-now", "lower") == "don't stop now"


def test_metrics_match_jiwer():
    jiwer = pytest.importorskip("jiwer")
    refs = ["THE CAT SAT ON THE MAT", "I NEED WATER", "HELLO"]
    hyps = ["THE CAT SAT MAT", "I NEED A WATER PLEASE", "YELLOW"]
    rows = [utterance_errors(r, h) for r, h in zip(refs, hyps)]
    s = summarise(rows, n_boot=50)
    assert s["wer"] == pytest.approx(jiwer.wer(refs, hyps))
    assert s["cer"] == pytest.approx(jiwer.cer([r.replace(" ", "") for r in refs],
                                               [h.replace(" ", "") for h in hyps]))
    assert utterance_errors("A B", "")["word_errors"] == 2


def test_paired_bootstrap_direction():
    n = [5] * 50
    worse = [2] * 50
    better = [0] * 50
    r = paired_bootstrap(worse, better, n, n_boot=200)
    assert r["diff"] < 0 and r["ci_high"] < 0 and r["p_b_not_better"] == 0.0


def test_manifest_splits(work):
    rows = read_manifest(work / "manifest.csv")
    spk_split = {(u.speaker, u.split) for u in rows}
    assert all(s == "test" for spk, s in spk_split if spk == "F03")  # held-out speaker
    assert not any(u.speaker == "FC01" for u in rows)                # controls excluded
    assert {u.seen for u in rows if u.speaker == "F03"} == {"0"}
    assert {u.seen for u in rows if u.speaker == "F01" and u.split == "test"} == {"1"}
    assert all(u.text == u.text.upper() for u in rows)


def test_adapter_zero_init_is_identity(work):
    model, args = load_asr_model(str(work / "tiny/config.yaml"), str(work / "tiny/model.pth"))
    model.eval()
    x = torch.randn(2, 16000)
    lens = torch.tensor([16000, 12000])
    with torch.no_grad():
        before, _ = model.encode(x, lens)
        n0 = count_parameters(model)[0]
        cfg = AdapterConfig(bottleneck=8)
        inject_adapters(model, cfg)
        after, _ = model.encode(x, lens)
    assert torch.allclose(before, after, atol=1e-6)
    set_trainable(model, "adapter", cfg)
    total, trainable = count_parameters(model)
    d = model.encoder.output_size()
    per_block = 2 * d + (d * 8 + 8) + (8 * d + d)  # LayerNorm + down + up
    assert trainable == per_block * len(model.encoder.encoders)
    assert total == n0 + trainable
    assert all(".adapter." in k for k in trainable_state_dict(model))


def test_tokenizer_roundtrip(work):
    _, args = load_asr_model(str(work / "tiny/config.yaml"), None)
    tok = build_text_tokenizer(args)
    assert tok.case == "upper"
    ids = tok.text_to_ids("hello world")
    assert len(ids) == len("HELLO WORLD") and 1 not in ids  # no <unk>


# --------------------------------------------------------------- end to end

def test_train_finetune(work):
    out = run(["-m", "dsr.train", "--config", str(work / "ft.yaml")], ROOT / "src")
    s = json.loads((work / "exp/finetune/train_summary.json").read_text())
    assert s["trainable_pct"] == 100.0 and (work / "exp/finetune/model.pth").exists()
    assert "epoch 1" in out


def test_train_adapter_keeps_base_frozen(work):
    run(["-m", "dsr.train", "--config", str(work / "ad.yaml")], ROOT / "src")
    s = json.loads((work / "exp/adapter/train_summary.json").read_text())
    assert s["trainable_pct"] < 50
    state = torch.load(work / "exp/adapter/adapter.pth")
    assert state and all(".adapter." in k for k in state)
    # adapters actually learned something (up-projection no longer all zero)
    assert any(v.abs().sum() > 0 for k, v in state.items() if k.endswith("up.weight"))
    # checkpoint is far smaller than a full model
    assert s["checkpoint_mb"] < 0.5 * (work / "tiny/model.pth").stat().st_size / 2**20


def test_resume(work):
    run(["-m", "dsr.train", "--config", str(work / "ad.yaml"), "--resume",
         "--override", "epochs=3"], ROOT / "src")
    log = (work / "exp/adapter/train_log.jsonl").read_text().strip().splitlines()
    assert [json.loads(l)["epoch"] for l in log] == [0, 1, 2]


def test_evaluate_all_three(work):
    run(["-m", "dsr.evaluate", "--config", str(work / "eval.yaml")], ROOT / "src")
    s = json.loads((work / "results/summary.json").read_text())
    names = [o["system"] for o in s["overall"]]
    assert names == ["baseline", "finetune", "adapter"]
    assert {r["utts"] for r in s["overall"]} == {s["test_utts"]}   # same test set for all
    eff = {e["system"]: e for e in s["efficiency"]}
    assert eff["baseline"]["trainable_params"] == 0
    assert eff["adapter"]["trainable_params"] < eff["finetune"]["trainable_params"]
    assert "seen" in s["by_group"] and "severity" in s["by_group"]
    assert {(c["a"], c["b"]) for c in s["comparisons"]} >= {("baseline", "finetune"),
                                                             ("baseline", "adapter"),
                                                             ("finetune", "adapter")}


def test_report(work):
    run([str(ROOT / "scripts/make_report.py"), "--results", str(work / "results")], ROOT)
    assert (work / "results/report.md").exists()
    assert (work / "results/fig_wer_by_severity.png").exists()


def test_demo_compare(work):
    sys.path.insert(0, str(ROOT / "demo"))
    import app  # noqa: E402

    systems = app.load(str(work / "eval.yaml"), "cpu")
    wav = str(next((work / "wav/F03").glob("*.wav")))
    table, texts = app.compare(systems, wav, "yes")
    assert len(texts) == 3 and len(table) == 3
