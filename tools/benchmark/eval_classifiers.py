"""Evaluate off-the-shelf deepfake-audio classifiers on the local benchmark.

  python tools/benchmark/eval_classifiers.py [model_id ...]

Writes build/bench/clf_<name>.csv (file, p_fake) and prints AUC, the false-positive rate on human
clips and the detection rate on AI clips at p_fake > 0.5, grouped by source.
"""
from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "build" / "bench"
DEFAULT = [
    "MelodyMachine/Deepfake-audio-detection-V2",
    "mo-thecreator/Deepfake-audio-detection",
    "Om-Parab/distilhubert-finetuned-audio-deepfake-in-the-wild",
]
FAKE_WORDS = ("fake", "spoof", "synth", "deepfake", "ai", "generated")
REAL_WORDS = ("real", "bona", "human", "genuine", "natural", "authentic")
MAX_SECONDS = 8


def fake_index(id2label: dict) -> int:
    for i, name in id2label.items():
        n = str(name).lower()
        if any(w in n for w in FAKE_WORDS) and not any(w in n for w in REAL_WORDS):
            return int(i)
    raise SystemExit(f"cannot tell which label is fake: {id2label}")


def auc(pos, neg) -> float:
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def evaluate(model_id: str, rows: list[dict]) -> None:
    t0 = time.time()
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModelForAudioClassification.from_pretrained(model_id).eval()
    fi = fake_index(model.config.id2label)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== {model_id}  params={params:.1f}M  labels={model.config.id2label}  fake_index={fi}  load={time.time() - t0:.0f}s")
    sr_model = getattr(fe, "sampling_rate", 16000)
    out = []
    for r in rows:
        x, sr = sf.read(BENCH / r["file"], dtype="float32")
        assert sr == sr_model, (sr, sr_model)
        x = x[: MAX_SECONDS * sr]
        inp = fe(x, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            p = torch.softmax(model(**inp).logits, dim=-1)[0, fi].item()
        out.append({"file": r["file"], "p_fake": p})
    name = model_id.replace("/", "__")
    with open(BENCH / f"clf_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "p_fake"])
        w.writeheader()
        w.writerows(out)
    score = {o["file"]: o["p_fake"] for o in out}
    ai = [score[r["file"]] for r in rows if r["label"] == "ai"]
    hu = [score[r["file"]] for r in rows if r["label"] == "human"]
    print(f"AUC={auc(ai, hu):.3f}  AI detected@0.5={np.mean(np.array(ai) > .5):.0%}  human flagged@0.5={np.mean(np.array(hu) > .5):.0%}")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["source"].split(":")[0], r["condition"].split("_")[0])].append(score[r["file"]])
    for k in sorted(groups):
        v = np.array(groups[k])
        print(f"  {k[0]:<5} {k[1]:<18} {k[2]:<10} n={len(v):<3} mean_p_fake={v.mean():.2f}  flagged={np.mean(v > .5):.0%}")


def main() -> None:
    rows = list(csv.DictReader(open(BENCH / "manifest.csv", newline="")))
    for mid in (sys.argv[1:] or DEFAULT):
        try:
            evaluate(mid, rows)
        except Exception as e:  # noqa: BLE001
            print(f"\n=== {mid} FAILED: {e!r}")


if __name__ == "__main__":
    main()
