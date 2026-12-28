"""Parity gate for a quantized UTMOS model against the fp32 reference scores in build/bench/scores.csv.

  python tools/parity_utmos.py build/models/utmos22_strong.int8h.onnx

Gate: MAE <= 0.05 MOS and Spearman >= 0.99 (exit code 1 otherwise).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "build" / "bench"


def main() -> int:
    model = Path(sys.argv[1])
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    rows = list(csv.DictReader(open(BENCH / "scores.csv", newline="")))
    ref, got = [], []
    for r in rows:
        x, _ = sf.read(BENCH / r["file"], dtype="float32")
        got.append(float(sess.run(None, {"wave": x[None]})[0][0]))
        ref.append(float(r["utmos_fp32"]))
    ref, got = np.array(ref), np.array(got)
    mae, mx, rho = np.mean(np.abs(ref - got)), np.max(np.abs(ref - got)), spearmanr(ref, got)[0]
    ok = mae <= 0.05 and rho >= 0.99
    print(f"{model.name}: {model.stat().st_size / 1e6:.1f} MB  MAE={mae:.3f} max={mx:.3f} spearman={rho:.4f}  gate={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
