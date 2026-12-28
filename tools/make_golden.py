"""Generate tests/fixtures/stft_golden.json: reference Distill-MOS front-end values for a deterministic signal.

The JS port (site/js/ml/stft.js) must reproduce them. Run with the tools venv:
    tools/.venv/Scripts/python tools/make_golden.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import export_distillmos as ed

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "stft_golden.json"


def test_signal(n: int) -> np.ndarray:
    """Must stay identical to testSignal() in tests/unit/stft.test.mjs."""
    out = np.empty(n, dtype=np.float64)
    state = 12345
    for i in range(n):
        state = (1664525 * state + 1013904223) % 2**32
        noise = (state / 2**32) * 2 - 1
        env = 0.5 + 0.5 * np.sin(2 * np.pi * i / 8000)
        out[i] = noise * env * 0.3 + 0.4 * np.sin(2 * np.pi * 440 * i / 16000)
    return out.astype(np.float32)


def main() -> None:
    wave = test_signal(ed.SEG)
    spec = ed.reference_spec(wave)  # (2, 161, 768)
    rng = np.random.default_rng(7)
    points = []
    for _ in range(60):
        c = int(rng.integers(0, 2))
        k = int(rng.integers(0, spec.shape[1]))
        t = int(rng.integers(0, spec.shape[2]))
        points.append([c, k, t, float(spec[c, k, t])])
    # Include both borders, where reflect padding matters.
    for c in (0, 1):
        for k in (0, 80, 160):
            for t in (0, spec.shape[2] - 1):
                points.append([c, k, t, float(spec[c, k, t])])

    short = test_signal(50_000)
    long_n = 300_000
    long_starts = [int(c * (long_n - ed.SEG)) for c in np.linspace(0, 1, int(np.ceil((long_n - ed.SEG) / 40_000)) + 1)]

    payload = {
        "shape": list(spec.shape),
        "points": points,
        "sumAbs": float(np.abs(spec).sum()),
        "shortPadSamples": int(len(short)),
        "longSamples": long_n,
        "longStarts": long_starts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({len(points)} points, sumAbs={payload['sumAbs']:.3f})")


if __name__ == "__main__":
    main()
