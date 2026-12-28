"""Export Distill-MOS (CNN + transformer) to ONNX.

The complex-compressed STFT front-end is intentionally NOT in the graph: it is
re-implemented in JavaScript (site/js/ml/stft.js) so the browser runtime only
needs plain Conv/MatMul kernels. This script also provides the numpy reference
of that front-end, used for parity checks and for JS golden vectors.

Graph contract
  input  "spec"  float32 [batch, 2, 161, 768]   (real/imag, freq, time) of one
                                                 122 880-sample segment
  output "q"     float32 [batch, 1]             normalised quality in [0, 1]
  MOS = 1 + 4 * mean(q over segments)
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

SEG = 122_880
HOP_SEG = 16_000
WIN = 320
HOP = 160
N_BINS = WIN // 2 + 1


def reference_spec(segment: np.ndarray) -> np.ndarray:
    """numpy twin of distillmos.sqa._complex_compressed for ONE segment (SEG,)."""
    x = segment.astype(np.float64)
    x = x / (np.max(np.abs(x)) + 1e-8)
    pad = (WIN - HOP) // 2
    x = np.pad(x, (pad, pad), mode="reflect")
    n = (len(x) - WIN) // HOP + 1
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)  # periodic hann
    frames = np.stack([x[i * HOP : i * HOP + WIN] * window for i in range(n)])
    spec = np.fft.rfft(frames, axis=1)  # (n, 161)
    re, im = spec.real, spec.imag
    mag = np.sqrt(re**2 + im**2)
    scale = np.clip(mag, 1e-12, None) ** 0.3 / np.clip(mag, 1e-12, None)
    out = np.stack([re * scale, im * scale])  # (2, n, 161)
    return out.transpose(0, 2, 1).astype(np.float32)  # (2, 161, n)


def segments(wave: np.ndarray) -> list[np.ndarray]:
    """Same segmentation as distillmos.sqa.ConvTransformerSQAModel.forward."""
    over = len(wave) - SEG
    if over < 0:
        wave = np.pad(wave, (0, -over))
        over = 0
    hops = int(np.ceil(over / HOP_SEG)) + 1
    starts = [int(c * over) for c in np.linspace(0, 1, hops)]
    return [wave[s : s + SEG] for s in starts]


def build_body():
    import torch
    import distillmos

    class Body(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, spec):
            x = self.model.cnn.cnn(spec)
            x = torch.flatten(x, 1, -2).permute(0, 2, 1)
            return self.model.transformer_pool_attn(x)

    model = distillmos.ConvTransformerSQAModel()
    model.eval()
    return model, Body(model).eval()


def export(out: Path, opset: int = 17) -> None:
    import torch

    _, body = build_body()
    dummy = torch.randn(2, 2, N_BINS, 768)
    out.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            body,
            (dummy,),
            str(out),
            input_names=["spec"],
            output_names=["q"],
            dynamic_axes={"spec": {0: "batch"}, "q": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


def parity(onnx_path: Path, n_clips: int = 4) -> float:
    import onnxruntime as ort
    import torch

    model, _ = build_body()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for i in range(n_clips):
        seconds = [4.0, 7.68, 12.0, 20.0][i % 4]
        t = np.arange(int(seconds * 16000)) / 16000
        wave = (
            0.3 * np.sin(2 * np.pi * (120 + 40 * i) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
            + 0.02 * rng.standard_normal(len(t))
        ).astype(np.float32)
        with torch.no_grad():
            ref = float(model(torch.from_numpy(wave)[None])[0, 0])
        specs = np.stack([reference_spec(s) for s in segments(wave)])
        q = sess.run(None, {"spec": specs})[0]
        mos = 1 + 4 * float(q.mean())
        worst = max(worst, abs(mos - ref))
        print(f"clip {i} ({seconds:>5.2f}s, {len(specs)} seg): torch={ref:.5f} onnx+numpy-stft={mos:.5f}")
    print(f"max |delta MOS| = {worst:.2e}")
    return worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("build/models/distillmos_v7.onnx"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if not args.check_only:
        export(args.out)
    worst = parity(args.out)
    return 0 if worst < 0.01 else 1


if __name__ == "__main__":
    sys.exit(main())
