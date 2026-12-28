"""Build every model the site can load into build/models and write manifest.json.

  python tools/build_models.py [--only distillmos dnsmos utmos] [--out build/models]

Upstream weights are downloaded once into build/src and verified against tools/models.lock.json.
A model that fails to build is skipped (reported, non-fatal) so the site still deploys without it;
pass --strict to fail instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

LOCK = json.loads((ROOT / "tools" / "models.lock.json").read_text(encoding="utf-8"))
SRC = ROOT / "build" / "src"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry: dict, dest: Path) -> Path:
    if dest.exists() and sha256(dest) == entry["sha256"]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {entry['url']}")
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(entry["url"], headers={"User-Agent": "AISpeechDetector-build"})
    with urllib.request.urlopen(req) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = sha256(part)
    if got != entry["sha256"]:
        part.unlink()
        raise RuntimeError(f"sha256 mismatch for {dest.name}: expected {entry['sha256']}, got {got}")
    part.replace(dest)
    return dest


def build_distillmos(out: Path) -> dict:
    import export_distillmos as ed

    target = out / "distillmos_v7.onnx"
    ed.export(target)
    worst = ed.parity(target)
    if worst >= 0.01:
        raise RuntimeError(f"Distill-MOS ONNX parity failed: {worst:.4f} MOS")
    return {
        "file": target.name, "tier": "quick", "task": "mos", "license": LOCK["distillmos"]["license"],
        # The web app hops 2.5 s instead of the library's 1 s: MAE 0.016 MOS, ~40 % fewer segments.
        "segmentSamples": ed.SEG, "segmentHop": 40_000, "input": "spec", "output": "q",
    }


def build_dnsmos(out: Path) -> dict:
    entry = LOCK["dnsmos_sig_bak_ovr"]
    src = fetch(entry, SRC / "dnsmos_sig_bak_ovr.onnx")
    target = out / src.name
    target.write_bytes(src.read_bytes())
    return {"file": target.name, "tier": "quick", "task": "dnsmos", "license": entry["license"],
            "windowSamples": int(9.01 * 16000), "input": "input_1"}


def build_utmos(out: Path) -> dict:
    import onnxruntime as ort
    from quantize_utmos import quantize

    entry = LOCK["utmos22_strong"]
    src = fetch(entry, SRC / "utmos22_strong.fp32.onnx")
    target = out / "utmos22_strong.int8h.onnx"
    quantize(src, target)
    # Sanity check against fp32 on deterministic synthetic voiced-like signals (full parity: tools/parity_utmos.py).
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref = ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
    got = ort.InferenceSession(str(target), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for f0 in (110, 180):
        t = np.arange(16000 * 3) / 16000
        x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12)) * (0.4 + 0.3 * np.sin(2 * np.pi * 3 * t))
        x = (0.2 * x / np.max(np.abs(x)) + 0.003 * rng.standard_normal(len(t))).astype(np.float32)
        a = float(ref.run(None, {"wave": x[None]})[0][0])
        b = float(got.run(None, {"wave": x[None]})[0][0])
        worst = max(worst, abs(a - b))
        print(f"sanity f0={f0}: fp32={a:.3f} int8h={b:.3f}")
    if worst > 0.3:
        raise RuntimeError(f"quantized UTMOS deviates from fp32 by {worst:.2f} MOS")
    return {"file": target.name, "tier": "thorough", "task": "mos", "license": entry["license"],
            "input": "wave", "output": "mos", "maxSamples": 16000 * 30}


BUILDERS = {"distillmos": build_distillmos, "dnsmos": build_dnsmos, "utmos": build_utmos}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(BUILDERS), default=list(BUILDERS))
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "models")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models, failed = {}, []
    for name in args.only:
        try:
            print(f"\n== {name}")
            models[name] = BUILDERS[name](args.out)
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"!! {name} failed: {e!r}", file=sys.stderr)
    manifest_path = args.out / "manifest.json"
    # Keep entries from earlier partial builds whose files are still present.
    previous = json.loads(manifest_path.read_text("utf-8"))["models"] if manifest_path.exists() else {}
    for name, entry in previous.items():
        if name not in models and name not in failed and (args.out / entry["file"]).exists():
            models[name] = entry
    for entry in models.values():
        p = args.out / entry["file"]
        entry["bytes"], entry["sha256"] = p.stat().st_size, sha256(p)
    manifest_path.write_text(json.dumps({"version": 1, "models": models}, indent=2) + "\n", encoding="utf-8")
    summary = ", ".join("{} ({:.1f} MB)".format(k, v["bytes"] / 1e6) for k, v in models.items())
    print(f"\nmanifest: {summary}")
    return 1 if failed and args.strict else 0


if __name__ == "__main__":
    sys.exit(main())
