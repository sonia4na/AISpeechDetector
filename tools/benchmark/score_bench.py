"""Score the local benchmark with every candidate signal and report AUC / parity.

  python tools/benchmark/score_bench.py [--utmos-fp32] [--limit N]

Writes build/bench/scores.csv. Signals: DNSMOS (SIG/BAK/OVRL), Distill-MOS, UTMOS22 int8
(+ fp32 when --utmos-fp32). "ai" is the positive class, so AUC is computed on (5 - MOS).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from export_distillmos import reference_spec, segments  # noqa: E402

BENCH = ROOT / "build" / "bench"
MODELS = ROOT / "build" / "models"
SRC = ROOT / "build" / "src"
SR = 16_000
DNS_LEN = int(9.01 * SR)


def session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def dnsmos(sess: ort.InferenceSession, x: np.ndarray) -> tuple[float, float, float]:
    while len(x) < DNS_LEN:
        x = np.append(x, x)
    hops = int(np.floor(len(x) / SR - 9.01)) + 1
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    out = []
    for i in range(hops):
        seg = x[i * SR : i * SR + DNS_LEN]
        if len(seg) < DNS_LEN:
            continue
        s, b, o = sess.run(None, {"input_1": seg[None].astype(np.float32)})[0][0]
        out.append((p_sig(s), p_bak(b), p_ovr(o)))
    return tuple(float(v) for v in np.mean(out, axis=0))


def distillmos(sess: ort.InferenceSession, x: np.ndarray) -> float:
    specs = np.stack([reference_spec(s) for s in segments(x)])
    return 1 + 4 * float(sess.run(None, {"spec": specs})[0].mean())


def utmos(sess: ort.InferenceSession, x: np.ndarray) -> float:
    return float(sess.run(None, {"wave": x[None].astype(np.float32)})[0][0])


def auc(pos: list[float], neg: list[float]) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--utmos-fp32", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(BENCH / "manifest.csv", newline="")))
    if args.limit:
        rows = rows[: args.limit]
    dns = session(SRC / "dnsmos_sig_bak_ovr.onnx")
    dist = session(MODELS / "distillmos_v7.onnx")
    u8 = session(MODELS / "utmos22_strong.int8.onnx")
    u32 = session(SRC / "utmos22_strong.fp32.onnx") if args.utmos_fp32 else None

    results = []
    t_u8 = 0.0
    for r in rows:
        x, sr = sf.read(BENCH / r["file"], dtype="float32")
        assert sr == SR
        sig, bak, ovr = dnsmos(dns, x)
        d = distillmos(dist, x)
        t0 = time.time()
        u = utmos(u8, x)
        t_u8 += time.time() - t0
        row = {**r, "dns_sig": sig, "dns_bak": bak, "dns_ovr": ovr, "distill": d, "utmos_int8": u}
        if u32 is not None:
            row["utmos_fp32"] = utmos(u32, x)
        results.append(row)
        print(f"{r['file']:<34} {r['label']:<5} utmos8={u:5.2f} distill={d:5.2f} ovr={ovr:4.2f} bak={bak:4.2f}"
              + (f" utmos32={row['utmos_fp32']:5.2f}" if u32 is not None else ""), flush=True)

    with open(BENCH / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(f"\nUTMOS int8 mean time per clip: {t_u8 / len(results):.2f}s (python/CPU)")
    if u32 is not None:
        a = np.array([r["utmos_fp32"] for r in results])
        b = np.array([r["utmos_int8"] for r in results])
        print(f"UTMOS int8 vs fp32: MAE={np.mean(np.abs(a - b)):.3f} max={np.max(np.abs(a - b)):.3f} spearman={spearmanr(a, b)[0]:.4f}")
    print("\nAUC for detecting AI (higher = better), all human / clean human only:")
    for name in ["utmos_int8", "utmos_fp32", "distill", "dns_ovr", "dns_sig", "dns_bak"]:
        if name not in results[0]:
            continue
        ai = [5 - r[name] for r in results if r["label"] == "ai"]
        hu_all = [5 - r[name] for r in results if r["label"] == "human"]
        hu_clean = [5 - r[name] for r in results if r["label"] == "human" and r["condition"] == "clean"]
        print(f"  {name:<11} all={auc(ai, hu_all):.3f}  clean-human={auc(ai, hu_clean):.3f}")
    print("\nMean scores by source/condition:")
    keyf = lambda r: (r["label"], r["source"].split(":")[0], r["condition"].split("_")[0])
    for k in sorted({keyf(r) for r in results}):
        sel = [r for r in results if keyf(r) == k]
        print(f"  {k[0]:<5} {k[1]:<12} {k[2]:<8} n={len(sel):<3} utmos={np.mean([r['utmos_int8'] for r in sel]):.2f} "
              f"distill={np.mean([r['distill'] for r in sel]):.2f} sig={np.mean([r['dns_sig'] for r in sel]):.2f} "
              f"bak={np.mean([r['dns_bak'] for r in sel]):.2f}")


if __name__ == "__main__":
    main()
