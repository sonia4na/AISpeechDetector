"""Build a small local benchmark: human vs synthetic speech (NOT committed; lives in build/bench).

  python tools/benchmark/make_bench.py --part human   # main venv (needs pyarrow -> tts venv works too)
  python tools/benchmark/make_bench.py --part human2  # extra human diversity (remote parquet row groups)
  python tools/benchmark/make_bench.py --part tts [--engines piper,edge,sapi,kokoro]   # tts venv

Human sources (all research-licensed): LibriSpeech dummy split + test-other (CC BY 4.0), PolyAI/minds14
en-US (CC BY 4.0, telephone), Expresso read (CC BY-NC 4.0, local evaluation only), AMI headset meetings
(CC BY 4.0). Synthetic sources: Microsoft Edge neural voices (edge-tts), Kokoro-82M (Apache-2.0),
Piper (MIT), Windows SAPI (robotic baseline).
Every clip is stored as 16 kHz mono PCM16 wav; manifest.csv records label/source/condition.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import re
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "build" / "bench"
CACHE = ROOT / "build" / "src"
SR = 16_000

LIBRI = "https://huggingface.co/api/datasets/hf-internal-testing/librispeech_asr_dummy/parquet/clean/validation/0.parquet"
MINDS = "https://huggingface.co/api/datasets/PolyAI/minds14/parquet/en-US/train/0.parquet"
KOKORO_MODEL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
KOKORO_VOICES = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/"
PIPER_VOICES = ["en_US/lessac/medium/en_US-lessac-medium", "en_US/amy/medium/en_US-amy-medium", "en_GB/alba/medium/en_GB-alba-medium",
                "en_US/ryan/high/en_US-ryan-high", "en_US/hfc_female/medium/en_US-hfc_female-medium",
                "en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium", "en_US/joe/medium/en_US-joe-medium",
                "en_GB/northern_english_male/medium/en_GB-northern_english_male-medium"]
EDGE_VOICES = ["en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural", "en-GB-SoniaNeural",
               "en-AU-NatashaNeural", "en-US-AndrewNeural", "en-US-EmmaNeural", "en-US-BrianNeural"]
KOKORO_VOICES_USED = ["af_heart", "af_bella", "am_michael", "am_adam", "bf_emma", "bm_george"]
SAPI_VOICES = ["Microsoft David Desktop", "Microsoft Zira Desktop"]


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "AISpeechDetector-bench"})
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(req) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(dest)
    return dest


def to_16k_mono(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


class Bench:
    def __init__(self) -> None:
        BENCH.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        path = BENCH / "manifest.csv"
        if path.exists():
            with open(path, newline="") as f:
                self.rows = list(csv.DictReader(f))

    def add(self, name: str, wave_: np.ndarray, label: str, source: str, condition: str) -> None:
        if any(r["file"] == f"{name}.wav" for r in self.rows):
            return
        peak = float(np.max(np.abs(wave_)) + 1e-9)
        wave_ = wave_ * (0.95 / peak) if peak > 0.95 else wave_
        sf.write(BENCH / f"{name}.wav", wave_, SR, subtype="PCM_16")
        self.rows.append({"file": f"{name}.wav", "label": label, "source": source, "condition": condition,
                          "seconds": f"{len(wave_) / SR:.2f}"})

    def save(self) -> None:
        with open(BENCH / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "label", "source", "condition", "seconds"])
            w.writeheader()
            w.writerows(self.rows)
        print(f"manifest: {len(self.rows)} clips")


def read_parquet(url: str, name: str):
    import pyarrow.parquet as pq
    return pq.read_table(fetch(url, CACHE / name)).to_pylist()


def decode(item: dict) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32")
    return data, sr


def clean_text(t: str) -> str:
    t = t.lower().strip()
    return t[:1].upper() + t[1:] + ("" if t.endswith(".") else ".")


def part_human2(b: Bench) -> None:
    """Extra human diversity via remote parquet row groups (no full shard downloads)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    sources = [
        ("expresso", "datasets/ylacombe/expresso@refs/convert/parquet/read/train/0000.parquet", [1, 6], "studio_expressive", 10),
        ("librispeech_other", "datasets/openslr/librispeech_asr@refs/convert/parquet/all/test.other/0000.parquet", [3, 17], "other", 8),
        ("ami_ihm", "datasets/edinburghcstr/ami@refs/convert/parquet/ihm/test/0000.parquet", [4, 20], "meeting_headset", 8),
    ]
    for name, path, groups, cond, want in sources:
        got = 0
        try:
            with fs.open(path, "rb") as f:
                pf = pq.ParquetFile(f)
                for g in groups:
                    for i, r in enumerate(pf.read_row_group(g).to_pylist()):
                        if got >= want:
                            break
                        x, sr = decode(r)
                        if not 3 <= len(x) / sr <= 15 or i % 3:
                            continue
                        b.add(f"human_{name}_{g}_{i:03d}", to_16k_mono(x, sr), "human", name, cond)
                        got += 1
        except Exception as e:  # noqa: BLE001
            print(f"{name} failed: {e!r}")
        print(f"{name}: {got} clips")


def part_human(b: Bench) -> None:
    rng = np.random.default_rng(1)
    rows = read_parquet(LIBRI, "librispeech_dummy.parquet")
    texts: list[str] = []
    n_clean = n_noisy = 0
    for i, r in enumerate(rows):
        x, sr = decode(r)
        x = to_16k_mono(x, sr)
        dur = len(x) / SR
        words = len(r["text"].split())
        if 15 <= words <= 40:
            texts.append(clean_text(r["text"]))
        if not 3 <= dur <= 15:
            continue
        if n_clean < 24:
            b.add(f"human_libri_{i:03d}", x, "human", "librispeech", "clean")
            n_clean += 1
        elif n_noisy < 10:
            noise = rng.standard_normal(len(x)).astype(np.float32)
            noise = sosfilt(butter(1, 0.6, output="sos"), noise)  # slightly coloured
            snr_db = int(rng.choice([20, 12]))
            gain = np.sqrt(np.mean(x**2) / (np.mean(noise**2) * 10 ** (snr_db / 10)))
            b.add(f"human_libri_noisy_{i:03d}", x + gain * noise, "human", "librispeech", f"noise_{snr_db}dB")
            n_noisy += 1
    rows = read_parquet(MINDS, "minds14_enus.parquet")
    n = 0
    for i, r in enumerate(rows):
        x, sr = decode(r)
        dur = len(x) / sr
        if not 3 <= dur <= 15:
            continue
        b.add(f"human_phone_{i:03d}", to_16k_mono(x, sr), "human", "minds14", f"phone_{sr}Hz")
        n += 1
        if n >= 14:
            break
    (BENCH / "texts.txt").write_text("\n".join(texts), encoding="utf-8")


def part_tts(b: Bench, engines: set[str]) -> None:
    texts = (BENCH / "texts.txt").read_text(encoding="utf-8").splitlines()
    assert texts, "run --part human first"
    pick = lambda k, n: [texts[(k * 7 + j * 3) % len(texts)] for j in range(n)]

    for name, fn in [("kokoro", _kokoro), ("piper", _piper), ("edge", _edge), ("sapi", _sapi)]:
        if name not in engines:
            continue
        try:
            fn(b, pick)
        except Exception as e:  # noqa: BLE001
            print(f"{name} failed: {e!r}")
        b.save()


def _kokoro(b: Bench, pick) -> None:
    from kokoro_onnx import Kokoro
    k = Kokoro(str(fetch(KOKORO_MODEL, CACHE / "kokoro-v1.0.int8.onnx")), str(fetch(KOKORO_VOICES, CACHE / "voices-v1.0.bin")))
    for vi, v in enumerate(KOKORO_VOICES_USED):
        for ti, t in enumerate(pick(vi, 3)):
            s, sr = k.create(t, voice=v, speed=1.0, lang="en-us" if v[0] == "a" else "en-gb")
            b.add(f"ai_kokoro_{v}_{ti}", to_16k_mono(np.asarray(s), sr), "ai", "kokoro-82m", "clean")


def _piper(b: Bench, pick) -> None:
    from piper import PiperVoice
    for vi, p in enumerate(PIPER_VOICES):
        base = p.rsplit("/", 1)[1]
        onnx_path = fetch(PIPER_BASE + p + ".onnx", CACHE / f"{base}.onnx")
        fetch(PIPER_BASE + p + ".onnx.json", CACHE / f"{base}.onnx.json")
        voice = PiperVoice.load(str(onnx_path))
        for ti, t in enumerate(pick(vi + 10, 3)):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(t, wf)
            buf.seek(0)
            x, sr = sf.read(buf, dtype="float32")
            b.add(f"ai_piper_{base}_{ti}", to_16k_mono(x, sr), "ai", f"piper:{base}", "clean")


def _edge(b: Bench, pick) -> None:
    import edge_tts

    async def run() -> None:
        for vi, v in enumerate(EDGE_VOICES):
            for ti, t in enumerate(pick(vi + 20, 3)):
                tmp = CACHE / f"edge_{v}_{ti}.mp3"
                if not tmp.exists():
                    await edge_tts.Communicate(t, v).save(str(tmp))
                x, sr = sf.read(tmp, dtype="float32")
                b.add(f"ai_edge_{v}_{ti}", to_16k_mono(x, sr), "ai", f"edge-tts:{v}", "clean")
    asyncio.run(run())


def _sapi(b: Bench, pick) -> None:
    for vi, v in enumerate(SAPI_VOICES):
        for ti, t in enumerate(pick(vi + 30, 2)):
            out = CACHE / f"sapi_{vi}_{ti}.wav"
            script = ("Add-Type -AssemblyName System.Speech;"
                      "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                      f"$s.SelectVoice('{v}');$s.SetOutputToWaveFile('{out}');"
                      f"$s.Speak('{re.sub(chr(39), '', t)}');$s.Dispose()")
            r = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True)
            if r.returncode == 0 and out.exists():
                x, sr = sf.read(out, dtype="float32")
                b.add(f"ai_sapi_{vi}_{ti}", to_16k_mono(x, sr), "ai", f"sapi:{v}", "clean")
            else:
                print("sapi failed:", r.stderr[:200])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["human", "human2", "tts"], required=True)
    ap.add_argument("--engines", default="piper,edge,sapi,kokoro")
    args = ap.parse_args()
    b = Bench()
    if args.part == "human":
        part_human(b)
    elif args.part == "human2":
        part_human2(b)
    else:
        part_tts(b, set(args.engines.split(",")))
    b.save()


if __name__ == "__main__":
    main()
