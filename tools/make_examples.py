"""Build the bundled demo clips in site/examples (committed, a few hundred KB in total).

  tools/.venv-tts/Scripts/python tools/make_examples.py

Needs build/bench (python tools/benchmark/make_bench.py --part human --part human2) for the human clips and the
Piper voice downloaded by `make_bench.py --part tts`. All sources are redistributable:
  - LibriSpeech (CC BY 4.0), PolyAI MINDS-14 (CC BY 4.0)
  - Piper en_GB-alba-medium, trained on the CSTR Alba dataset (CC BY 4.0). Sentences are original text.
"""
from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "build" / "bench"
OUT = ROOT / "site" / "examples"
VOICE = ROOT / "build" / "src" / "en_GB-alba-medium.onnx"

HUMAN = [
    ("human-reading-1", "human_libri_001.wav", "Audiobook reader", "LibriSpeech (CC BY 4.0), LibriVox volunteer reader"),
    ("human-reading-2", "human_libri_013.wav", "Another audiobook reader", "LibriSpeech (CC BY 4.0), LibriVox volunteer reader"),
]
PHONE = ("human-phone", "human_phone_006.wav", "Phone call", "PolyAI MINDS-14 (CC BY 4.0), 8 kHz telephone recording")
AI = [
    ("ai-voice-1", "The weather looked uncertain this morning, so we packed umbrellas just in case and set off along the river path before the crowds arrived."),
    ("ai-voice-2", "Please remember to save your work often, because even the best software can occasionally surprise us at the worst possible moment."),
]


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    return (0.89 * x / max(1e-9, float(np.abs(x).max()))).astype(np.float32) if np.abs(x).max() > 0.89 else x.astype(np.float32)


def write(name: str, x: np.ndarray) -> int:
    path = OUT / f"{name}.flac"
    sf.write(path, x, 16000, format="FLAC", subtype="PCM_16")
    return path.stat().st_size


def main() -> None:
    from piper import PiperVoice

    OUT.mkdir(parents=True, exist_ok=True)
    items = []

    for ident, src, title, credit in HUMAN + [PHONE]:
        x, sr = sf.read(BENCH / src, dtype="float32")
        size = write(ident, to_16k(x, sr))
        kind = "phone" if ident == PHONE[0] else "human"
        items.append({"id": ident, "title": title, "kind": kind, "file": f"examples/{ident}.flac", "credit": credit, "seconds": round(len(x) / sr, 1), "bytes": size})

    voice = PiperVoice.load(str(VOICE))
    for ident, text in AI:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(text, wf)
        buf.seek(0)
        x, sr = sf.read(buf, dtype="float32")
        size = write(ident, to_16k(x, sr))
        items.append({"id": ident, "title": "AI voice " + ident[-1], "kind": "ai", "file": f"examples/{ident}.flac", "credit": "Piper TTS (MIT) with the en_GB alba voice (CC BY 4.0, CSTR, University of Edinburgh)", "seconds": round(len(x) / sr, 1), "bytes": size})

    (OUT / "examples.json").write_text(json.dumps({"examples": items}, indent=2), encoding="utf-8")
    print(f"{len(items)} clips, {sum(i['bytes'] for i in items) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
