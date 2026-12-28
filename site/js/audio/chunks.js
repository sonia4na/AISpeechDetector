import { SAMPLE_RATE } from './features.js';

const MARGIN = 0.3 * SAMPLE_RATE;

/**
 * Choose which parts of the file get scored.
 *  - Trim leading/trailing silence (with a small margin).
 *  - Up to `whole` seconds of speech are scored as a single chunk (matches how the thresholds were tuned).
 *  - Longer files are sampled with up to `maxChunks` evenly spread chunks of `chunk` seconds,
 *    each shifted to the nearby position with the most speech.
 * Returns [{ start, end, voicedFraction }] in samples.
 */
export function planChunks(features, { whole = 20, chunk = 10, maxChunks = 3 } = {}) {
  const total = features.frameDb.length * features.frameSamples;
  const start = Math.max(0, features.firstVoicedSample - MARGIN);
  const end = Math.min(total, features.lastVoicedSample + MARGIN);
  if (features.voicedSeconds === 0 || end <= start) return [];

  const voicedIn = (a, b) => {
    const fa = Math.floor(a / features.frameSamples);
    const fb = Math.min(features.voiced.length, Math.ceil(b / features.frameSamples));
    let v = 0;
    for (let f = fa; f < fb; f++) v += features.voiced[f];
    return fb > fa ? v / (fb - fa) : 0;
  };

  const length = end - start;
  if (length <= whole * SAMPLE_RATE) return [{ start, end, voicedFraction: voicedIn(start, end) }];

  const size = chunk * SAMPLE_RATE;
  const count = Math.max(1, Math.min(maxChunks, Math.floor(length / size)));
  const band = length / count;
  const chunks = [];
  for (let i = 0; i < count; i++) {
    const lo = start + i * band;
    const hi = start + (i + 1) * band;
    const center = (lo + hi) / 2;
    let best = null;
    const step = SAMPLE_RATE; // 1 s search grid inside the band
    for (let s = lo; s + size <= hi + 1; s += step) {
      const frac = voicedIn(s, s + size);
      const dist = Math.abs(s + size / 2 - center);
      if (!best || frac > best.frac + 0.05 || (Math.abs(frac - best.frac) <= 0.05 && dist < best.dist)) best = { s, frac, dist };
    }
    const s = best ? best.s : Math.max(lo, center - size / 2);
    const e = Math.min(end, s + size);
    chunks.push({ start: Math.round(s), end: Math.round(e), voicedFraction: voicedIn(s, e) });
  }
  return chunks;
}
