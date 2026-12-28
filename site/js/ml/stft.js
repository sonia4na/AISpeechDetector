// Complex-compressed STFT front end of Distill-MOS (re-implemented so the ONNX graph only holds
// the CNN + transformer). Must stay numerically identical to tools/export_distillmos.py::reference_spec.
export const SEG = 122880; // 7.68 s at 16 kHz
export const SEG_HOP = 40_000; // 2.5 s; the reference uses 1 s (MAE 0.016, max 0.045 MOS on 31 clips > 8 s, ~40 % fewer segments)
export const WIN = 320;
export const HOP = 160;
export const BINS = WIN / 2 + 1;
export const FRAMES = 768;

let tables = null;

function getTables() {
  if (!tables) {
    const cos = new Float64Array(BINS * WIN);
    const sin = new Float64Array(BINS * WIN);
    for (let k = 0; k < BINS; k++) {
      for (let n = 0; n < WIN; n++) {
        const a = (2 * Math.PI * ((k * n) % WIN)) / WIN;
        cos[k * WIN + n] = Math.cos(a);
        sin[k * WIN + n] = Math.sin(a);
      }
    }
    const hann = new Float64Array(WIN);
    for (let n = 0; n < WIN; n++) hann[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / WIN);
    tables = { cos, sin, hann };
  }
  return tables;
}

/** Split audio into 7.68 s segments (zero-padded if shorter) with evenly spread starts. */
export function segments(wave, hop = SEG_HOP) {
  let x = wave;
  let over = x.length - SEG;
  if (over < 0) {
    const padded = new Float32Array(SEG);
    padded.set(x);
    x = padded;
    over = 0;
  }
  const count = Math.ceil(over / hop) + 1;
  const out = [];
  for (let i = 0; i < count; i++) {
    const c = count === 1 ? 0 : i / (count - 1);
    const start = Math.floor(c * over);
    out.push(x.subarray(start, start + SEG));
  }
  return out;
}

/** One segment (SEG samples) -> Float32Array laid out as [2][BINS][FRAMES]. */
export function distillSpec(segment) {
  if (segment.length !== SEG) throw new Error(`segment must have ${SEG} samples`);
  const { cos, sin, hann } = getTables();
  let peak = 0;
  for (let i = 0; i < SEG; i++) peak = Math.max(peak, Math.abs(segment[i]));
  const inv = 1 / (peak + 1e-8);
  const pad = (WIN - HOP) / 2;
  const padded = new Float64Array(SEG + 2 * pad);
  for (let i = 0; i < SEG; i++) padded[pad + i] = segment[i] * inv;
  for (let i = 0; i < pad; i++) {
    padded[pad - 1 - i] = padded[pad + 1 + i]; // reflect (edge sample not repeated)
    padded[pad + SEG + i] = padded[pad + SEG - 2 - i];
  }
  const out = new Float32Array(2 * BINS * FRAMES);
  const frame = new Float64Array(WIN);
  for (let t = 0; t < FRAMES; t++) {
    const base = t * HOP;
    for (let n = 0; n < WIN; n++) frame[n] = padded[base + n] * hann[n];
    for (let k = 0; k < BINS; k++) {
      let re = 0;
      let im = 0;
      const row = k * WIN;
      for (let n = 0; n < WIN; n++) {
        re += frame[n] * cos[row + n];
        im -= frame[n] * sin[row + n];
      }
      const mag = Math.max(Math.sqrt(re * re + im * im), 1e-12);
      const scale = Math.pow(mag, 0.3) / mag;
      out[k * FRAMES + t] = re * scale;
      out[BINS * FRAMES + k * FRAMES + t] = im * scale;
    }
  }
  return out;
}
