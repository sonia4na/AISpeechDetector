/** Windowed-sinc resampler (fallback when the browser cannot decode straight to 16 kHz). */
export function resample(x, fromRate, toRate) {
  if (fromRate === toRate) return x;
  const ratio = toRate / fromRate;
  const outLength = Math.floor(x.length * ratio);
  const out = new Float32Array(outLength);
  const cutoff = Math.min(1, ratio) * 0.97; // anti-alias when downsampling
  const zeroCrossings = 16;
  const support = zeroCrossings / cutoff;
  for (let i = 0; i < outLength; i++) {
    const center = i / ratio;
    const lo = Math.max(0, Math.ceil(center - support));
    const hi = Math.min(x.length - 1, Math.floor(center + support));
    let acc = 0;
    let norm = 0;
    for (let j = lo; j <= hi; j++) {
      const d = j - center;
      const t = d * cutoff;
      const sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
      const w = 0.5 + 0.5 * Math.cos((Math.PI * d) / support);
      const k = sinc * w;
      acc += x[j] * k;
      norm += k;
    }
    out[i] = norm ? acc / norm : 0;
  }
  return out;
}

export function toMono(channels) {
  if (channels.length === 1) return Float32Array.from(channels[0]);
  const out = new Float32Array(channels[0].length);
  for (const ch of channels) for (let i = 0; i < out.length; i++) out[i] += ch[i] / channels.length;
  return out;
}
