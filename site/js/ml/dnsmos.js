import { SAMPLE_RATE } from '../audio/features.js';

export const DNS_LEN = Math.floor(9.01 * SAMPLE_RATE); // 144160

// Non-personalised polynomial fits from Microsoft's dnsmos_local.py (raw -> MOS), highest order first.
const POLY = {
  sig: [-0.08397278, 1.22083953, 0.0052439],
  bak: [-0.13166888, 1.60915514, -0.39604546],
  ovr: [-0.06766283, 1.11546468, 0.04602535],
};

const poly = (c, x) => (c[0] * x + c[1]) * x + c[2];

export function dnsmosPoly([sig, bak, ovr]) {
  return { sig: poly(POLY.sig, sig), bak: poly(POLY.bak, bak), ovr: poly(POLY.ovr, ovr) };
}

/**
 * Tile short audio until one 9.01 s window fits (the reference does the same), then pick up to `maxWindows`
 * evenly spaced windows on a 1 s grid. Averaging all windows is the reference; two windows track it within
 * MAE 0.01-0.02 MOS on the benchmark at a fraction of the cost.
 */
export function dnsmosWindows(wave, maxWindows = 2) {
  let x = wave;
  while (x.length < DNS_LEN) {
    const doubled = new Float32Array(Math.max(1, x.length) * 2);
    doubled.set(x);
    doubled.set(x, x.length);
    x = doubled;
  }
  const hops = Math.floor(x.length / SAMPLE_RATE - 9.01) + 1;
  const starts = [];
  for (let i = 0; i < hops; i++) if (i * SAMPLE_RATE + DNS_LEN <= x.length) starts.push(i * SAMPLE_RATE);
  const picked = [];
  if (starts.length <= maxWindows) picked.push(...starts);
  else for (let j = 0; j < maxWindows; j++) picked.push(starts[Math.round((j * (starts.length - 1)) / (maxWindows - 1))]);
  return picked.map((s) => x.subarray(s, s + DNS_LEN));
}
