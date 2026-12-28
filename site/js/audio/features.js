import { fft } from './fft.js';

export const SAMPLE_RATE = 16000;
const FRAME = 320; // 20 ms at 16 kHz

function percentile(sorted, p) {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round((sorted.length - 1) * p)))];
}

/** Voice-activity decision per 20 ms frame (energy based, adaptive to the noise floor). */
export function detectVoice(x) {
  const n = Math.floor(x.length / FRAME);
  const frameDb = new Float32Array(n);
  for (let f = 0; f < n; f++) {
    let e = 0;
    for (let i = f * FRAME, end = i + FRAME; i < end; i++) e += x[i] * x[i];
    frameDb[f] = 10 * Math.log10(e / FRAME + 1e-12);
  }
  const voiced = new Uint8Array(n);
  if (n === 0) return { frameDb, voiced, noiseFloorDb: -120, speechDb: -120 };
  const sorted = Float32Array.from(frameDb).sort();
  const noiseFloorDb = percentile(sorted, 0.1);
  const speechDb = percentile(sorted, 0.95);
  if (speechDb > -70) {
    const threshold = Math.max(noiseFloorDb + 10, speechDb - 30);
    for (let f = 0; f < n; f++) voiced[f] = frameDb[f] > threshold ? 1 : 0;
    fillGaps(voiced, 5);
    dropBlips(voiced, 3);
  }
  return { frameDb, voiced, noiseFloorDb, speechDb };
}

function fillGaps(v, maxGap) {
  let i = 0;
  while (i < v.length) {
    if (v[i]) { i++; continue; }
    let j = i;
    while (j < v.length && !v[j]) j++;
    if (i > 0 && j < v.length && j - i <= maxGap) v.fill(1, i, j);
    i = j;
  }
}

function dropBlips(v, minRun) {
  let i = 0;
  while (i < v.length) {
    if (!v[i]) { i++; continue; }
    let j = i;
    while (j < v.length && v[j]) j++;
    if (j - i < minRun) v.fill(0, i, j);
    i = j;
  }
}

/**
 * Welch-style average spectrum (Hann 512, hop 256) and the ratio of high band (4.5-7.8 kHz)
 * to speech band (0.3-3.4 kHz) in dB. Telephone / narrowband audio sits far below -45 dB.
 */
export function hiMidRatioDb(x) {
  const nfft = 512;
  const hop = 256;
  const window = new Float64Array(nfft);
  for (let i = 0; i < nfft; i++) window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nfft);
  const power = new Float64Array(nfft / 2 + 1);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  let segments = 0;
  for (let start = 0; start + nfft <= x.length; start += hop) {
    let mean = 0;
    for (let i = 0; i < nfft; i++) mean += x[start + i];
    mean /= nfft;
    for (let i = 0; i < nfft; i++) { re[i] = (x[start + i] - mean) * window[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k <= nfft / 2; k++) power[k] += re[k] * re[k] + im[k] * im[k];
    segments++;
  }
  if (!segments) return 0;
  let mid = 0;
  let hi = 0;
  for (let k = 10; k <= 108; k++) mid += power[k];
  for (let k = 144; k <= 249; k++) hi += power[k];
  return 10 * Math.log10((hi + 1e-30) / (mid + 1e-30));
}

export function analyzeSignal(x, sr = SAMPLE_RATE) {
  if (sr !== SAMPLE_RATE) throw new Error(`expected ${SAMPLE_RATE} Hz audio`);
  let peak = 0;
  let clipped = 0;
  let energy = 0;
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i]);
    if (a > peak) peak = a;
    if (a >= 0.995) clipped++;
    energy += x[i] * x[i];
  }
  const { frameDb, voiced, noiseFloorDb, speechDb } = detectVoice(x);
  let voicedFrames = 0;
  let first = -1;
  let last = -1;
  for (let f = 0; f < voiced.length; f++) {
    if (!voiced[f]) continue;
    voicedFrames++;
    if (first < 0) first = f;
    last = f;
  }
  return {
    sampleRate: sr,
    duration: x.length / sr,
    peak,
    clippingPct: x.length ? (100 * clipped) / x.length : 0,
    rmsDb: 10 * Math.log10(energy / Math.max(1, x.length) + 1e-12),
    frameSamples: FRAME,
    frameDb,
    voiced,
    voicedSeconds: (voicedFrames * FRAME) / sr,
    voicedFraction: voiced.length ? voicedFrames / voiced.length : 0,
    firstVoicedSample: first < 0 ? 0 : first * FRAME,
    lastVoicedSample: last < 0 ? 0 : (last + 1) * FRAME,
    noiseFloorDb,
    speechDb,
    hiMidDb: hiMidRatioDb(x),
  };
}
