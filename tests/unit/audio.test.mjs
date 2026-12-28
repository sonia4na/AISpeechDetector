import test from 'node:test';
import assert from 'node:assert/strict';
import { analyzeSignal, SAMPLE_RATE, hiMidRatioDb } from '../../site/js/audio/features.js';
import { planChunks } from '../../site/js/audio/chunks.js';
import { resample } from '../../site/js/audio/resample.js';
import { dnsmosWindows, dnsmosPoly, DNS_LEN } from '../../site/js/ml/dnsmos.js';

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 2 ** 32 - 0.5;
  };
}

/** Speech-like test audio: bursts of harmonic tone + noise separated by quiet gaps. */
function speechLike(seconds, { silenceBefore = 0, silenceAfter = 0, noise = 0.001 } = {}) {
  const n = Math.round((seconds + silenceBefore + silenceAfter) * SAMPLE_RATE);
  const rand = lcg(1);
  const x = new Float32Array(n);
  const from = silenceBefore * SAMPLE_RATE;
  const to = n - silenceAfter * SAMPLE_RATE;
  for (let i = 0; i < n; i++) {
    let v = noise * rand();
    if (i >= from && i < to) {
      const t = i / SAMPLE_RATE;
      const burst = Math.sin(2 * Math.PI * 3 * t) > -0.6 ? 1 : 0.02; // syllable-like gating
      v += burst * 0.25 * (Math.sin(2 * Math.PI * 180 * t) + 0.5 * Math.sin(2 * Math.PI * 1400 * t) + 0.3 * Math.sin(2 * Math.PI * 5500 * t));
    }
    x[i] = v;
  }
  return x;
}

test('voice detection finds the speech and ignores leading/trailing silence', () => {
  const f = analyzeSignal(speechLike(6, { silenceBefore: 2, silenceAfter: 2 }));
  assert.ok(f.voicedSeconds > 4.5 && f.voicedSeconds < 7, `voiced ${f.voicedSeconds}`);
  assert.ok(f.firstVoicedSample / SAMPLE_RATE > 1.7 && f.firstVoicedSample / SAMPLE_RATE < 2.3);
  assert.ok(f.lastVoicedSample / SAMPLE_RATE > 7.7 && f.lastVoicedSample / SAMPLE_RATE < 8.3);
});

test('silence has no voiced frames', () => {
  const f = analyzeSignal(new Float32Array(SAMPLE_RATE * 3));
  assert.equal(f.voicedSeconds, 0);
});

test('narrowband (telephone-like) audio is detected by the hi/mid ratio', () => {
  const wide = speechLike(4);
  const narrow = new Float32Array(wide.length);
  for (let i = 0; i < wide.length; i++) {
    const t = i / SAMPLE_RATE;
    narrow[i] = 0.3 * (Math.sin(2 * Math.PI * 300 * t) + Math.sin(2 * Math.PI * 1200 * t)) * (0.6 + 0.4 * Math.sin(2 * Math.PI * 3 * t));
  }
  assert.ok(hiMidRatioDb(narrow) < -45);
  assert.ok(hiMidRatioDb(wide) > -45);
});

test('clipping is measured', () => {
  const x = new Float32Array(1000).fill(0.1);
  x.fill(1, 0, 20);
  assert.ok(Math.abs(analyzeSignal(x).clippingPct - 2) < 1e-9);
});

test('planChunks: short speech is one trimmed chunk, long speech gets <= 3 chunks of 10 s', () => {
  const short = planChunks(analyzeSignal(speechLike(6, { silenceBefore: 2, silenceAfter: 2 })));
  assert.equal(short.length, 1);
  assert.ok((short[0].end - short[0].start) / SAMPLE_RATE < 7.5);

  const long = planChunks(analyzeSignal(speechLike(90)));
  assert.equal(long.length, 3);
  for (const c of long) assert.ok(Math.abs((c.end - c.start) / SAMPLE_RATE - 10) < 0.1);
  assert.ok(long[0].end <= long[1].start + 1 && long[1].end <= long[2].start + 1);

  assert.equal(planChunks(analyzeSignal(new Float32Array(SAMPLE_RATE * 3))).length, 0);
});

test('resample keeps tone frequency and duration', () => {
  const sr = 44100;
  const x = Float32Array.from({ length: sr }, (_, i) => Math.sin((2 * Math.PI * 1000 * i) / sr));
  const y = resample(x, sr, SAMPLE_RATE);
  assert.equal(y.length, SAMPLE_RATE);
  let crossings = 0;
  for (let i = 1; i < y.length; i++) if (y[i - 1] < 0 && y[i] >= 0) crossings++;
  assert.ok(Math.abs(crossings - 1000) <= 2, `crossings ${crossings}`);
});

test('DNSMOS windows: tiling, window count, polynomial', () => {
  const short = dnsmosWindows(new Float32Array(SAMPLE_RATE * 2));
  assert.equal(short.length, 2); // tiled to 16 s, two spread windows
  assert.equal(short[0].length, DNS_LEN);

  assert.equal(dnsmosWindows(new Float32Array(SAMPLE_RATE * 10)).length, 1);
  assert.equal(dnsmosWindows(new Float32Array(SAMPLE_RATE * 12)).length, 2);
  assert.equal(dnsmosWindows(new Float32Array(SAMPLE_RATE * 30), 2).length, 2);

  const p = dnsmosPoly([3, 3, 3]);
  assert.ok(Math.abs(p.sig - (-0.08397278 * 9 + 1.22083953 * 3 + 0.0052439)) < 1e-9);
});
