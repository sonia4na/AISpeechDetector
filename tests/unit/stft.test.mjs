import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { distillSpec, segments, SEG, BINS, FRAMES } from '../../site/js/ml/stft.js';

// Must stay identical to test_signal() in tools/make_golden.py.
function testSignal(n) {
  const out = new Float32Array(n);
  let state = 12345;
  for (let i = 0; i < n; i++) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const noise = (state / 2 ** 32) * 2 - 1;
    const env = 0.5 + 0.5 * Math.sin((2 * Math.PI * i) / 8000);
    out[i] = noise * env * 0.3 + 0.4 * Math.sin((2 * Math.PI * 440 * i) / 16000);
  }
  return out;
}

const golden = JSON.parse(readFileSync(new URL('../fixtures/stft_golden.json', import.meta.url), 'utf8'));

test('distillSpec matches the Python reference front end', () => {
  const spec = distillSpec(testSignal(SEG));
  assert.equal(spec.length, 2 * BINS * FRAMES);
  assert.deepEqual(golden.shape, [2, BINS, FRAMES]);
  for (const [c, k, t, expected] of golden.points) {
    const actual = spec[c * BINS * FRAMES + k * FRAMES + t];
    assert.ok(Math.abs(actual - expected) < 1e-4 * Math.max(1, Math.abs(expected)), `(${c},${k},${t}): ${actual} vs ${expected}`);
  }
  let sum = 0;
  for (const v of spec) sum += Math.abs(v);
  assert.ok(Math.abs(sum - golden.sumAbs) / golden.sumAbs < 1e-4);
});

test('segments zero-pads short audio and spreads long audio evenly', () => {
  const short = segments(testSignal(golden.shortPadSamples));
  assert.equal(short.length, 1);
  assert.equal(short[0].length, SEG);
  assert.equal(short[0][SEG - 1], 0);

  const long = segments(new Float32Array(golden.longSamples));
  assert.equal(long.length, golden.longStarts.length);
  assert.ok(long.every((s) => s.length === SEG));
});
