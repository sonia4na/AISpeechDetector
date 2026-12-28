import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { aggregate, decide } from '../../site/js/analysis/verdict.js';

const config = JSON.parse(readFileSync(new URL('../../site/config/verdict.json', import.meta.url), 'utf8'));
const clean = { voicedSeconds: 8, hiMidDb: -30, clippingPct: 0 };

const run = (scores, features = {}, depth = 'thorough') =>
  decide(config, { scores: { distill: 4.3, bak: 4.3, sig: 3.5, ovr: 3.3, utmos: 3.9, ...scores }, features: { ...clean, ...features }, depth });

test('thorough thresholds', () => {
  assert.equal(run({ utmos: 4.5 }).id, 'ai-like');
  assert.equal(run({ utmos: 4.2 }).id, 'very-clean');
  assert.equal(run({ utmos: 3.9 }).id, 'natural');
  assert.equal(run({ utmos: 2.9, distill: 3.9 }).id, 'low');
  assert.equal(run({ utmos: 4.5 }).confidence, 'moderate');
});

test('quick mode uses Distill-MOS and reports low confidence', () => {
  const v = run({ distill: 4.7 }, {}, 'quick');
  assert.equal(v.id, 'ai-like');
  assert.equal(v.model, 'Distill-MOS');
  assert.equal(v.confidence, 'low');
  assert.equal(run({ utmos: null, distill: 4.7 }, {}, 'thorough').tier, 'quick');
});

test("can't-tell guards: too short, narrowband, noisy", () => {
  assert.equal(run({}, { voicedSeconds: 1 }).id, 'cant-tell');
  assert.equal(run({}, { hiMidDb: -60 }).id, 'cant-tell');
  assert.equal(run({ bak: 2.2 }).id, 'cant-tell');
  assert.equal(run({}, { voicedSeconds: 2.5 }).confidence, 'low');
});

test('mixed signals: low naturalness with clean background', () => {
  assert.equal(run({ distill: 3.2, bak: 4.2, utmos: 3.5 }).id, 'mixed');
  assert.equal(run({ distill: 3.2, bak: 3.0, utmos: 2.5 }).id, 'low');
});

test('notes: clipping and model disagreement', () => {
  assert.ok(run({}, { clippingPct: 3 }).notes.some((n) => n.includes('clipped')));
  assert.ok(run({ utmos: 3.9, distill: 4.7 }).notes.some((n) => n.includes('disagree')));
  // Neighbouring bands (natural vs very clean) are normal model noise, not a disagreement.
  assert.ok(!run({ utmos: 3.9, distill: 4.55 }).notes.some((n) => n.includes('disagree')));
});

test('aggregate averages chunks and tolerates missing models', () => {
  const s = aggregate([
    { distill: { mos: 4 }, dnsmos: { sig: 3, bak: 4, ovr: 3 }, utmos: 3.5 },
    { distill: { mos: 5 }, dnsmos: { sig: 4, bak: 4, ovr: 3 }, utmos: 4.5 },
  ]);
  assert.equal(s.distill, 4.5);
  assert.equal(s.utmos, 4);
  assert.equal(aggregate([{ distill: { mos: 4 } }]).utmos, null);
});

test('every verdict id has copy', () => {
  for (const id of ['cant-tell', 'mixed', 'low', 'ai-like', 'very-clean', 'natural']) {
    assert.ok(config.verdicts[id].label && config.verdicts[id].headline && config.verdicts[id].summary, id);
  }
});
