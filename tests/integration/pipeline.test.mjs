// Compares the JS pipeline (onnxruntime-web WASM in Node) with the Python benchmark scores.
// Skipped automatically when the generated models / benchmark clips are not present.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';
import { createSessions, Scorer } from '../../site/js/ml/models.js';
import { analyze } from '../../site/js/analysis/pipeline.js';
import { readWav } from '../helpers/wav.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const modelsDir = `${root}build/models`;
const benchDir = `${root}build/bench`;
const ready = existsSync(`${modelsDir}/manifest.json`) && existsSync(`${benchDir}/scores.csv`);

function loadScores() {
  const [head, ...rows] = readFileSync(`${benchDir}/scores.csv`, 'utf8').trim().split(/\r?\n/);
  const cols = head.split(',');
  return rows.map((r) => Object.fromEntries(r.split(',').map((v, i) => [cols[i], isNaN(+v) ? v : +v])));
}

test('JS scores match the Python reference', { skip: !ready && 'models or benchmark not built', timeout: 600_000 }, async () => {
  ort.env.wasm.numThreads = 1;
  const manifest = JSON.parse(readFileSync(`${modelsDir}/manifest.json`, 'utf8'));
  const bytes = Object.fromEntries(Object.entries(manifest.models).map(([id, m]) => [id, readFileSync(`${modelsDir}/${m.file}`)]));
  const scorer = new Scorer(ort, await createSessions(ort, bytes));

  const bySource = new Map();
  for (const row of loadScores()) if (row.seconds <= 12 && !bySource.has(row.source)) bySource.set(row.source, row);

  for (const row of bySource.values()) {
    const { samples, sampleRate } = readWav(`${benchDir}/${row.file}`);
    assert.equal(sampleRate, 16000);
    const s = await scorer.scoreChunk(samples);
    const close = (name, actual, expected, tol) =>
      assert.ok(Math.abs(actual - expected) <= tol, `${row.file} ${name}: JS ${actual.toFixed(3)} vs Python ${expected.toFixed(3)}`);
    close('distill', s.distill.mos, row.distill, 0.06);
    close('utmos', s.utmos, row.utmos_fp32, 0.12); // quantized model: parity gate allows up to ~0.11 vs fp32
    close('dns_bak', s.dnsmos.bak, row.dns_bak, 0.2);
    close('dns_sig', s.dnsmos.sig, row.dns_sig, 0.2);
  }
});

test('full pipeline returns a verdict for a real clip', { skip: !ready && 'models or benchmark not built', timeout: 600_000 }, async () => {
  ort.env.wasm.numThreads = 1;
  const config = JSON.parse(readFileSync(`${root}site/config/verdict.json`, 'utf8'));
  const manifest = JSON.parse(readFileSync(`${modelsDir}/manifest.json`, 'utf8'));
  const bytes = Object.fromEntries(Object.entries(manifest.models).map(([id, m]) => [id, readFileSync(`${modelsDir}/${m.file}`)]));
  const scorer = new Scorer(ort, await createSessions(ort, bytes));
  const row = loadScores().find((r) => r.source === 'librispeech' && r.seconds < 8);
  const { samples } = readWav(`${benchDir}/${row.file}`);
  const result = await analyze(samples, { config, depth: 'thorough', scoreChunk: (w) => scorer.scoreChunk(w) });
  assert.ok(result.chunks.length >= 1);
  assert.ok(['natural', 'very-clean', 'ai-like'].includes(result.verdict.id), result.verdict.id);
  assert.ok(result.scores.utmos > 3 && result.scores.utmos < 5);
});
