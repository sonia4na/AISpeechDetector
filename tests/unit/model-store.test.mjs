import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { loadModel } from '../../site/js/ml/model-store.js';

function fakeFetch(files) {
  return async (url) => {
    const name = new URL(url).pathname.split('/').pop();
    return files[name] ? new Response(files[name]) : new Response('missing', { status: 404 });
  };
}

const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');

test('loadModel reassembles a model published in parts and verifies its hash', async () => {
  const data = Uint8Array.from({ length: 1000 }, (_, i) => (i * 7) % 256);
  const files = { 'm.onnx.part0': data.slice(0, 600), 'm.onnx.part1': data.slice(600) };
  const entry = {
    file: 'm.onnx',
    bytes: data.length,
    sha256: sha(data),
    parts: [{ file: 'm.onnx.part0', bytes: 600 }, { file: 'm.onnx.part1', bytes: 400 }],
  };
  const real = globalThis.fetch;
  globalThis.fetch = fakeFetch(files);
  try {
    const seen = [];
    const out = await loadModel(entry, 'http://localhost/models/', (loaded, total) => seen.push([loaded, total]));
    assert.deepEqual(out, data);
    assert.deepEqual(seen.at(-1), [1000, 1000]);

    await assert.rejects(loadModel({ ...entry, sha256: '0'.repeat(64) }, 'http://localhost/models/'), /integrity/);
    await assert.rejects(loadModel({ ...entry, bytes: 999 }, 'http://localhost/models/'), /larger than expected/);
  } finally {
    globalThis.fetch = real;
  }
});

test('loadModel downloads a single-file model and reports HTTP errors', async () => {
  const data = new Uint8Array([1, 2, 3, 4, 5]);
  const entry = { file: 'one.onnx', bytes: 5, sha256: sha(data) };
  const real = globalThis.fetch;
  globalThis.fetch = fakeFetch({ 'one.onnx': data });
  try {
    assert.deepEqual(await loadModel(entry, 'http://localhost/models/'), data);
    await assert.rejects(loadModel({ ...entry, file: 'gone.onnx' }, 'http://localhost/models/'), /HTTP 404/);
  } finally {
    globalThis.fetch = real;
  }
});
