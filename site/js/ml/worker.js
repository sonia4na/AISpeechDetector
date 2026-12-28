// Runs all inference off the main thread. Messages in: init / score. Messages out: progress / ready / result / error.
import { loadModel } from './model-store.js';
import { createSessions, Scorer } from './models.js';

let ort = null;
let scorer = null;
const loaded = new Map(); // model id -> session

async function init({ id, ortUrl, baseUrl, models }) {
  if (!ort) {
    ort = await import(ortUrl);
    ort.env.wasm.wasmPaths = new URL('.', ortUrl).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
  }
  const wanted = models.filter((m) => !loaded.has(m.id));
  for (const m of wanted) {
    const bytes = await loadModel(m.entry, baseUrl, (done, total, cached) =>
      postMessage({ type: 'progress', id, stage: 'download', model: m.id, done, total, cached }));
    postMessage({ type: 'progress', id, stage: 'prepare', model: m.id });
    const [session] = Object.values(await createSessions(ort, { [m.id]: bytes }));
    loaded.set(m.id, session);
  }
  scorer = new Scorer(ort, Object.fromEntries(loaded));
  postMessage({ type: 'ready', id, models: [...loaded.keys()] });
}

async function score({ id, wave, only }) {
  if (!scorer) throw new Error('Models are not loaded yet');
  const active = only ? new Scorer(ort, Object.fromEntries(only.filter((k) => loaded.has(k)).map((k) => [k, loaded.get(k)]))) : scorer;
  const scores = await active.scoreChunk(wave);
  postMessage({ type: 'result', id, scores });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') await init(data);
    else if (data.type === 'score') await score(data);
  } catch (err) {
    postMessage({ type: 'error', id: data.id, message: err?.message || String(err) });
  }
};
