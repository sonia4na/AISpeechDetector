import { decodeToMono16k, DecodeError } from './audio/decode.js';
import { SAMPLE_RATE } from './audio/features.js';
import { analyze, Cancelled } from './analysis/pipeline.js';
import { ScorerClient } from './ml/client.js';
import { clearModelCache, isCached } from './ml/model-store.js';
import { $, formatBytes, formatTime, h } from './ui/dom.js';
import { Recorder } from './ui/recorder.js';
import { renderResult, summaryText } from './ui/result.js';
import { Waveform } from './ui/waveform.js';

const ORT_WASM_BYTES = 15 * 1024 * 1024; // vendored onnxruntime-web WASM binary
const MAX_SECONDS = 30 * 60;

const base = new URL('.', document.baseURI);
const ortUrl = new URL('vendor/ort/ort.wasm.min.mjs', base).href;
const modelsBase = new URL('models/', base).href;

const els = {
  drop: $('#drop'),
  file: $('#file'),
  record: $('#record'),
  recordLabel: $('#record-label'),
  examples: $('#examples'),
  banner: $('#banner'),
  session: $('#session'),
  fileName: $('#file-name'),
  fileMeta: $('#file-meta'),
  clear: $('#clear'),
  player: $('#player'),
  ready: $('#ready'),
  analyze: $('#analyze'),
  progress: $('#progress'),
  bar: $('.bar'),
  barFill: $('#bar-fill'),
  cancel: $('#cancel'),
  error: $('#error'),
  result: $('#result'),
  clearCache: $('#clear-cache'),
};

const app = {
  config: null,
  manifest: null,
  client: null,
  wave: null,
  fileName: '',
  objectUrl: null,
  depth: 'quick',
  runId: 0,
  busy: false,
  result: null,
  recorder: null,
};

const waveform = new Waveform($('#wave'), { onSeek: (t) => playFrom(t) });

function playFrom(seconds) {
  els.player.currentTime = seconds;
  els.player.play().catch(() => {});
}

els.player.addEventListener('timeupdate', () => waveform.setPlayhead(els.player.currentTime));
els.player.addEventListener('ended', () => waveform.setPlayhead(null));

/* ---------- helpers ---------- */

const json = async (path) => {
  const res = await fetch(new URL(path, base));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
};

function showBanner(text) {
  els.banner.textContent = text;
  els.banner.hidden = !text;
}

function modelsFor(depth) {
  return Object.entries(app.manifest.models)
    .filter(([, m]) => depth === 'thorough' || m.tier === 'quick')
    .map(([id, entry]) => ({ id, entry }));
}

function getClient() {
  app.client ??= new ScorerClient({ ortUrl, baseUrl: modelsBase });
  return app.client;
}

const STEP_ORDER = ['read', 'models', 'listen', 'decide'];

function setStep(name, detail = '') {
  const idx = STEP_ORDER.indexOf(name);
  els.progress.querySelectorAll('li').forEach((li) => {
    const i = STEP_ORDER.indexOf(li.dataset.step);
    li.classList.toggle('done', i < idx);
    li.classList.toggle('active', i === idx);
    if (i === idx) li.querySelector('.step-detail').textContent = detail;
    else if (i > idx) li.querySelector('.step-detail').textContent = '';
  });
}

function setBar(fraction) {
  const indeterminate = fraction == null;
  els.bar.classList.toggle('indeterminate', indeterminate);
  els.barFill.style.width = indeterminate ? '' : `${Math.max(4, Math.round(fraction * 100))}%`;
  if (indeterminate) els.bar.removeAttribute('aria-valuenow');
  else els.bar.setAttribute('aria-valuenow', String(Math.round(fraction * 100)));
}

function setBusy(busy) {
  app.busy = busy;
  els.progress.hidden = !busy;
  els.ready.hidden = busy || !app.wave || (!!app.result && app.result.depth === app.depth);
  els.drop.setAttribute('aria-disabled', String(busy));
  document.querySelectorAll('input[name="depth"]').forEach((r) => (r.disabled = busy));
  els.examples.querySelectorAll('button').forEach((b) => (b.disabled = busy));
}

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = !message;
}

function updateAnalyzeLabel() {
  els.analyze.textContent = app.result ? `Analyze again (${app.depth === 'quick' ? 'Quick' : 'Thorough'})` : `Analyze (${app.depth === 'quick' ? 'Quick' : 'Thorough'})`;
}

/* ---------- depth hints ---------- */

async function refreshHints() {
  if (!app.manifest) return;
  const quick = modelsFor('quick');
  const thorough = app.manifest.models;
  const cachedQuick = (await Promise.all(quick.map((m) => isCached(m.entry, modelsBase)))).every(Boolean);
  const quickBytes = quick.reduce((s, m) => s + m.entry.bytes, 0) + ORT_WASM_BYTES;
  $('#hint-quick').textContent = cachedQuick ? 'Fast first look · ready on this device' : `Fast first look · ${formatBytes(quickBytes)} to download once`;
  const deep = Object.values(thorough).filter((m) => m.tier === 'thorough');
  const cachedDeep = (await Promise.all(deep.map((m) => isCached(m, modelsBase)))).every(Boolean);
  const deepBytes = deep.reduce((s, m) => s + m.bytes, 0);
  $('#hint-thorough').textContent = cachedDeep ? 'Most reliable · ready on this device' : `Most reliable · adds ${formatBytes(deepBytes)} to download once`;
}

function setDepth(depth) {
  app.depth = depth;
  const radio = document.querySelector(`input[name="depth"][value="${depth}"]`);
  if (radio) radio.checked = true;
  updateAnalyzeLabel();
}

/* ---------- analysis ---------- */

async function run(depth) {
  if (app.busy || !app.wave) return;
  const runId = ++app.runId;
  const cancelled = () => runId !== app.runId;
  showError('');
  setBusy(true);
  els.result.replaceChildren();
  app.result = null;
  waveform.setRegions([]);

  try {
    const needed = modelsFor(depth);
    const downloads = new Map();
    setStep('models', 'Starting…');
    setBar(null);
    await getClient().load(needed, (m) => {
      if (cancelled()) return;
      if (m.stage === 'download') {
        downloads.set(m.model, m);
        const fresh = [...downloads.values()].filter((d) => !d.cached);
        if (fresh.length) {
          const done = fresh.reduce((s, d) => s + d.done, 0);
          const total = fresh.reduce((s, d) => s + d.total, 0);
          setStep('models', `Downloading ${formatBytes(done)} of ${formatBytes(total)} (one-time)`);
          setBar(done / total);
        } else {
          setStep('models', 'Loading from this device…');
        }
      } else if (m.stage === 'prepare') {
        setStep('models', 'Preparing…');
        setBar(null);
      }
    });
    if (cancelled()) return;

    const only = needed.map((m) => m.id);
    const result = await analyze(app.wave, {
      config: app.config,
      depth,
      scoreChunk: (w) => getClient().score(w, only),
      isCancelled: cancelled,
      onProgress: (p) => {
        if (p.stage === 'score') {
          setStep('listen', p.chunks > 1 ? `Part ${p.chunk + 1} of ${p.chunks}` : 'This takes a few seconds');
          setBar(null);
        } else if (p.stage === 'prepare') {
          setStep('listen', 'Measuring the recording');
        }
      },
    });
    if (cancelled()) return;

    setStep('decide');
    app.result = { ...result, depth };
    waveform.setRegions(result.chunks);
    setBusy(false);
    updateAnalyzeLabel();
    renderResult(els.result, {
      result: app.result,
      config: app.config,
      fileName: app.fileName,
      depth,
      handlers: {
        onPlay: playFrom,
        onCopy: () => navigator.clipboard.writeText(summaryText({ result: app.result, fileName: app.fileName, depth })),
        onDeeper: () => {
          setDepth('thorough');
          run('thorough');
        },
      },
    });
    refreshHints();
  } catch (err) {
    if (err instanceof Cancelled || err?.name === 'Cancelled' || cancelled()) return;
    console.error(err);
    setBusy(false);
    showError(`Something went wrong: ${err?.message || err}. Please try again, or try a different file.`);
  }
}

function cancelRun() {
  if (!app.busy) return;
  app.runId++;
  app.client?.cancel();
  setBusy(false);
  updateAnalyzeLabel();
}

/* ---------- loading audio ---------- */

function resetSession() {
  app.runId++;
  if (app.busy) app.client?.cancel();
  app.wave = null;
  app.result = null;
  if (app.objectUrl) URL.revokeObjectURL(app.objectUrl);
  app.objectUrl = null;
  els.player.removeAttribute('src');
  els.player.load();
  els.result.replaceChildren();
  showError('');
  setBusy(false);
  els.ready.hidden = true;
}

async function loadFile(file, displayName) {
  if (app.busy || !app.manifest) return;
  resetSession();
  app.fileName = displayName || file.name || 'Audio';
  els.session.hidden = false;
  els.fileName.textContent = app.fileName;
  els.fileMeta.textContent = '';
  waveform.setAudio(new Float32Array(1));
  app.objectUrl = URL.createObjectURL(file);
  els.player.src = app.objectUrl;
  els.session.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  setBusy(true);
  setStep('read');
  setBar(null);
  try {
    let wave = await decodeToMono16k(file);
    let truncated = false;
    if (wave.length > MAX_SECONDS * SAMPLE_RATE) {
      wave = wave.slice(0, MAX_SECONDS * SAMPLE_RATE);
      truncated = true;
    }
    app.wave = wave;
    waveform.setAudio(wave);
    els.fileMeta.textContent = `${formatTime(wave.length / SAMPLE_RATE)} · ${formatBytes(file.size)}${truncated ? ' · only the first 30 minutes are analysed' : ''}`;
    setBusy(false);
    await run(app.depth);
  } catch (err) {
    setBusy(false);
    showError(err instanceof DecodeError ? err.message : `This file could not be read: ${err?.message || err}`);
  }
}

/* ---------- wiring ---------- */

function wireInput() {
  els.drop.addEventListener('click', () => !app.busy && els.file.click());
  els.drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (!app.busy) els.file.click();
    }
  });
  els.file.addEventListener('change', () => {
    const f = els.file.files[0];
    els.file.value = '';
    if (f) loadFile(f);
  });

  let depth = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    depth++;
    document.body.classList.add('dragging');
  });
  window.addEventListener('dragleave', () => {
    depth = Math.max(0, depth - 1);
    if (!depth) document.body.classList.remove('dragging');
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    depth = 0;
    document.body.classList.remove('dragging');
    const f = e.dataTransfer?.files?.[0];
    if (f) loadFile(f);
  });

  window.addEventListener('paste', (e) => {
    const f = [...(e.clipboardData?.files || [])].find((x) => /^(audio|video)\//.test(x.type));
    if (f) loadFile(f, 'Pasted audio');
  });

  document.querySelectorAll('input[name="depth"]').forEach((r) =>
    r.addEventListener('change', () => {
      setDepth(r.value);
      if (app.wave && !app.busy) els.ready.hidden = !!app.result && app.result.depth === app.depth;
    }));
  els.analyze.addEventListener('click', () => run(app.depth));
  els.cancel.addEventListener('click', cancelRun);
  els.clear.addEventListener('click', () => {
    resetSession();
    els.session.hidden = true;
    app.wave = null;
  });

  els.clearCache.addEventListener('click', async () => {
    await clearModelCache();
    els.clearCache.textContent = 'Deleted ✓';
    setTimeout(() => (els.clearCache.textContent = 'Delete downloaded models'), 2000);
    refreshHints();
  });

  if (!Recorder.supported()) {
    els.record.hidden = true;
    return;
  }
  const stopRecording = async () => {
    const recorder = app.recorder;
    app.recorder = null;
    els.record.classList.remove('recording');
    els.recordLabel.textContent = 'Record with microphone';
    const file = await recorder.stop();
    if (file.size) loadFile(file, 'Recording');
  };
  els.record.addEventListener('click', async () => {
    if (app.recorder) return stopRecording();
    if (app.busy) return;
    try {
      app.recorder = new Recorder();
      await app.recorder.start((s) => (els.recordLabel.textContent = `Stop recording (${formatTime(s)})`), stopRecording);
      els.record.classList.add('recording');
      els.recordLabel.textContent = 'Stop recording (0:00)';
    } catch (err) {
      app.recorder = null;
      showBanner(err?.name === 'NotAllowedError' ? 'Microphone access was blocked. Allow it in your browser, or upload a file instead.' : 'No microphone could be used. You can upload a file instead.');
    }
  });
}

async function wireExamples() {
  try {
    const { examples } = await json('examples/examples.json');
    for (const ex of examples) {
      const label = ex.kind === 'ai' ? '🤖' : ex.kind === 'phone' ? '📞' : '🎙';
      const button = h('button', { class: 'btn small', type: 'button', title: `${ex.title} · ${ex.credit}` }, `${label} ${ex.title}`);
      button.addEventListener('click', async () => {
        const blob = await (await fetch(new URL(ex.file, base))).blob();
        loadFile(new File([blob], `${ex.title}.flac`, { type: 'audio/flac' }), ex.title);
      });
      els.examples.append(button);
    }
  } catch {
    $('.examples').hidden = true;
  }
}

function supportProblem() {
  if (!window.WebAssembly) return 'This browser does not support WebAssembly, which the analysis needs. Please use a recent Chrome, Edge, Firefox or Safari.';
  if (!window.Worker || !(window.AudioContext || window.webkitAudioContext)) return 'This browser is missing features the analysis needs. Please use a recent Chrome, Edge, Firefox or Safari.';
  return '';
}

async function boot() {
  wireInput();
  const problem = supportProblem();
  if (problem) {
    showBanner(problem);
    return;
  }
  try {
    app.config = await json('config/verdict.json');
  } catch {
    showBanner('The app could not load its settings. Please reload the page.');
    return;
  }
  try {
    app.manifest = await json('models/manifest.json');
  } catch {
    showBanner('The analysis models are not available on this server yet, so analysis is disabled.');
    els.drop.setAttribute('aria-disabled', 'true');
    return;
  }
  wireExamples();
  refreshHints();
}

boot();
