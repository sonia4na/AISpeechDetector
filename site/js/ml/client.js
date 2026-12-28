/** Main-thread handle for the inference worker. One request at a time; cancel() recreates the worker. */
export class ScorerClient {
  constructor({ ortUrl, baseUrl }) {
    this.ortUrl = ortUrl;
    this.baseUrl = baseUrl;
    this.nextId = 1;
    this.pending = new Map();
    this.ready = new Set();
    this.spawn();
  }

  spawn() {
    this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }) => this.onMessage(data);
    this.worker.onerror = (e) => this.failAll(new Error(e.message || 'The analysis worker crashed.'));
    this.ready = new Set();
  }

  onMessage(data) {
    const p = this.pending.get(data.id);
    if (!p) return;
    if (data.type === 'progress') p.onProgress?.(data);
    else {
      this.pending.delete(data.id);
      if (data.type === 'error') p.reject(new Error(data.message));
      else if (data.type === 'ready') {
        data.models.forEach((m) => this.ready.add(m));
        p.resolve(data);
      } else p.resolve(data.scores);
    }
  }

  failAll(err) {
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }

  request(message, onProgress, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  /** models: [{ id, entry }] from the manifest. Downloads (or reads from cache), verifies and prepares them. */
  load(models, onProgress) {
    return this.request({ type: 'init', ortUrl: this.ortUrl, baseUrl: this.baseUrl, models }, onProgress);
  }

  score(wave, only) {
    const copy = wave.slice();
    return this.request({ type: 'score', wave: copy, only }, null, [copy.buffer]);
  }

  /** Abort whatever is running. Loaded models are lost (cached bytes are not), so callers must load() again. */
  cancel() {
    this.worker.terminate();
    this.failAll(Object.assign(new Error('Cancelled'), { name: 'Cancelled' }));
    this.spawn();
  }
}
