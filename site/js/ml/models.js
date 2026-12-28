import { segments, distillSpec, BINS, FRAMES } from './stft.js';
import { dnsmosWindows, dnsmosPoly, DNS_LEN } from './dnsmos.js';

/** Create ORT sessions from model bytes. `ort` is injected so the same code runs in the worker and in Node tests. */
export async function createSessions(ort, bytesByName, options = {}) {
  const sessions = {};
  for (const [name, bytes] of Object.entries(bytesByName)) {
    sessions[name] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', ...options });
  }
  return sessions;
}

const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

export class Scorer {
  constructor(ort, sessions) {
    this.ort = ort;
    this.sessions = sessions;
  }

  async distill(wave) {
    const segs = segments(wave);
    const perSegment = [];
    for (const seg of segs) {
      const spec = new this.ort.Tensor('float32', distillSpec(seg), [1, 2, BINS, FRAMES]);
      const out = await this.sessions.distillmos.run({ spec });
      perSegment.push(1 + 4 * out.q.data[0]);
    }
    return { mos: mean(perSegment), perSegment };
  }

  async dnsmos(wave) {
    const rows = [];
    for (const win of dnsmosWindows(wave)) {
      const input = new this.ort.Tensor('float32', win, [1, DNS_LEN]);
      const out = await this.sessions.dnsmos.run({ input_1: input });
      rows.push(dnsmosPoly(Array.from(out[Object.keys(out)[0]].data)));
    }
    return { sig: mean(rows.map((r) => r.sig)), bak: mean(rows.map((r) => r.bak)), ovr: mean(rows.map((r) => r.ovr)) };
  }

  async utmos(wave) {
    const input = new this.ort.Tensor('float32', wave, [1, wave.length]);
    const out = await this.sessions.utmos.run({ wave: input });
    return out.mos.data[0];
  }

  /** Score one chunk with every loaded model. */
  async scoreChunk(wave) {
    const result = {};
    if (this.sessions.distillmos) result.distill = await this.distill(wave);
    if (this.sessions.dnsmos) result.dnsmos = await this.dnsmos(wave);
    if (this.sessions.utmos) result.utmos = await this.utmos(wave);
    return result;
  }
}
