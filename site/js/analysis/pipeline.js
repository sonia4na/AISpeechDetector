import { analyzeSignal } from '../audio/features.js';
import { planChunks } from '../audio/chunks.js';
import { aggregate, decide } from './verdict.js';

export class Cancelled extends Error {
  constructor() {
    super('Cancelled');
    this.name = 'Cancelled';
  }
}

/**
 * Run the full analysis on 16 kHz mono audio.
 * scoreChunk(wave, index) -> Promise<{distill?, dnsmos?, utmos?}> is injected: a worker proxy in the browser,
 * a Scorer in Node tests.
 * onProgress({ stage, chunk, chunks }) stages: 'prepare' | 'score' | 'done'.
 */
export async function analyze(wave, { config, depth, scoreChunk, onProgress = () => {}, isCancelled = () => false }) {
  onProgress({ stage: 'prepare' });
  const features = analyzeSignal(wave);
  const plan = planChunks(features);
  const chunks = [];

  for (let i = 0; i < plan.length; i++) {
    if (isCancelled()) throw new Cancelled();
    onProgress({ stage: 'score', chunk: i, chunks: plan.length });
    const piece = wave.slice(plan[i].start, plan[i].end);
    const scores = await scoreChunk(piece, i);
    chunks.push({ ...plan[i], scores });
  }
  if (isCancelled()) throw new Cancelled();

  const scores = aggregate(chunks.map((c) => c.scores));
  const verdict = decide(config, { scores, features, depth });
  onProgress({ stage: 'done' });
  return { features, chunks, scores, verdict, depth };
}
