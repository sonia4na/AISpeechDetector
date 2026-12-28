import { h, formatTime } from './dom.js';
import { SAMPLE_RATE } from '../audio/features.js';

const CONFIDENCE = { none: '', low: 'Confidence: low', moderate: 'Confidence: moderate' };

const f2 = (x) => (x == null ? '–' : x.toFixed(2));

function meter(verdict) {
  const t = verdict.thresholds;
  const lo = 1;
  const hi = 5;
  const pct = (v) => ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * 100;
  const zones = [
    { id: 'low', label: 'Low', from: lo, to: t.low },
    { id: 'natural', label: 'Natural', from: t.low, to: t.veryClean },
    { id: 'very-clean', label: 'Very clean', from: t.veryClean, to: t.aiLike },
    { id: 'ai-like', label: 'AI-like', from: t.aiLike, to: hi },
  ];
  const width = (z) => `${pct(z.to) - pct(z.from)}%`;
  return h(
    'div',
    { class: 'meter', role: 'img', 'aria-label': `${verdict.model} score ${f2(verdict.score)} out of 5` },
    h('div', { class: 'meter-bar' },
      zones.map((z) => h('div', { class: `meter-zone zone-${z.id}`, style: `width:${width(z)}` })),
      h('div', { class: 'meter-marker', style: `left:${pct(verdict.score)}%` }, h('span', {}, f2(verdict.score)))),
    h('div', { class: 'meter-legend' }, zones.map((z) => h('span', {}, h('i', { class: `dot zone-${z.id}`, 'aria-hidden': 'true' }), `${z.label} ${z.id === 'low' ? `< ${z.to.toFixed(2)}` : z.id === 'ai-like' ? `≥ ${z.from.toFixed(2)}` : `${z.from.toFixed(2)}–${z.to.toFixed(2)}`}`))),
  );
}

function scoreTable(result, thresholds) {
  const s = result.scores;
  const f = result.features;
  const rows = [
    ['UTMOS', s.utmos, 'Overall naturalness (1–5). Only in the Thorough check.'],
    ['Distill-MOS', s.distill, 'A small naturalness model (1–5). Used in the Quick check.'],
    ['Speech quality', s.sig, 'How clean the voice itself sounds (1–5).'],
    ['Background', s.bak, 'How free of background noise it is (1–5).'],
    ['Overall quality', s.ovr, 'Combined clarity, noise and distortion (1–5).'],
  ].filter((r) => r[1] != null);
  return h('table', { class: 'score-table' },
    h('thead', {}, h('tr', {}, h('th', {}, 'Measure'), h('th', {}, 'Score'), h('th', {}, 'What it means'))),
    h('tbody', {},
      rows.map(([name, value, hint]) => h('tr', {}, h('td', {}, name), h('td', {}, f2(value)), h('td', {}, hint))),
      h('tr', {}, h('td', {}, 'Speech found'), h('td', {}, `${f.voicedSeconds.toFixed(1)} s`), h('td', {}, `Of ${f.duration.toFixed(1)} s in total.`)),
      h('tr', {}, h('td', {}, 'Parts analysed'), h('td', {}, String(result.chunks.length)), h('td', {}, 'Long recordings are sampled in a few 10 second parts.'))),
  );
}

const HOW_TO_READ = [
  'Modern AI voices are often cleaner than real recordings, so a very high score is the AI-like signal, not a low one.',
  'A low score points to a poor recording (phone line, echo, noise), not to an AI voice.',
  'A green result does not prove the speaker is human. Good voice clones can sound natural.',
  'Professional studio recordings can also score very high. That is why “very clean” stays undecided.',
  'Longer, clearer speech (10+ seconds) gives more dependable results.',
];

/**
 * Render the verdict into `root`.
 * handlers: { onDeeper(), onPlay(startSeconds), onCopy() -> Promise }
 */
export function renderResult(root, { result, config, fileName, depth, handlers }) {
  const v = result.verdict;
  const showMeter = v.id !== 'cant-tell' && v.score != null;
  const parts = result.chunks.map((c, i) => {
    const value = result.depth === 'thorough' ? c.scores.utmos : c.scores.distill?.mos;
    const label = `${formatTime(c.start / SAMPLE_RATE)}–${formatTime(c.end / SAMPLE_RATE)}${value != null ? ` · ${value.toFixed(2)}` : ''}`;
    return h('button', { class: 'btn small ghost part', type: 'button', onClick: () => handlers.onPlay(c.start / SAMPLE_RATE), 'aria-label': `Play part ${i + 1}, ${label}` }, `▶ ${label}`);
  });

  const copyButton = h('button', { class: 'btn', type: 'button' }, 'Copy summary');
  copyButton.addEventListener('click', async () => {
    await handlers.onCopy();
    copyButton.textContent = 'Copied ✓';
    setTimeout(() => (copyButton.textContent = 'Copy summary'), 1800);
  });

  const node = h('article', { class: `result tone-${v.tone}`, tabindex: '-1', 'aria-label': 'Result' },
    h('div', { class: 'verdict' },
      h('div', { class: 'verdict-icon', 'aria-hidden': 'true' }, v.icon),
      h('div', {}, h('h2', {}, v.label), h('p', { class: 'headline' }, v.headline))),
    h('p', { class: 'summary' }, v.summary),
    showMeter ? meter(v) : null,
    v.reasons.length ? h('ul', { class: 'reasons' }, v.reasons.map((r) => h('li', {}, r))) : null,
    v.notes.length ? h('ul', { class: 'notes' }, v.notes.map((n) => h('li', {}, n))) : null,
    CONFIDENCE[v.confidence] ? h('p', { class: 'confidence' }, `${CONFIDENCE[v.confidence]} · ${v.tier === 'thorough' ? 'Thorough check (UTMOS)' : 'Quick check (Distill-MOS)'}`) : null,
    parts.length > 1 ? h('div', { class: 'parts', role: 'group', 'aria-label': 'Analysed parts' }, parts) : null,
    h('div', { class: 'result-actions' },
      depth === 'quick' && handlers.onDeeper ? h('button', { class: 'btn primary', type: 'button', onClick: handlers.onDeeper }, 'Double-check with the deeper model') : null,
      copyButton),
    h('details', {}, h('summary', {}, 'How was this decided?'), scoreTable(result, v.thresholds)),
    h('details', {}, h('summary', {}, 'How to read this result'), h('ul', {}, HOW_TO_READ.map((t) => h('li', {}, t)))),
    h('p', { class: 'caveat' }, config.caveat),
  );
  node.dataset.file = fileName;
  root.replaceChildren(node);
  node.focus({ preventScroll: false });
  return node;
}

export function summaryText({ result, fileName, depth }) {
  const v = result.verdict;
  const score = v.score != null ? ` – ${v.model} ${v.score.toFixed(2)}/5` : '';
  return `${v.icon} ${v.label}${score} (${depth === 'thorough' ? 'thorough' : 'quick'} check, ${fileName}). ${v.headline} This is an automatic estimate, not proof of who or what is speaking.`;
}
