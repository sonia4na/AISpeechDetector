const MODEL_LABEL = { utmos: 'UTMOS', distill: 'Distill-MOS' };

const fill = (text, vars) => text.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? vars[k] : `{${k}}`));
const f1 = (x) => x.toFixed(1);
const f2 = (x) => x.toFixed(2);

const mean = (values) => values.reduce((s, v) => s + v, 0) / values.length;

/** Average per-chunk model outputs into one score set. Chunks may lack models that were not loaded. */
export function aggregate(chunkResults) {
  const pick = (get) => {
    const v = chunkResults.map(get).filter((x) => Number.isFinite(x));
    return v.length ? mean(v) : null;
  };
  return {
    distill: pick((c) => c.distill?.mos),
    utmos: pick((c) => c.utmos),
    sig: pick((c) => c.dnsmos?.sig),
    bak: pick((c) => c.dnsmos?.bak),
    ovr: pick((c) => c.dnsmos?.ovr),
  };
}

function band(score, t) {
  if (score < t.low) return 'low';
  if (score >= t.aiLike) return 'ai-like';
  if (score >= t.veryClean) return 'very-clean';
  return 'natural';
}

/**
 * Turn scores + signal features into a verdict. Pure function; all thresholds and copy come from `config`.
 * Rule order: can't tell (short / narrowband / noisy) -> mixed signals -> low -> ai-like -> very clean -> natural.
 */
export function decide(config, { scores, features, depth }) {
  const { reliability: rel, mixedSignals: mix } = config;
  const useThorough = depth === 'thorough' && scores.utmos != null;
  const tier = useThorough ? 'thorough' : 'quick';
  const t = config.thresholds[tier];
  const score = scores[t.metric];
  const model = MODEL_LABEL[t.metric];
  const reasons = [];
  const notes = [];
  const seconds = f1(features.voicedSeconds);

  const finish = (id, extra = {}) => ({
    id,
    ...config.verdicts[id],
    tier,
    metric: t.metric,
    model,
    score: score ?? null,
    thresholds: t,
    reasons,
    notes,
    ...extra,
  });

  if (features.voicedSeconds < rel.hardMinVoicedSeconds) {
    reasons.push(fill(config.reasons.veryShort, { seconds }));
    return finish('cant-tell', { confidence: 'none' });
  }
  if (features.hiMidDb < rel.narrowbandDb) {
    reasons.push(config.reasons.narrowband);
    return finish('cant-tell', { confidence: 'none' });
  }
  if (scores.bak != null && scores.bak < rel.noisyBak) {
    reasons.push(fill(config.reasons.noisy, { bak: f1(scores.bak) }));
    return finish('cant-tell', { confidence: 'none' });
  }

  if (features.voicedSeconds < rel.minVoicedSeconds) {
    notes.push(fill(config.reasons.tooShort, { seconds, min: rel.minVoicedSeconds }));
  }
  if (features.clippingPct >= rel.clippingPct) {
    notes.push(fill(config.reasons.clipping, { pct: f1(features.clippingPct) }));
  }

  if (scores.distill != null && scores.bak != null && scores.distill < mix.distillBelow && scores.bak >= mix.bakAtLeast) {
    reasons.push(fill(config.reasons.mixed, { distill: f2(scores.distill), bak: f1(scores.bak) }));
    return finish('mixed', { confidence: 'low' });
  }

  const id = band(score, t);
  const vars = { model, score: f2(score), threshold: f2(t.aiLike) };
  if (id === 'low') reasons.push(fill(config.reasons.low, vars));
  else if (id === 'ai-like') reasons.push(fill(config.reasons.aiLike, vars));
  else if (id === 'very-clean') reasons.push(fill(config.reasons.veryClean, vars));
  else reasons.push(fill(config.reasons.natural, vars));

  if (tier === 'quick') notes.push(config.reasons.quickConfidence);
  if (tier === 'thorough' && scores.distill != null) {
    const order = ['low', 'natural', 'very-clean', 'ai-like'];
    const quickId = band(scores.distill, config.thresholds.quick);
    if (Math.abs(order.indexOf(quickId) - order.indexOf(id)) >= 2) {
      notes.push(fill(config.reasons.disagree, { quick: config.verdicts[quickId].label, deep: config.verdicts[id].label }));
    }
  }

  let confidence = tier === 'thorough' ? 'moderate' : 'low';
  if (features.voicedSeconds < rel.minVoicedSeconds) confidence = 'low';
  return finish(id, { confidence });
}
