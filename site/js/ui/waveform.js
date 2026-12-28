import { SAMPLE_RATE } from '../audio/features.js';

/** Canvas waveform with highlighted analysed regions, a playhead and click-to-seek. */
export class Waveform {
  constructor(canvas, { onSeek } = {}) {
    this.canvas = canvas;
    this.onSeek = onSeek;
    this.peaks = null;
    this.duration = 0;
    this.regions = [];
    this.playhead = null;
    canvas.addEventListener('click', (e) => {
      if (!this.duration) return;
      const rect = canvas.getBoundingClientRect();
      this.onSeek?.(((e.clientX - rect.left) / rect.width) * this.duration);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  setAudio(wave) {
    this.duration = wave.length / SAMPLE_RATE;
    const buckets = 1200;
    const size = Math.max(1, Math.floor(wave.length / buckets));
    const peaks = new Float32Array(buckets);
    for (let b = 0; b < buckets; b++) {
      let max = 0;
      for (let i = b * size, end = Math.min(wave.length, i + size); i < end; i++) max = Math.max(max, Math.abs(wave[i]));
      peaks[b] = max;
    }
    const top = Math.max(0.05, ...peaks);
    this.peaks = peaks.map((p) => p / top);
    this.regions = [];
    this.playhead = null;
    this.draw();
  }

  /** regions: [{ start, end }] in samples. */
  setRegions(regions) {
    this.regions = regions;
    this.draw();
  }

  setPlayhead(seconds) {
    this.playhead = seconds;
    this.draw();
  }

  draw() {
    const { canvas, peaks } = this;
    if (!peaks) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    const style = getComputedStyle(canvas);
    const accent = style.getPropertyValue('--accent').trim() || '#4f46e5';
    const muted = style.getPropertyValue('--muted').trim() || '#888';
    ctx.clearRect(0, 0, w, h);

    const x = (sec) => (sec / this.duration) * w;
    for (const r of this.regions) {
      ctx.fillStyle = accent;
      ctx.globalAlpha = 0.16;
      ctx.fillRect(x(r.start / SAMPLE_RATE), 0, x((r.end - r.start) / SAMPLE_RATE), h);
    }
    ctx.globalAlpha = 1;

    const mid = h / 2;
    for (let px = 0; px < w; px++) {
      const p = peaks[Math.min(peaks.length - 1, Math.floor((px / w) * peaks.length))];
      const amp = Math.max(1, p * (h * 0.46));
      const t = (px / w) * this.duration * SAMPLE_RATE;
      const active = this.regions.length === 0 || this.regions.some((r) => t >= r.start && t <= r.end);
      ctx.fillStyle = active ? accent : muted;
      ctx.globalAlpha = active ? 0.9 : 0.45;
      ctx.fillRect(px, mid - amp, 1, amp * 2);
    }
    ctx.globalAlpha = 1;

    if (this.playhead != null) {
      ctx.fillStyle = style.color || '#000';
      ctx.fillRect(Math.round(x(this.playhead)), 0, Math.max(1, Math.round(dpr)), h);
    }
  }
}
