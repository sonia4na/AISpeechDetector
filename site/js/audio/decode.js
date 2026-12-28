import { SAMPLE_RATE } from './features.js';
import { resample, toMono } from './resample.js';

export const MAX_FILE_BYTES = 120 * 1024 * 1024;

export class DecodeError extends Error {}

function decodeWith(ctx, buffer) {
  // Older Safari only supports the callback form.
  return new Promise((resolve, reject) => {
    const p = ctx.decodeAudioData(buffer, resolve, reject);
    if (p && p.then) p.then(resolve, reject);
  });
}

/** Decode any browser-supported audio/video file into mono Float32 at 16 kHz. */
export async function decodeToMono16k(file) {
  if (file.size > MAX_FILE_BYTES) {
    throw new DecodeError(`This file is ${(file.size / 1048576).toFixed(0)} MB. Please use a file under ${MAX_FILE_BYTES / 1048576} MB.`);
  }
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) throw new DecodeError('This browser has no Web Audio support, so audio cannot be decoded.');
  let ctx;
  try {
    ctx = new Ctx({ sampleRate: SAMPLE_RATE });
  } catch {
    ctx = new Ctx();
  }
  try {
    const bytes = await file.arrayBuffer();
    let audio;
    try {
      audio = await decodeWith(ctx, bytes);
    } catch {
      const name = file.name ? ` "${file.name}"` : '';
      throw new DecodeError(`Your browser could not read${name}. Try a WAV, MP3, M4A, OGG or WebM file, or a video with an audio track.`);
    }
    if (!audio.length || !audio.numberOfChannels) throw new DecodeError('This file has no audio.');
    const channels = Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i));
    const mono = toMono(channels);
    return audio.sampleRate === SAMPLE_RATE ? mono : resample(mono, audio.sampleRate, SAMPLE_RATE);
  } finally {
    ctx.close?.();
  }
}
