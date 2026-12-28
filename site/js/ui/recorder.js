export const MAX_RECORD_SECONDS = 120;

/** Microphone recording. Browser processing (echo cancellation, noise suppression, gain) is switched off so the
 * quality models hear the raw voice. */
export class Recorder {
  constructor() {
    this.recorder = null;
    this.stream = null;
    this.chunks = [];
    this.timer = null;
  }

  static supported() {
    return !!(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
  }

  async start(onTick, onAutoStop) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    this.chunks = [];
    this.recorder = new MediaRecorder(this.stream);
    this.recorder.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.recorder.start(250);
    const t0 = Date.now();
    this.timer = setInterval(() => {
      const seconds = (Date.now() - t0) / 1000;
      onTick?.(seconds);
      if (seconds >= MAX_RECORD_SECONDS) onAutoStop?.();
    }, 250);
  }

  stop() {
    return new Promise((resolve) => {
      clearInterval(this.timer);
      const type = this.recorder.mimeType || 'audio/webm';
      this.recorder.onstop = () => {
        this.stream.getTracks().forEach((t) => t.stop());
        const ext = type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm';
        resolve(new File(this.chunks, `Recording.${ext}`, { type }));
      };
      this.recorder.stop();
    });
  }

  discard() {
    clearInterval(this.timer);
    try {
      this.recorder?.stop();
    } catch {
      // already stopped
    }
    this.stream?.getTracks().forEach((t) => t.stop());
  }
}
