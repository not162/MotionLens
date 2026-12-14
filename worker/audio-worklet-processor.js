// AudioWorkletProcessor MotionLens untuk penangkapan mikrofon latensi rendah (non-blocking audio thread).
class MotionLensCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.chunkSize = Math.max(256, Math.min(4096, Number(opts.chunkSize || 1024)));
    this.paused = false;
    this.buffer = new Float32Array(this.chunkSize);
    this.writeIndex = 0;

    this.port.onmessage = (evt) => {
      const msg = evt && evt.data ? evt.data : {};
      if (msg.type === 'SET_PAUSED') {
        this.paused = Boolean(msg.paused);
      } else if (msg.type === 'RESET') {
        this.writeIndex = 0;
        this.paused = false;
      }
    };
  }

  process(inputs) {
    if (this.paused) return true;
    const inputList = inputs && inputs[0];
    if (!inputList || inputList.length === 0) return true;
    const channel0 = inputList[0];
    if (!channel0 || channel0.length === 0) return true;

    for (let i = 0; i < channel0.length; i += 1) {
      this.buffer[this.writeIndex] = channel0[i];
      this.writeIndex += 1;
      if (this.writeIndex >= this.chunkSize) {
        const chunk = this.buffer.slice(0, this.chunkSize);
        let sq = 0;
        let pk = 0;
        for (let k = 0; k < chunk.length; k += 1) {
          const v = chunk[k];
          sq += v * v;
          if (Math.abs(v) > pk) pk = Math.abs(v);
        }
        const rms = Math.sqrt(sq / chunk.length);
        this.port.postMessage(
          {
            type: 'AUDIO_CHUNK',
            samples: chunk,
            rms,
            peak: pk,
            sampleRate: typeof sampleRate !== 'undefined' ? sampleRate : 48000,
            capturedAtMs: typeof currentTime !== 'undefined' ? currentTime * 1000 : Date.now(),
          },
          [chunk.buffer]
        );
        this.writeIndex = 0;
      }
    }
    return true;
  }
}

registerProcessor('motionlens-capture-processor', MotionLensCaptureProcessor);
