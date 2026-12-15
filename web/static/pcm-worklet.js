/**
 * AudioWorkletProcessor: захватывает моно-аудио с нативной частотой микрофона,
 * передискретизирует в 16 000 Гц и отдаёт чанки PCM16 LE по 100 мс (1600 сэмплов).
 */
class Pcm16WorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSamples = 1600; // 100 мс @ 16 кГц
    this.buffer = new Int16Array(this.chunkSamples);
    this.offset = 0;
    this.ratio = sampleRate / this.targetRate;
    this.srcPos = 0;
    this.prevSample = 0;
    this.sumSq = 0;
  }

  _pushSample(val) {
    const clamped = val < -1 ? -1 : val > 1 ? 1 : val;
    this.sumSq += clamped * clamped;
    this.buffer[this.offset++] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    if (this.offset >= this.chunkSamples) {
      const rms = Math.sqrt(this.sumSq / this.chunkSamples);
      const out = this.buffer.slice();
      this.port.postMessage({ pcm: out.buffer, rms }, [out.buffer]);
      this.offset = 0;
      this.sumSq = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }
    const channel = input[0];

    if (Math.abs(this.ratio - 1) < 1e-6) {
      for (let i = 0; i < channel.length; i++) {
        this._pushSample(channel[i]);
      }
      return true;
    }

    // Потоковый даунсемплинг с линейной интерполяцией и сохранением дробной фазы
    let pos = this.srcPos;
    while (pos < channel.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx === 0 && pos < 1 && this.srcPos < 0 ? this.prevSample : channel[idx];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : channel[channel.length - 1];
      this._pushSample(s0 + (s1 - s0) * frac);
      pos += this.ratio;
    }
    this.prevSample = channel[channel.length - 1];
    this.srcPos = pos - channel.length;
    return true;
  }
}

registerProcessor("pcm16-worklet-processor", Pcm16WorkletProcessor);
