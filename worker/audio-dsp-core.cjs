// Inti DSP Audio Real-Time MotionLens (Browser + Web Worker + Node.js Shared Core)
// Mencakup: STFT, Filter Wiener, VAD, Normalisasi RMS/Peak, MFCC/Mel/F0/Centroid/ZCR,
// Profil SLR-34 & SLR-36 independen, Shannon/Conditional/Mutual Entropy, QC 9-Tahap, & Encoder WAV.
(function initMotionLensAudioCore(globalScope) {
  'use strict';

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  function roundDp(val, dp) {
    if (val === null || val === undefined || !Number.isFinite(val)) return null;
    const f = Math.pow(10, dp === undefined ? 4 : dp);
    return Math.round(val * f) / f;
  }

  // Konfigurasi dua profil pemrosesan independen tanpa mengasumsikan makna nama "SLR-34" / "SLR-36".
  const DEFAULT_SLR_PROFILES = {
    'SLR-36': {
      profileId: 'SLR-36',
      sampleRateHz: 16000,
      channels: 1,
      frameSize: 512,
      fftSize: 512,
      hopLength: 160,
      noiseReductionAlpha: 1.35,
      wienerFloor: 0.015,
      preEmphasis: 0.97,
      targetRmsDbfs: -20.0,
      minSnrPassDb: 10.0,
      maxEntropyLoad: 0.72,
      maxClippingRatio: 0.01,
      minSpeechRatio: 0.06,
      qcWeights: { w1: 0.30, w2: 0.25, w3: 0.25, w4: 0.20 },
    },
    'SLR-34': {
      profileId: 'SLR-34',
      sampleRateHz: 16000,
      channels: 1,
      frameSize: 400,
      fftSize: 512,
      hopLength: 128,
      noiseReductionAlpha: 1.10,
      wienerFloor: 0.022,
      preEmphasis: 0.95,
      targetRmsDbfs: -18.0,
      minSnrPassDb: 9.0,
      maxEntropyLoad: 0.74,
      maxClippingRatio: 0.015,
      minSpeechRatio: 0.06,
      qcWeights: { w1: 0.28, w2: 0.27, w3: 0.25, w4: 0.20 },
    },
  };

  function normalizeProfileConfig(profileInput, overrides) {
    const baseId =
      typeof profileInput === 'string'
        ? profileInput.toUpperCase() === 'SLR-34' || profileInput.toUpperCase() === 'SLR34'
          ? 'SLR-34'
          : 'SLR-36'
        : profileInput && (profileInput.profileId === 'SLR-34' || profileInput.profileId === 'SLR34')
          ? 'SLR-34'
          : 'SLR-36';
    const base = DEFAULT_SLR_PROFILES[baseId];
    const src = Object.assign({}, base, typeof profileInput === 'object' && profileInput ? profileInput : {}, overrides || {});
    let fft = Number(src.fftSize || base.fftSize);
    // Pastikan FFT pangkat dua (128..2048) untuk Radix-2 STFT
    const allowedFft = [128, 256, 512, 1024, 2048];
    if (!allowedFft.includes(fft)) {
      fft = allowedFft.reduce((best, cand) => (Math.abs(cand - fft) < Math.abs(best - fft) ? cand : best), 512);
    }
    const frameSize = Math.min(fft, Math.max(64, Math.round(Number(src.frameSize || fft))));
    const hopLength = Math.max(32, Math.min(frameSize, Math.round(Number(src.hopLength || Math.floor(frameSize / 2)))));
    const qw = src.qcWeights || base.qcWeights;
    const wSum = Number(qw.w1 || 0) + Number(qw.w2 || 0) + Number(qw.w3 || 0) + Number(qw.w4 || 0) || 1;
    return {
      profileId: baseId,
      sampleRateHz: clamp(Math.round(Number(src.sampleRateHz || 16000)), 8000, 48000),
      channels: clamp(Math.round(Number(src.channels || 1)), 1, 2),
      frameSize,
      fftSize: fft,
      hopLength,
      noiseReductionAlpha: clamp(Number(src.noiseReductionAlpha !== undefined ? src.noiseReductionAlpha : base.noiseReductionAlpha), 0.2, 3.0),
      wienerFloor: clamp(Number(src.wienerFloor !== undefined ? src.wienerFloor : base.wienerFloor), 0.002, 0.25),
      preEmphasis: clamp(Number(src.preEmphasis !== undefined ? src.preEmphasis : base.preEmphasis), 0.0, 0.99),
      targetRmsDbfs: clamp(Number(src.targetRmsDbfs !== undefined ? src.targetRmsDbfs : base.targetRmsDbfs), -36, -6),
      minSnrPassDb: clamp(Number(src.minSnrPassDb !== undefined ? src.minSnrPassDb : base.minSnrPassDb), 3, 35),
      maxEntropyLoad: clamp(Number(src.maxEntropyLoad !== undefined ? src.maxEntropyLoad : base.maxEntropyLoad), 0.2, 0.98),
      maxClippingRatio: clamp(Number(src.maxClippingRatio !== undefined ? src.maxClippingRatio : base.maxClippingRatio), 0.001, 0.2),
      minSpeechRatio: clamp(Number(src.minSpeechRatio !== undefined ? src.minSpeechRatio : base.minSpeechRatio), 0.01, 0.5),
      qcWeights: {
        w1: roundDp(Number(qw.w1 || 0) / wSum, 4),
        w2: roundDp(Number(qw.w2 || 0) / wSum, 4),
        w3: roundDp(Number(qw.w3 || 0) / wSum, 4),
        w4: roundDp(Number(qw.w4 || 0) / wSum, 4),
      },
    };
  }

  // Validasi biner header audio (WAV, FLAC, OGG, MP3, WebM) tanpa memercayai ekstensi file semata.
  function validateAudioBinaryHeader(byteInput, meta) {
    const m = meta || {};
    const bytes = byteInput instanceof Uint8Array ? byteInput : new Uint8Array(byteInput || []);
    const fileSize = Number(m.size !== undefined ? m.size : bytes.length);
    const fileName = String(m.name || '');
    const declaredMime = String(m.mimeType || '').toLowerCase();
    const extMatch = fileName.toLowerCase().match(/\.([a-z0-9]+)$/);
    const ext = extMatch ? extMatch[1] : '';

    if (fileSize <= 12 || bytes.length < 12) {
      return {
        valid: false,
        detectedFormat: 'unknown',
        reason: 'Ukuran file audio terlalu kecil atau kosong (tidak memiliki header audio valid).',
      };
    }
    if (fileSize > 50 * 1024 * 1024) {
      return {
        valid: false,
        detectedFormat: 'unknown',
        reason: 'Ukuran file melebihi batas 50 MB untuk pemrosesan client-side.',
      };
    }

    const ascii = (start, len) => {
      let s = '';
      for (let i = start; i < start + len && i < bytes.length; i += 1) s += String.fromCharCode(bytes[i]);
      return s;
    };

    let detectedFormat = null;
    let parsedHeader = { sampleRateHz: null, channels: null, bitDepth: null, durationSec: null };

    // 1. RIFF WAVE
    if (ascii(0, 4) === 'RIFF' && ascii(8, 4) === 'WAVE') {
      detectedFormat = 'wav';
      let pos = 12;
      let byteRate = 0;
      let dataBytes = 0;
      while (pos + 8 <= bytes.length) {
        const chunkId = ascii(pos, 4);
        const dv = new DataView(bytes.buffer, bytes.byteOffset + pos, Math.min(24, bytes.length - pos));
        const chunkSize = dv.getUint32(4, true);
        if (chunkId === 'fmt ' && pos + 24 <= bytes.length) {
          parsedHeader.channels = dv.getUint16(10, true);
          parsedHeader.sampleRateHz = dv.getUint32(12, true);
          byteRate = dv.getUint32(16, true);
          parsedHeader.bitDepth = dv.getUint16(22, true);
        } else if (chunkId === 'data') {
          dataBytes = chunkSize;
        }
        pos += 8 + chunkSize + (chunkSize % 2);
        if (chunkSize === 0) break;
      }
      if (!parsedHeader.sampleRateHz || !parsedHeader.channels) {
        return { valid: false, detectedFormat: 'wav', reason: 'Header chunk fmt WAV rusak atau tidak lengkap.' };
      }
      if (byteRate > 0 && dataBytes > 0) {
        parsedHeader.durationSec = roundDp(dataBytes / byteRate, 3);
      }
    } else if (ascii(0, 4) === 'fLaC') {
      detectedFormat = 'flac';
      if (bytes.length >= 26 && (bytes[4] & 0x7f) === 0) {
        const sr = (bytes[18] << 12) | (bytes[19] << 4) | (bytes[20] >> 4);
        const ch = ((bytes[20] >> 1) & 0x07) + 1;
        const bps = (((bytes[20] & 0x01) << 4) | (bytes[21] >> 4)) + 1;
        const hiSamples = bytes[21] & 0x0f;
        const loSamples = ((bytes[22] << 24) >>> 0) + (bytes[23] << 16) + (bytes[24] << 8) + bytes[25];
        const totalSamples = hiSamples * 4294967296 + loSamples;
        if (sr > 0) {
          parsedHeader.sampleRateHz = sr;
          parsedHeader.channels = ch;
          parsedHeader.bitDepth = bps;
          if (totalSamples > 0) parsedHeader.durationSec = roundDp(totalSamples / sr, 3);
        }
      }
    } else if (ascii(0, 4) === 'OggS') {
      detectedFormat = 'ogg';
      if (ascii(28, 8) === 'OpusHead' && bytes.length >= 44) {
        parsedHeader.channels = bytes[37];
        const dv = new DataView(bytes.buffer, bytes.byteOffset + 40, 4);
        parsedHeader.sampleRateHz = dv.getUint32(0, true) || 48000;
      } else if (ascii(29, 6) === 'vorbis' && bytes.length >= 44) {
        parsedHeader.channels = bytes[39];
        const dv = new DataView(bytes.buffer, bytes.byteOffset + 40, 4);
        parsedHeader.sampleRateHz = dv.getUint32(0, true);
      }
    } else if (bytes[0] === 0x1a && bytes[1] === 0x45 && bytes[2] === 0xdf && bytes[3] === 0xa3) {
      detectedFormat = 'webm';
    } else if (ascii(0, 3) === 'ID3' || (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0)) {
      detectedFormat = 'mp3';
    }

    if (!detectedFormat) {
      return {
        valid: false,
        detectedFormat: 'unknown',
        reason: `Signature biner file tidak cocok dengan format audio WAV/MP3/FLAC/OGG/WebM (ekstensi "${ext || '-'}" / MIME "${declaredMime || '-'}" ditolak).`,
      };
    }

    const supportedExts = new Set(['wav', 'mp3', 'flac', 'ogg', 'oga', 'opus', 'webm', 'mka']);
    if (ext && supportedExts.has(ext)) {
      const extAlias = ext === 'oga' || ext === 'opus' ? 'ogg' : ext === 'mka' ? 'webm' : ext;
      if (extAlias !== detectedFormat) {
        return {
          valid: false,
          detectedFormat,
          reason: `Ketidakcocokan ekstensi (.${ext}) dengan konten biner aktual (${detectedFormat.toUpperCase()}).`,
        };
      }
    }

    return {
      valid: true,
      detectedFormat,
      declaredMime: declaredMime || `audio/${detectedFormat}`,
      parsedHeader,
      reason: `Header biner ${detectedFormat.toUpperCase()} terverifikasi.`,
    };
  }

  // Decode WAV PCM 8/16/24/32-bit secara murni di JS agar bisa diproses tanpa AudioContext pada Node/Worker.
  function decodeWavBytes(byteInput) {
    const bytes = byteInput instanceof Uint8Array ? byteInput : new Uint8Array(byteInput || []);
    const headerCheck = validateAudioBinaryHeader(bytes, { name: 'audio.wav' });
    if (!headerCheck.valid || headerCheck.detectedFormat !== 'wav') {
      throw new Error(headerCheck.reason || 'Bukan file WAV valid.');
    }
    let pos = 12;
    let audioFormat = 1;
    let channels = 1;
    let sampleRate = 16000;
    let bitsPerSample = 16;
    let dataOffset = -1;
    let dataSize = 0;

    while (pos + 8 <= bytes.length) {
      const id = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
      const dv = new DataView(bytes.buffer, bytes.byteOffset + pos, Math.min(28, bytes.length - pos));
      const size = dv.getUint32(4, true);
      if (id === 'fmt ' && pos + 24 <= bytes.length) {
        audioFormat = dv.getUint16(8, true);
        channels = dv.getUint16(10, true);
        sampleRate = dv.getUint32(12, true);
        bitsPerSample = dv.getUint16(22, true);
      } else if (id === 'data') {
        dataOffset = pos + 8;
        dataSize = Math.min(size, bytes.length - dataOffset);
        break;
      }
      pos += 8 + size + (size % 2);
      if (size === 0) break;
    }

    if (dataOffset < 0 || dataSize <= 0) {
      throw new Error('Chunk data WAV kosong atau tidak ditemukan.');
    }
    if (audioFormat !== 1 && audioFormat !== 3) {
      throw new Error(`Format WAV terkompresi (code=${audioFormat}) memerlukan decoder browser AudioContext.`);
    }

    const bytesPerSample = Math.max(1, bitsPerSample >> 3);
    const totalFrames = Math.floor(dataSize / (bytesPerSample * channels));
    const mono = new Float32Array(totalFrames);
    const dv = new DataView(bytes.buffer, bytes.byteOffset + dataOffset, dataSize);

    for (let f = 0; f < totalFrames; f += 1) {
      let acc = 0;
      for (let c = 0; c < channels; c += 1) {
        const off = (f * channels + c) * bytesPerSample;
        let sample = 0;
        if (audioFormat === 3 && bitsPerSample === 32) {
          sample = dv.getFloat32(off, true);
        } else if (bitsPerSample === 16) {
          sample = dv.getInt16(off, true) / 32768.0;
        } else if (bitsPerSample === 24) {
          let v = bytes[dataOffset + off] | (bytes[dataOffset + off + 1] << 8) | (bytes[dataOffset + off + 2] << 16);
          if (v & 0x800000) v |= 0xff000000;
          sample = v / 8388608.0;
        } else if (bitsPerSample === 8) {
          sample = (bytes[dataOffset + off] - 128) / 128.0;
        } else if (bitsPerSample === 32) {
          sample = dv.getInt32(off, true) / 2147483648.0;
        }
        acc += sample;
      }
      mono[f] = clamp(acc / channels, -1, 1);
    }

    return {
      samples: mono,
      sampleRateHz: sampleRate,
      channels,
      bitDepth: bitsPerSample,
      durationSec: roundDp(totalFrames / sampleRate, 4),
    };
  }

  function resampleLinear(samples, srcRate, dstRate) {
    const arr = samples instanceof Float32Array ? samples : Float32Array.from(samples || []);
    if (!srcRate || !dstRate || srcRate === dstRate || arr.length === 0) {
      return new Float32Array(arr);
    }
    const ratio = srcRate / dstRate;
    const outLen = Math.max(1, Math.floor(arr.length / ratio));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i += 1) {
      const pos = i * ratio;
      const lo = Math.floor(pos);
      const hi = Math.min(arr.length - 1, lo + 1);
      const frac = pos - lo;
      out[i] = arr[lo] * (1 - frac) + arr[hi] * frac;
    }
    return out;
  }

  // Radix-2 Cooley-Tukey FFT/IFFT in-place pada array real & imag berukuran pangkat dua.
  function fftRadix2(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i += 1) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
        tmp = im[i]; im[i] = im[j]; im[j] = tmp;
      }
    }
    const sign = inverse ? 1 : -1;
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (sign * 2 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wRe = 1;
        let wIm = 0;
        const half = len >> 1;
        for (let j = 0; j < half; j += 1) {
          const uRe = re[i + j];
          const uIm = im[i + j];
          const idx2 = i + j + half;
          const vRe = re[idx2] * wRe - im[idx2] * wIm;
          const vIm = re[idx2] * wIm + im[idx2] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[idx2] = uRe - vRe;
          im[idx2] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
    if (inverse) {
      for (let i = 0; i < n; i += 1) {
        re[i] /= n;
        im[i] /= n;
      }
    }
  }

  function buildHannWindow(frameSize) {
    const win = new Float32Array(frameSize);
    if (frameSize <= 1) {
      if (frameSize === 1) win[0] = 1;
      return win;
    }
    for (let i = 0; i < frameSize; i += 1) {
      win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (frameSize - 1)));
    }
    return win;
  }

  // Tahap 2: VAD + STFT X(m,k) + Estimasi Noise Spektral + Filter Wiener H(k) = P_s(k)/(P_s(k)+P_n(k))
  function runStftWienerDenoise(samplesIn, profileIn) {
    const t0 = Date.now();
    const profile = normalizeProfileConfig(profileIn);
    const input = samplesIn instanceof Float32Array ? samplesIn : Float32Array.from(samplesIn || []);
    const n = input.length;
    if (n < 32) {
      return {
        denoisedSamples: new Float32Array(input),
        snrBeforeDb: null,
        snrAfterDb: null,
        snrGainDb: null,
        noiseFloorRms: null,
        speechRatio: 0,
        vadActiveFrames: 0,
        totalFrames: 0,
        noiseSpectrumBins: [],
        latencyVadMs: 0,
        latencyDenoiseMs: 0,
      };
    }

    const frameSize = Math.min(n, profile.frameSize);
    const fftSize = Math.max(frameSize, profile.fftSize);
    const hop = Math.min(frameSize, profile.hopLength);
    const halfBins = (fftSize >> 1) + 1;
    const win = buildHannWindow(frameSize);

    // 1. Hitung energi per frame untuk VAD & pemilihan frame bising (lowest quantile)
    const tVadStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const frameStarts = [];
    for (let pos = 0; pos + frameSize <= n; pos += hop) frameStarts.push(pos);
    if (frameStarts.length === 0) frameStarts.push(0);
    else if (frameStarts[frameStarts.length - 1] + frameSize < n) frameStarts.push(Math.max(0, n - frameSize));

    const frameRms = new Float32Array(frameStarts.length);
    for (let m = 0; m < frameStarts.length; m += 1) {
      const start = frameStarts[m];
      const len = Math.min(frameSize, n - start);
      let sq = 0;
      for (let i = 0; i < len; i += 1) {
        const s = input[start + i];
        sq += s * s;
      }
      frameRms[m] = Math.sqrt(sq / Math.max(1, len));
    }

    const sortedRms = Array.from(frameRms).sort((a, b) => a - b);
    const noiseQuantIdx = Math.min(sortedRms.length - 1, Math.max(0, Math.floor(sortedRms.length * 0.2)));
    const p90Idx = Math.min(sortedRms.length - 1, Math.floor(sortedRms.length * 0.9));
    const estNoiseRms = Math.max(1e-5, sortedRms[noiseQuantIdx]);
    const peakFrameRms = Math.max(estNoiseRms * 1.1, sortedRms[p90Idx]);
    const vadThresh = estNoiseRms + 0.16 * (peakFrameRms - estNoiseRms);

    const isSpeechFrame = new Uint8Array(frameStarts.length);
    let speechCount = 0;
    for (let m = 0; m < frameStarts.length; m += 1) {
      if (frameRms[m] >= Math.max(0.004, vadThresh)) {
        isSpeechFrame[m] = 1;
        speechCount += 1;
      }
    }
    const latencyVadMs = Math.max(0.05, (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tVadStart);

    // 2. Hitung STFT seluruh frame -> estimasi P_n(k) dari frame tenang
    const tDenoiseStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const stftRe = [];
    const stftIm = [];
    const framePowers = [];

    for (let m = 0; m < frameStarts.length; m += 1) {
      const start = frameStarts[m];
      const re = new Float32Array(fftSize);
      const im = new Float32Array(fftSize);
      const len = Math.min(frameSize, n - start);
      for (let i = 0; i < len; i += 1) {
        re[i] = input[start + i] * win[i];
      }
      fftRadix2(re, im, false);
      const pwr = new Float32Array(halfBins);
      for (let k = 0; k < halfBins; k += 1) {
        pwr[k] = re[k] * re[k] + im[k] * im[k];
      }
      stftRe.push(re);
      stftIm.push(im);
      framePowers.push({ idx: m, rms: frameRms[m], pwr });
    }

    const noiseFrames = framePowers.filter((fp) => isSpeechFrame[fp.idx] === 0);
    const noiseSource = noiseFrames.length >= 2
      ? noiseFrames
      : [...framePowers].sort((a, b) => a.rms - b.rms).slice(0, Math.max(1, Math.ceil(framePowers.length * 0.25)));

    const noisePn = new Float32Array(halfBins);
    for (let nfIdx = 0; nfIdx < noiseSource.length; nfIdx += 1) {
      const pwr = noiseSource[nfIdx].pwr;
      for (let k = 0; k < halfBins; k += 1) noisePn[k] += pwr[k];
    }
    for (let k = 0; k < halfBins; k += 1) {
      noisePn[k] = Math.max(1e-10, noisePn[k] / Math.max(1, noiseSource.length));
    }

    // 3. Terapkan Filter Wiener Decision-Directed H(k) = P_s(k) / (P_s(k) + P_n(k)) dan Overlap-Add
    const output = new Float32Array(n);
    const normAccum = new Float32Array(n);
    const alpha = profile.noiseReductionAlpha;
    const minGain = profile.wienerFloor;
    const prevCleanPwr = new Float32Array(halfBins);
    const ddSmooth = 0.68;

    for (let m = 0; m < frameStarts.length; m += 1) {
      const re = stftRe[m];
      const im = stftIm[m];
      const pwr = framePowers[m].pwr;
      const frameScale = isSpeechFrame[m] ? 1.0 : clamp(alpha, 1.0, 2.2);
      for (let k = 0; k < halfBins; k += 1) {
        const py = pwr[k];
        const pn = noisePn[k] * frameScale;
        const postSnr = py / (pn + 1e-10);
        const instPs = Math.max(0, py - pn);
        const priorSnr = ddSmooth * (prevCleanPwr[k] / (pn + 1e-10)) + (1 - ddSmooth) * Math.max(0, postSnr - 1);
        const h = clamp(priorSnr / (priorSnr + 1.0), minGain, 1.0);
        prevCleanPwr[k] = py * h * h;
        const psUse = Math.max(instPs, py * h * h);
        const finalH = clamp(psUse / (psUse + pn + 1e-10), minGain, 1.0);
        re[k] *= finalH;
        im[k] *= finalH;
        if (k > 0 && k < halfBins - 1) {
          const mirrorK = fftSize - k;
          re[mirrorK] *= finalH;
          im[mirrorK] *= finalH;
        }
      }
      fftRadix2(re, im, true);
      const start = frameStarts[m];
      const len = Math.min(frameSize, n - start);
      for (let i = 0; i < len; i += 1) {
        output[start + i] += re[i] * win[i];
        normAccum[start + i] += win[i] * win[i];
      }
    }

    for (let i = 0; i < n; i += 1) {
      if (normAccum[i] > 1e-6) {
        output[i] = clamp(output[i] / normAccum[i], -1, 1);
      } else {
        output[i] = input[i];
      }
    }

    // 4. Ukur SNR aktual sebelum dan sesudah dari energi sinyal aktif vs frame tenang
    let speechSqBefore = 0;
    let speechN = 0;
    let quietSqBefore = 0;
    let speechSqAfter = 0;
    let quietSqAfter = 0;
    let quietN = 0;

    for (let m = 0; m < frameStarts.length; m += 1) {
      const start = frameStarts[m];
      const len = Math.min(frameSize, n - start);
      let sBef = 0;
      let sAft = 0;
      for (let i = 0; i < len; i += 1) {
        const vb = input[start + i];
        const va = output[start + i];
        sBef += vb * vb;
        sAft += va * va;
      }
      if (isSpeechFrame[m]) {
        speechSqBefore += sBef / len;
        speechSqAfter += sAft / len;
        speechN += 1;
      } else {
        quietSqBefore += sBef / len;
        quietSqAfter += sAft / len;
        quietN += 1;
      }
    }

    const activePwrBefore = speechN > 0 ? speechSqBefore / speechN : estNoiseRms * estNoiseRms;
    const noisePwrBefore = quietN > 0 ? Math.max(1e-10, quietSqBefore / quietN) : Math.max(1e-10, estNoiseRms * estNoiseRms);
    const activePwrAfter = speechN > 0 ? speechSqAfter / speechN : activePwrBefore;
    const noisePwrAfter = quietN > 0 ? Math.max(1e-10, quietSqAfter / quietN) : Math.max(1e-10, noisePwrBefore * 0.35);

    const snrBeforeDb = roundDp(clamp(10 * Math.log10(Math.max(1e-10, activePwrBefore - noisePwrBefore * 0.5) / noisePwrBefore), -10, 50), 2);
    const snrAfterDb = roundDp(clamp(10 * Math.log10(Math.max(1e-10, activePwrAfter - noisePwrAfter * 0.4) / noisePwrAfter), -5, 55), 2);
    const latencyDenoiseMs = Math.max(0.1, (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tDenoiseStart);

    // Ringkas 4 pita energi noise untuk monitoring entropi
    const binQuart = Math.max(1, Math.floor(halfBins / 4));
    const noiseBands = [0, 0, 0, 0];
    for (let k = 0; k < halfBins; k += 1) {
      const bi = Math.min(3, Math.floor(k / binQuart));
      noiseBands[bi] += noisePn[k];
    }

    return {
      denoisedSamples: output,
      snrBeforeDb,
      snrAfterDb,
      snrGainDb: roundDp(snrAfterDb - snrBeforeDb, 2),
      noiseFloorRms: roundDp(Math.sqrt(noisePwrBefore), 6),
      speechRatio: roundDp(speechCount / Math.max(1, frameStarts.length), 4),
      vadActiveFrames: speechCount,
      totalFrames: frameStarts.length,
      noiseSpectrumBins: noiseBands.map((v) => roundDp(v, 7)),
      stftMeta: { frameSize, fftSize, hopLength: hop, wienerAlpha: alpha },
      latencyVadMs: roundDp(latencyVadMs, 3),
      latencyDenoiseMs: roundDp(latencyDenoiseMs, 3),
      wallElapsedMs: Date.now() - t0,
    };
  }

  // Tahap 3: Clean Normalization (DC removal, trim silence, RMS norm, anti-clipping; raw audio tak pernah diubah)
  function runCleanNormalization(samplesIn, sampleRateHz, profileIn) {
    const profile = normalizeProfileConfig(profileIn);
    const sr = Number(sampleRateHz || profile.sampleRateHz || 16000);
    const raw = samplesIn instanceof Float32Array ? samplesIn : Float32Array.from(samplesIn || []);
    const n = raw.length;
    if (n === 0) {
      return {
        cleanSamples: new Float32Array(0),
        dcOffset: 0,
        rmsBefore: 0,
        rmsAfter: 0,
        dbfsBefore: -96,
        dbfsAfter: -96,
        appliedGainDb: 0,
        peakBefore: 0,
        peakAfter: 0,
        clippedSamplesBefore: 0,
        clippingRatio: 0,
        trimmedStartMs: 0,
        trimmedEndMs: 0,
      };
    }

    let mean = 0;
    let pkBefore = 0;
    let clippedCount = 0;
    for (let i = 0; i < n; i += 1) {
      mean += raw[i];
      const absV = Math.abs(raw[i]);
      if (absV > pkBefore) pkBefore = absV;
      if (absV >= 0.99) clippedCount += 1;
    }
    mean /= n;

    // 1. DC Offset Removal + Pre-Emphasis opsional
    const dcClean = new Float32Array(n);
    let sqBefore = 0;
    let prev = 0;
    for (let i = 0; i < n; i += 1) {
      const c = raw[i] - mean;
      sqBefore += c * c;
      dcClean[i] = i === 0 ? c : c - 0.15 * profile.preEmphasis * prev;
      prev = c;
    }
    const rmsBefore = Math.sqrt(sqBefore / n);

    // 2. Silence trimming dengan padding 60ms agar onset/offset fonem tidak terpotong
    const trimThresh = Math.max(0.003, rmsBefore * 0.08);
    const padSamples = Math.round(sr * 0.06);
    let startIdx = 0;
    while (startIdx < n && Math.abs(dcClean[startIdx]) < trimThresh) startIdx += 1;
    let endIdx = n - 1;
    while (endIdx > startIdx && Math.abs(dcClean[endIdx]) < trimThresh) endIdx -= 1;

    if (startIdx >= endIdx) {
      startIdx = 0;
      endIdx = n - 1;
    } else {
      startIdx = Math.max(0, startIdx - padSamples);
      endIdx = Math.min(n - 1, endIdx + padSamples);
    }

    const trimmedLen = Math.max(1, endIdx - startIdx + 1);
    const trimmed = dcClean.slice(startIdx, endIdx + 1);
    let sqTrim = 0;
    for (let i = 0; i < trimmedLen; i += 1) sqTrim += trimmed[i] * trimmed[i];
    const rmsTrim = Math.sqrt(sqTrim / trimmedLen);

    // 3. Normalisasi RMS ke targetRmsDbfs (mis. -20 dBFS = 0.10 RMS) dengan soft-knee peak limiter per sampel
    const targetRms = Math.pow(10, profile.targetRmsDbfs / 20.0);
    const appliedGain = rmsTrim > 1e-5 ? clamp(targetRms / rmsTrim, 0.25, 12.0) : 1.0;

    const cleanSamples = new Float32Array(trimmedLen);
    let sqAfter = 0;
    let pkAfter = 0;
    for (let i = 0; i < trimmedLen; i += 1) {
      let s = trimmed[i] * appliedGain;
      if (Math.abs(s) > 0.92) {
        const sign = s >= 0 ? 1 : -1;
        s = sign * (0.92 + 0.065 * Math.tanh((Math.abs(s) - 0.92) / 0.065));
      }
      cleanSamples[i] = clamp(s, -0.985, 0.985);
      sqAfter += cleanSamples[i] * cleanSamples[i];
      if (Math.abs(cleanSamples[i]) > pkAfter) pkAfter = Math.abs(cleanSamples[i]);
    }
    const rmsAfter = Math.sqrt(sqAfter / trimmedLen);

    return {
      cleanSamples,
      dcOffset: roundDp(mean, 6),
      rmsBefore: roundDp(rmsBefore, 5),
      rmsAfter: roundDp(rmsAfter, 5),
      dbfsBefore: roundDp(20 * Math.log10(Math.max(1e-6, rmsBefore)), 2),
      dbfsAfter: roundDp(20 * Math.log10(Math.max(1e-6, rmsAfter)), 2),
      appliedGainDb: roundDp(20 * Math.log10(Math.max(1e-5, appliedGain)), 2),
      peakBefore: roundDp(pkBefore, 5),
      peakAfter: roundDp(pkAfter, 5),
      clippedSamplesBefore: clippedCount,
      clippingRatio: roundDp(clippedCount / n, 5),
      trimmedStartMs: roundDp((startIdx / sr) * 1000, 1),
      trimmedEndMs: roundDp(((n - 1 - endIdx) / sr) * 1000, 1),
      channelsOut: profile.channels,
    };
  }

  // Ekstraksi fitur spektral nyata (MFCC-13, Mel band, F0 autokorelasi, Spectral Centroid, ZCR)
  function extractAcousticFeatures(samplesIn, sampleRateHz, profileIn) {
    const samples = samplesIn instanceof Float32Array ? samplesIn : Float32Array.from(samplesIn || []);
    const sr = Number(sampleRateHz || 16000);
    const n = samples.length;
    if (n < 64) {
      return {
        mfccMean: new Array(13).fill(0),
        melBandMeanDb: [],
        pitchF0Hz: null,
        spectralCentroidHz: null,
        zcr: 0,
        speakingRateSyllablesPerSec: null,
        prosodyRangeHz: null,
        voicedRatio: 0,
      };
    }

    const profile = normalizeProfileConfig(profileIn);
    const fftSize = Math.min(1024, profile.fftSize);
    const halfBins = (fftSize >> 1) + 1;
    const hop = Math.max(64, profile.hopLength);
    const win = buildHannWindow(fftSize);

    // Filterbank Mel 20 pita (100 Hz - min(7600, sr/2))
    const numMel = 20;
    const hzToMel = (f) => 2595 * Math.log10(1 + f / 700);
    const melToHz = (m) => 700 * (Math.pow(10, m / 2595) - 1);
    const fMin = 80;
    const fMax = Math.min(7600, sr * 0.48);
    const mMin = hzToMel(fMin);
    const mMax = hzToMel(fMax);
    const melPts = [];
    for (let i = 0; i <= numMel + 1; i += 1) {
      melPts.push(melToHz(mMin + ((mMax - mMin) * i) / (numMel + 1)));
    }
    const melBins = melPts.map((hz) => clamp(Math.floor(((fftSize + 1) * hz) / sr), 0, halfBins - 1));

    const mfccSum = new Float64Array(13);
    const melSumDb = new Float64Array(numMel);
    let centroidSum = 0;
    let totalFrames = 0;
    const f0List = [];
    const frameEnergies = [];

    for (let pos = 0; pos + fftSize <= n; pos += hop) {
      const re = new Float32Array(fftSize);
      const im = new Float32Array(fftSize);
      let e = 0;
      for (let i = 0; i < fftSize; i += 1) {
        const v = samples[pos + i];
        e += v * v;
        re[i] = v * win[i];
      }
      e /= fftSize;
      frameEnergies.push(e);

      fftRadix2(re, im, false);
      let magSum = 0;
      let weightedFreq = 0;
      const pwr = new Float32Array(halfBins);
      for (let k = 0; k < halfBins; k += 1) {
        const p = re[k] * re[k] + im[k] * im[k];
        pwr[k] = p;
        const mag = Math.sqrt(p);
        const freq = (k * sr) / fftSize;
        weightedFreq += freq * mag;
        magSum += mag;
      }
      if (magSum > 1e-8) centroidSum += weightedFreq / magSum;

      // Mel energies + Log + DCT-II (13 MFCC)
      const logMel = new Float64Array(numMel);
      for (let m = 0; m < numMel; m += 1) {
        const left = melBins[m];
        const center = Math.max(left + 1, melBins[m + 1]);
        const right = Math.max(center + 1, melBins[m + 2]);
        let melE = 0;
        for (let k = left; k <= right && k < halfBins; k += 1) {
          const w = k < center ? (k - left) / (center - left) : (right - k) / Math.max(1, right - center);
          melE += pwr[k] * Math.max(0, w);
        }
        const lm = Math.log(Math.max(1e-9, melE));
        logMel[m] = lm;
        melSumDb[m] += 10 * Math.log10(Math.max(1e-9, melE));
      }
      for (let c = 0; c < 13; c += 1) {
        let sumC = 0;
        for (let m = 0; m < numMel; m += 1) {
          sumC += logMel[m] * Math.cos((Math.PI * c * (m + 0.5)) / numMel);
        }
        mfccSum[c] += sumC;
      }

      // Estimasi F0 via autokorelasi pada frame bersuara (70-380 Hz)
      if (e > 0.00025) {
        const lagMin = Math.max(8, Math.floor(sr / 380));
        const lagMax = Math.min(fftSize - 1, Math.floor(sr / 70));
        let bestLag = -1;
        let bestCorr = 0;
        let zeroLag = 0;
        for (let i = 0; i < fftSize; i += 1) zeroLag += samples[pos + i] * samples[pos + i];
        if (zeroLag > 1e-6) {
          for (let lag = lagMin; lag <= lagMax; lag += 1) {
            let ac = 0;
            for (let i = 0; i + lag < fftSize; i += 1) ac += samples[pos + i] * samples[pos + i + lag];
            const normAc = ac / zeroLag;
            if (normAc > bestCorr) {
              bestCorr = normAc;
              bestLag = lag;
            }
          }
          if (bestCorr > 0.42 && bestLag > 0) {
            f0List.push(sr / bestLag);
          }
        }
      }
      totalFrames += 1;
    }

    let crossings = 0;
    for (let i = 1; i < n; i += 1) {
      if ((samples[i - 1] >= 0 && samples[i] < 0) || (samples[i - 1] < 0 && samples[i] >= 0)) crossings += 1;
    }

    // Hitung speaking rate dari puncak selubung energi (suku kata ~ puncak energi berjarak >= 120ms)
    const meanE = frameEnergies.reduce((a, b) => a + b, 0) / Math.max(1, frameEnergies.length);
    const minPeakGapFrames = Math.max(2, Math.round((0.12 * sr) / hop));
    let syllablePeaks = 0;
    let lastPeak = -minPeakGapFrames;
    for (let i = 1; i < frameEnergies.length - 1; i += 1) {
      if (
        frameEnergies[i] > Math.max(0.0002, meanE * 0.65) &&
        frameEnergies[i] > frameEnergies[i - 1] &&
        frameEnergies[i] >= frameEnergies[i + 1] &&
        i - lastPeak >= minPeakGapFrames
      ) {
        syllablePeaks += 1;
        lastPeak = i;
      }
    }
    const durSec = n / sr;

    let medianF0 = null;
    let f0Range = null;
    if (f0List.length > 0) {
      const sortedF0 = f0List.slice().sort((a, b) => a - b);
      medianF0 = roundDp(sortedF0[Math.floor(sortedF0.length / 2)], 1);
      f0Range = roundDp(sortedF0[sortedF0.length - 1] - sortedF0[0], 1);
    }

    const mfccMean = [];
    for (let c = 0; c < 13; c += 1) {
      mfccMean.push(roundDp(mfccSum[c] / Math.max(1, totalFrames), 4));
    }
    const melBandMeanDb = [];
    for (let m = 0; m < numMel; m += 1) {
      melBandMeanDb.push(roundDp(melSumDb[m] / Math.max(1, totalFrames), 2));
    }

    return {
      mfccMean,
      melBandMeanDb,
      pitchF0Hz: medianF0,
      prosodyRangeHz: f0Range,
      f0Contour: f0List.map((v) => roundDp(v, 2)),
      frameEnergies: frameEnergies.slice(0, 240).map((v) => roundDp(v, 6)),
      spectralCentroidHz: totalFrames > 0 ? roundDp(centroidSum / totalFrames, 1) : null,
      zcr: roundDp(crossings / Math.max(1, n), 5),
      speakingRateSyllablesPerSec: durSec > 0.25 && syllablePeaks > 0 ? roundDp(syllablePeaks / durSec, 2) : null,
      voicedRatio: roundDp(f0List.length / Math.max(1, totalFrames), 4),
    };
  }

  // Tahap 7 Entropy Informasi & Monitoring Beban Komputasi (terpisah secara ketat)
  function computeEntropyAndLoad(opts) {
    const o = opts || {};
    const noiseBins = Array.isArray(o.noiseSpectrumBins) && o.noiseSpectrumBins.length >= 2
      ? o.noiseSpectrumBins
      : [0.25, 0.25, 0.25, 0.25];
    const phonemes = Array.isArray(o.phonemeTokens) ? o.phonemeTokens : [];
    const bufferFillRatio = clamp(Number(o.bufferUtilizationRatio !== undefined ? o.bufferUtilizationRatio : 0.2), 0, 1);
    const annotationConf = clamp(Number(o.annotationConfidence !== undefined ? o.annotationConfidence : 0.75), 0.05, 0.99);
    const speechRatio = clamp(Number(o.speechRatio !== undefined ? o.speechRatio : 0.5), 0.01, 0.99);

    function shannonNormalized(dist) {
      const sum = dist.reduce((a, b) => a + Math.max(0, Number(b) || 0), 0);
      if (sum <= 0 || dist.length < 2) return { bits: 0, norm: 0 };
      let h = 0;
      for (let i = 0; i < dist.length; i += 1) {
        const p = Math.max(0, Number(dist[i]) || 0) / sum;
        if (p > 1e-9) h += -p * Math.log2(p);
      }
      return { bits: roundDp(h, 5), norm: roundDp(clamp(h / Math.log2(dist.length), 0, 1), 5) };
    }

    const noiseEnt = shannonNormalized(noiseBins);

    let phEnt = { bits: 0, norm: 0.35 };
    if (phonemes.length >= 2) {
      const freqMap = Object.create(null);
      for (let i = 0; i < phonemes.length; i += 1) {
        const k = phonemes[i];
        freqMap[k] = (freqMap[k] || 0) + 1;
      }
      const counts = Object.values(freqMap);
      phEnt = counts.length >= 2 ? shannonNormalized(counts) : { bits: 0, norm: 0 };
    }

    // Ketidakpastian anotasi H_annotation = H_binary(annotationConf)
    const hAnnotRaw = -(annotationConf * Math.log2(annotationConf) + (1 - annotationConf) * Math.log2(1 - annotationConf));
    const hAnnotNorm = roundDp(clamp(hAnnotRaw, 0, 1), 5);

    // Entropi utilitas buffer biner
    const pBuf = clamp(bufferFillRatio, 0.01, 0.99);
    const hBufNorm = roundDp(clamp(-(pBuf * Math.log2(pBuf) + (1 - pBuf) * Math.log2(1 - pBuf)), 0, 1), 5);

    // Joint distribution 2x2 sederhana antara (energi rendah/tinggi) vs (diam/bicara) untuk H(Y|X) & I(X;Y)
    const pSpeech = speechRatio;
    const pSil = 1 - speechRatio;
    const pHighGivenSpeech = clamp(0.82 - noiseEnt.norm * 0.25, 0.5, 0.95);
    const pHighGivenSil = clamp(noiseEnt.norm * 0.35, 0.04, 0.45);
    const joint = [
      pSpeech * pHighGivenSpeech,
      pSpeech * (1 - pHighGivenSpeech),
      pSil * pHighGivenSil,
      pSil * (1 - pHighGivenSil),
    ];
    const px = [joint[0] + joint[2], joint[1] + joint[3]];
    const py = [pSpeech, pSil];

    let hY = 0;
    for (let i = 0; i < 2; i += 1) if (py[i] > 1e-9) hY += -py[i] * Math.log2(py[i]);
    let hYgivenX = 0;
    const matrix = [
      [joint[0], joint[2]],
      [joint[1], joint[3]],
    ];
    for (let xi = 0; xi < 2; xi += 1) {
      if (px[xi] <= 1e-9) continue;
      for (let yi = 0; yi < 2; yi += 1) {
        const pxy = matrix[xi][yi];
        if (pxy > 1e-9) hYgivenX += -pxy * Math.log2(pxy / px[xi]);
      }
    }
    const mutualInfo = Math.max(0, hY - hYgivenX);

    const w = o.weights || { alpha: 0.35, beta: 0.25, gamma: 0.25, delta: 0.15 };
    const wSum = Number(w.alpha || 0) + Number(w.beta || 0) + Number(w.gamma || 0) + Number(w.delta || 0) || 1;
    const a = Number(w.alpha || 0) / wSum;
    const b = Number(w.beta || 0) / wSum;
    const g = Number(w.gamma || 0) / wSum;
    const d = Number(w.delta || 0) / wSum;

    const eLoad = clamp(a * noiseEnt.norm + b * hAnnotNorm + g * phEnt.norm + d * hBufNorm, 0, 1);

    const memBytes =
      typeof performance !== 'undefined' && performance.memory && Number.isFinite(performance.memory.usedJSHeapSize)
        ? performance.memory.usedJSHeapSize
        : typeof process !== 'undefined' && process.memoryUsage
          ? process.memoryUsage().heapUsed
          : null;

    return {
      informationEntropy: {
        shannonEntropyBits: noiseEnt.bits,
        shannonNoiseEntropyNorm: noiseEnt.norm,
        conditionalEntropyBits: roundDp(hYgivenX, 5),
        mutualInformationBits: roundDp(mutualInfo, 5),
        phonemeDistributionEntropyNorm: phEnt.norm,
        annotationUncertaintyNorm: hAnnotNorm,
        bufferUtilizationEntropyNorm: hBufNorm,
        entropyLoadIndex: roundDp(eLoad, 5),
        weightsNormalized: { alpha: roundDp(a, 3), beta: roundDp(b, 3), gamma: roundDp(g, 3), delta: roundDp(d, 3) },
        formula: 'E_load = alpha*H_noise + beta*H_annotation + gamma*H_distribution + delta*H_buffer',
      },
      computationalWorkload: {
        audioBufferUtilizationPct: roundDp(bufferFillRatio * 100, 1),
        processingQueueDepth: Number(o.queueDepth || 0),
        workerLatencyMs: o.workerLatencyMs !== undefined ? roundDp(o.workerLatencyMs, 3) : null,
        rtf: o.rtf !== undefined ? roundDp(o.rtf, 4) : null,
        memoryUsedMb: memBytes !== null ? roundDp(memBytes / (1024 * 1024), 2) : null,
        cpuEstimatedPct: o.cpuEstimatedPct !== undefined ? roundDp(o.cpuEstimatedPct, 1) : null,
        gpuStatus: o.gpuStatus || 'N/A',
      },
    };
  }

  // Grapheme-to-Phoneme (G2P) & Word Timestamps untuk Bahasa Indonesia & Nusantara
  function buildIndonesianG2pAndTimestamps(transcript, durationSec, speechStartSec, speechEndSec) {
    const clean = String(transcript || '').trim();
    if (!clean) {
      return { words: [], phonemes: [], hasTranscript: false };
    }
    const rawWords = clean.split(/\s+/).filter(Boolean);
    const sStart = Math.max(0, Number(speechStartSec || 0));
    const sEnd = Math.max(sStart + 0.1, Number(speechEndSec || durationSec || rawWords.length * 0.35));
    const activeDur = Math.max(0.1, sEnd - sStart);
    const totalChars = rawWords.reduce((acc, w) => acc + Math.max(1, w.length), 0) || 1;

    let cursor = sStart;
    const words = [];
    const allPhonemes = [];

    for (let i = 0; i < rawWords.length; i += 1) {
      const w = rawWords[i];
      const share = Math.max(1, w.length) / totalChars;
      const wDur = activeDur * share;
      const startSec = roundDp(cursor, 3);
      const endSec = roundDp(cursor + wDur, 3);
      cursor += wDur;

      // Pemetaan fonem sederhana aturan ortografi Indonesia/Sunda/Jawa (ng, ny, kh, sy, eu, ai, au, dst.)
      const lower = w.toLowerCase().replace(/[^a-z]/g, '');
      const ph = [];
      for (let j = 0; j < lower.length; j += 1) {
        const two = lower.slice(j, j + 2);
        if (two === 'ng' || two === 'ny' || two === 'kh' || two === 'sy' || two === 'eu') {
          ph.push(two);
          j += 1;
        } else {
          ph.push(lower[j]);
        }
      }
      allPhonemes.push.apply(allPhonemes, ph);
      words.push({ word: w, startSec, endSec, phonemes: ph });
    }

    return { words, phonemes: allPhonemes, hasTranscript: true };
  }

  function computeWordErrorRatePct(refText, hypText) {
    const r = String(refText || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
    const h = String(hypText || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (r.length === 0 || h.length === 0) return null;
    const dp = Array.from({ length: r.length + 1 }, () => new Array(h.length + 1).fill(0));
    for (let i = 0; i <= r.length; i += 1) dp[i][0] = i;
    for (let j = 0; j <= h.length; j += 1) dp[0][j] = j;
    for (let i = 1; i <= r.length; i += 1) {
      for (let j = 1; j <= h.length; j += 1) {
        const cost = r[i - 1] === h[j - 1] ? 0 : 1;
        dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
      }
    }
    return roundDp((dp[r.length][h.length] / r.length) * 100, 2);
  }

  function computeSiSdrDb(estimated, reference) {
    if (!estimated || !reference) return null;
    const len = Math.min(estimated.length, reference.length);
    if (len < 32) return null;
    let dot = 0;
    let refSq = 0;
    for (let i = 0; i < len; i += 1) {
      dot += estimated[i] * reference[i];
      refSq += reference[i] * reference[i];
    }
    if (refSq <= 1e-10) return null;
    const scale = dot / refSq;
    let targetSq = 0;
    let noiseSq = 0;
    for (let i = 0; i < len; i += 1) {
      const st = scale * reference[i];
      const en = estimated[i] - st;
      targetSq += st * st;
      noiseSq += en * en;
    }
    if (noiseSq <= 1e-10) return 45.0;
    return roundDp(clamp(10 * Math.log10(targetSq / noiseSq), -20, 45), 2);
  }

  function cosineSimilarity(vecA, vecB) {
    const len = Math.min(vecA.length, vecB.length);
    if (len === 0) return 0;
    let dot = 0;
    let normA = 0;
    let normB = 0;
    for (let i = 0; i < len; i += 1) {
      dot += vecA[i] * vecB[i];
      normA += vecA[i] * vecA[i];
      normB += vecB[i] * vecB[i];
    }
    const denom = Math.sqrt(normA) * Math.sqrt(normB);
    return denom > 1e-9 ? roundDp(clamp(dot / denom, -1, 1), 5) : 0;
  }

  const VOICE_TOPIC_CLASSES = [
    {
      id: 'news_general_umum_sosialita',
      labelId: 'Berita, Umum & Sosialita',
      intonationTarget: 'INFORMATIVE_STEADY',
      priorCentroid: [0.38, 0.25, 0.14, 0.44, 0.62, 0.42, 0.56],
      keywords: new Set([
        'berita', 'news', 'umum', 'general', 'sosialita', 'lifestyle', 'info', 'kabar', 'laporan',
        'harian', 'acara', 'publik', 'terkini', 'wawancara', 'headline', 'liputan', 'selebriti',
        'gaya', 'hidup', 'komunitas', 'masyarakat', 'pagi', 'siang', 'malam', 'dunia', 'nasional',
        'cuaca', 'ekonomi', 'pasar', 'kuliner', 'wisata', 'mode', 'trend', 'media',
      ]),
    },
    {
      id: 'stem_science_tech',
      labelId: 'STEM, Sains & Teknologi',
      intonationTarget: 'ANALYTIC_PRECISE',
      priorCentroid: [0.24, 0.18, 0.09, 0.34, 0.68, 0.48, 0.46],
      keywords: new Set([
        'stem', 'science', 'technology', 'sains', 'teknologi', 'matematika', 'fisika', 'kimia',
        'biologi', 'algoritma', 'komputer', 'ai', 'data', 'robot', 'sistem', 'mesin', 'riset',
        'laboratorium', 'eksperimen', 'kuantum', 'sensor', 'energi', 'rekayasa', 'engineering',
        'kalibrasi', 'frekuensi', 'spektrum', 'entropi', 'model', 'kode', 'software', 'jaringan',
        'sinyal', 'statistika', 'probabilitas', 'deterministik', 'persamaan', 'grafik', 'satelit',
      ]),
    },
    {
      id: 'humor_society_fantasy_music',
      labelId: 'Humor, Sosial, Fantasi & Musik',
      intonationTarget: 'EXPRESSIVE_MUSICAL',
      priorCentroid: [0.78, 0.66, 0.34, 0.72, 0.65, 0.55, 0.68],
      keywords: new Set([
        'humor', 'komedi', 'lucu', 'canda', 'tawa', 'society', 'sosial', 'budaya', 'fantasy',
        'fantasi', 'genre', 'music', 'musik', 'lagu', 'melodi', 'irama', 'nada', 'konser',
        'lirik', 'nyanyi', 'dongeng', 'fiksi', 'imajinasi', 'naga', 'sihir', 'cerita', 'film',
        'seni', 'teater', 'kreatif', 'hiburan', 'game', 'orkestra', 'gitar', 'piano', 'vokal',
      ]),
    },
    {
      id: 'political_law_rights',
      labelId: 'Politik, Hukum & Hak Warga',
      intonationTarget: 'ASSERTIVE_RHETORICAL',
      priorCentroid: [0.54, 0.52, 0.22, 0.58, 0.66, 0.44, 0.52],
      keywords: new Set([
        'politik', 'political', 'hukum', 'law', 'rights', 'hak', 'undang', 'pasal', 'konstitusi',
        'pengadilan', 'hakim', 'jaksa', 'advokat', 'kebijakan', 'pemerintah', 'parlemen', 'dpr',
        'pemilu', 'demokrasi', 'keadilan', 'regulasi', 'peraturan', 'pidana', 'perdata', 'ham',
        'konstitusional', 'kedaulatan', 'konsensus', 'warga', 'negara', 'saksi', 'hukuman', 'izin',
      ]),
    },
  ];

  // Segmentasi deterministik + probabilistik di belakang layar untuk menguji intonasi & mengklasifikasi 4 topik lafal
  function classifyIntonationAndVoiceTopic(opts) {
    const o = opts || {};
    const transcript = String(o.transcript || '').trim();
    const samples = o.samples instanceof Float32Array ? o.samples : Array.isArray(o.samples) ? Float32Array.from(o.samples) : null;
    const sr = Number(o.sampleRateHz || 16000);

    let f0Series = Array.isArray(o.f0Series) ? o.f0Series.map(Number).filter((v) => Number.isFinite(v) && v >= 50 && v <= 450) : [];
    let frameEnergies = Array.isArray(o.frameEnergies) ? o.frameEnergies.map(Number) : [];
    let speechRatio = o.speechRatio !== undefined && o.speechRatio !== null ? clamp(Number(o.speechRatio), 0, 1) : null;
    let centroidHz = o.spectralCentroidHz !== undefined && o.spectralCentroidHz !== null ? Number(o.spectralCentroidHz) : null;
    let speakingRate = o.speakingRate !== undefined && o.speakingRate !== null ? Number(o.speakingRate) : null;

    if (samples && samples.length >= 256 && (f0Series.length === 0 || frameEnergies.length === 0)) {
      const feat = extractAcousticFeatures(samples, sr, o.profile || 'SLR-36');
      if (f0Series.length === 0 && Array.isArray(feat.f0Contour)) f0Series = feat.f0Contour;
      if (centroidHz === null) centroidHz = feat.spectralCentroidHz;
      if (speakingRate === null) speakingRate = feat.speakingRateSyllablesPerSec;
      if (speechRatio === null) speechRatio = feat.voicedRatio;
      if (frameEnergies.length === 0 && Array.isArray(feat.frameEnergies)) frameEnergies = feat.frameEnergies;
    }

    // 1. Segmentasi Deterministik Kontur Intonasi & Batas Suku Kata (Hysteresis E_m + dE_m + F0)
    let f0Mean = 145;
    let f0SlopeHzPerSec = 0;
    let f0ExcursionSemitones = 3.2;
    let f0CoeffVar = 0.12;
    let detBoundaries = 0;
    let npviRhythm = 38.0;

    if (f0Series.length >= 2) {
      f0Mean = f0Series.reduce((a, b) => a + b, 0) / f0Series.length;
      let varAcc = 0;
      for (let i = 0; i < f0Series.length; i += 1) varAcc += Math.pow(f0Series[i] - f0Mean, 2);
      const f0Std = Math.sqrt(varAcc / f0Series.length);
      f0CoeffVar = clamp(f0Std / Math.max(50, f0Mean), 0, 1);

      const sorted = f0Series.slice().sort((a, b) => a - b);
      const p10 = sorted[Math.floor(sorted.length * 0.1)];
      const p90 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9))];
      f0ExcursionSemitones = clamp(12 * Math.log2(Math.max(50, p90) / Math.max(50, p10)), 0, 24);

      // Regresi linear F0 terhadap waktu untuk arah kontur (naik / datar / turun)
      const nF = f0Series.length;
      const tMean = (nF - 1) * 0.5;
      let num = 0;
      let den = 0;
      for (let i = 0; i < nF; i += 1) {
        num += (i - tMean) * (f0Series[i] - f0Mean);
        den += (i - tMean) * (i - tMean);
      }
      const stepSec = 0.015;
      f0SlopeHzPerSec = den > 1e-6 ? num / (den * stepSec) : 0;
    }

    if (frameEnergies.length >= 4) {
      const meanE = frameEnergies.reduce((a, b) => a + b, 0) / frameEnergies.length;
      const hiTh = Math.max(0.0003, meanE * 0.65);
      const loTh = hiTh * 0.45;
      let state = 0; // 0 = pause/silence, 1 = active_nucleus
      let activeDurs = [];
      let curDur = 0;
      for (let i = 0; i < frameEnergies.length; i += 1) {
        const e = frameEnergies[i];
        if (state === 0 && e >= hiTh) {
          state = 1;
          detBoundaries += 1;
          curDur = 1;
        } else if (state === 1) {
          if (e < loTh) {
            state = 0;
            activeDurs.push(curDur);
            curDur = 0;
          } else {
            curDur += 1;
          }
        }
      }
      if (state === 1 && curDur > 0) activeDurs.push(curDur);
      if (activeDurs.length >= 2) {
        let pviAcc = 0;
        for (let k = 0; k < activeDurs.length - 1; k += 1) {
          const avg = (activeDurs[k] + activeDurs[k + 1]) / 2;
          pviAcc += avg > 0 ? Math.abs(activeDurs[k] - activeDurs[k + 1]) / avg : 0;
        }
        npviRhythm = clamp((100 * pviAcc) / (activeDurs.length - 1), 0, 120);
      }
      if (speechRatio === null) {
        speechRatio = frameEnergies.filter((e) => e >= loTh).length / frameEnergies.length;
      }
    }

    const effSpeechRatio = speechRatio !== null ? speechRatio : 0.62;
    const effCentroid = centroidHz !== null ? centroidHz : 1350;
    const effRate = speakingRate !== null ? speakingRate : 3.2;

    // Vektor fitur prosodi-intonasi ternormalisasi x in R^7
    const xVec = [
      clamp(f0ExcursionSemitones / 12, 0, 1),
      clamp(Math.abs(f0SlopeHzPerSec) / 55, 0, 1),
      clamp(f0CoeffVar * 2.5, 0, 1),
      clamp(npviRhythm / 100, 0, 1),
      clamp(effSpeechRatio, 0, 1),
      clamp(effCentroid / 3200, 0, 1),
      clamp(effRate / 6, 0, 1),
    ];

    // 2. Pengujian Kontur Intonasi & Rezim Deterministik+Probabilistik
    const intonationContour =
      f0SlopeHzPerSec > 10
        ? 'NAIK (Interogatif / Penekanan)'
        : f0SlopeHzPerSec < -10
          ? 'TURUN (Deklaratif / Tegas)'
          : f0ExcursionSemitones >= 6.5
            ? 'DINAMIS (Ekspresif / Musikal)'
            : 'STABIL (Informatif Terkontrol)';
    const intonationRegime =
      f0ExcursionSemitones >= 7.0 || f0CoeffVar >= 0.20
        ? 'EXPRESSIVE_MUSICAL'
        : Math.abs(f0SlopeHzPerSec) >= 18 && npviRhythm >= 42
          ? 'ASSERTIVE_RHETORICAL'
          : f0CoeffVar <= 0.11 && effRate <= 3.6
            ? 'ANALYTIC_PRECISE'
            : 'INFORMATIVE_STEADY';
    const intonationStabilityScore = roundDp(
      clamp(100 - f0CoeffVar * 95 - Math.abs(npviRhythm - 42) * 0.35 + effSpeechRatio * 12, 15, 99),
      2
    );

    // 3. Fusi Log-Likelihood Gaussian (Mahalanobis Diagonal) + Prior Leksikal 4 Topik Lafal
    const tokens = transcript.toLowerCase().replace(/[^a-z0-9\s'-]/g, ' ').split(/\s+/).filter(Boolean);
    const tau = 0.48;
    const invVar = [4.2, 3.8, 3.6, 2.8, 1.8, 1.5, 2.0];

    const logits = [];
    const lexHits = {};
    for (let cIdx = 0; cIdx < VOICE_TOPIC_CLASSES.length; cIdx += 1) {
      const cls = VOICE_TOPIC_CLASSES[cIdx];
      let hits = 0;
      for (let t = 0; t < tokens.length; t += 1) {
        if (cls.keywords.has(tokens[t])) hits += 1;
      }
      lexHits[cls.id] = hits;
      let distSq = 0;
      for (let d = 0; d < xVec.length; d += 1) {
        const diff = xVec[d] - cls.priorCentroid[d];
        distSq += diff * diff * invVar[d];
      }
      const acousticLogLik = -0.5 * distSq;
      const lexicalLogPrior = tokens.length > 0 ? Math.log(0.15 + (hits * 1.45) / Math.max(1, Math.sqrt(tokens.length))) : 0;
      logits.push((acousticLogLik + lexicalLogPrior) / tau);
    }

    const maxLogit = Math.max.apply(null, logits);
    const exps = logits.map((l) => Math.exp(l - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
    const posteriors = {};
    let bestIdx = 0;
    let hPost = 0;
    let dKl = 0;

    for (let i = 0; i < VOICE_TOPIC_CLASSES.length; i += 1) {
      const p = exps[i] / sumExp;
      const cls = VOICE_TOPIC_CLASSES[i];
      posteriors[cls.id] = roundDp(p, 5);
      if (p > exps[bestIdx] / sumExp) bestIdx = i;
      if (p > 1e-9) {
        hPost += -p * Math.log2(p);
        dKl += p * Math.log2(4 * p);
      }
    }

    const winner = VOICE_TOPIC_CLASSES[bestIdx];
    const detScore = clamp(0.45 + 0.35 * effSpeechRatio + Math.min(0.2, detBoundaries * 0.025), 0.1, 0.99);
    const hybridConfidence = roundDp(clamp(0.65 * (posteriors[winner.id] || 0.25) + 0.35 * detScore, 0.1, 0.99), 4);

    return {
      predictedTopicId: winner.id,
      predictedTopicLabel: winner.labelId,
      confidence: hybridConfidence,
      classPosteriors: posteriors,
      lexicalMatches: lexHits,
      deterministicSegmentation: {
        boundariesDetected: detBoundaries,
        speechActiveRatio: roundDp(effSpeechRatio, 4),
        npviRhythm: roundDp(npviRhythm, 2),
        boundaryConfidence: roundDp(detScore, 4),
      },
      intonationTesting: {
        pitchMeanHz: roundDp(f0Mean, 1),
        pitchSlopeHzPerSec: roundDp(f0SlopeHzPerSec, 2),
        excursionSemitones: roundDp(f0ExcursionSemitones, 2),
        pitchCoeffVar: roundDp(f0CoeffVar, 4),
        contour: intonationContour,
        regime: intonationRegime,
        intonationStabilityScore,
      },
      probabilisticMetrics: {
        shannonEntropyBits: roundDp(hPost, 5),
        normalizedEntropy: roundDp(clamp(hPost / Math.log2(4), 0, 1), 5),
        klDivergenceFromUniformBits: roundDp(Math.max(0, dKl), 5),
        temperatureTau: tau,
        formula: 'P(c|x,u) = softmax((log P_det(u|c) - 0.5*(x-mu_c)^T Sigma^-1 (x-mu_c))/tau)',
      },
    };
  }

  function screenDialectText(transcript) {
    const words = String(transcript || '').trim().toLowerCase().replace(/[^\w\s'-]/g, ' ').split(/\s+/).filter(Boolean);
    const jvSet = new Set(['kula', 'sampeyan', 'kowe', 'ora', 'piye', 'nggih', 'monggo', 'ojo', 'aja', 'mandheg', 'mandeg', 'tulung', 'alon', 'panjenengan', 'mboten', 'sumangga', 'sampun']);
    const suSet = new Set(['abdi', 'anjeun', 'kumaha', 'muhun', 'mangga', 'henteu', 'teu', 'atos', 'parantos', 'bade', 'damang', 'nuhun', 'hatur', 'punten', 'eureun', 'ulah', 'maneh', 'urang']);
    const enSet = new Set(['stop', 'halt', 'emergency', 'help', 'danger', 'check', 'status', 'safe', 'start', 'audio', 'voice', 'clean', 'record']);
    let jv = 0;
    let su = 0;
    let en = 0;
    let id = 0.2;
    for (let i = 0; i < words.length; i += 1) {
      const w = words[i];
      if (jvSet.has(w)) jv += 1.5;
      else if (suSet.has(w)) su += 1.5;
      else if (enSet.has(w)) en += 1.3;
      else id += 1.0;
    }
    if (su >= jv && su >= en && su > 0.5) return { language: 'su', dialect: 'sunda', confidence: roundDp(clamp(0.65 + su / (words.length + 2), 0.5, 0.96), 3) };
    if (jv > su && jv >= en && jv > 0.5) return { language: 'jv', dialect: 'jawa', confidence: roundDp(clamp(0.65 + jv / (words.length + 2), 0.5, 0.96), 3) };
    if (en > id && en > 0.5) return { language: 'en', dialect: 'english', confidence: roundDp(clamp(0.65 + en / (words.length + 2), 0.5, 0.96), 3) };
    return { language: 'id', dialect: 'indonesia', confidence: words.length > 0 ? roundDp(clamp(0.72 + id / (words.length + 3), 0.5, 0.95), 3) : 0.5 };
  }

  // Jalankan Pipeline 9 Tahap lengkap atas sinyal audio PCM nyata.
  function runFullNineStageAudioPipeline(opts) {
    const tPipelineStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const o = opts || {};
    const profile = normalizeProfileConfig(o.profile || 'SLR-36', o.profileOverrides);
    const rawOriginal = o.samples instanceof Float32Array ? o.samples : Float32Array.from(o.samples || []);
    const inputSampleRate = Number(o.sampleRateHz || 16000);
    const inputChannels = Number(o.channels || 1);
    const bitDepth = o.bitDepth !== undefined ? Number(o.bitDepth) : null;
    const durationSec = inputSampleRate > 0 ? roundDp(rawOriginal.length / inputSampleRate, 4) : 0;

    // ------------------------------------------------------------------
    // STAGE 1: DATA COLLECTION & CONSENT/LICENSE VALIDATION
    // ------------------------------------------------------------------
    const sourceType = String(o.sourceType || 'custom_user_recording');
    const consentStatus = String(o.consentStatus || 'MISSING').toUpperCase();
    const licenseStatus = String(o.licenseStatus || (sourceType === 'public_dataset' ? 'OPEN_LICENSE_VERIFIED' : 'USER_CONSENT'));
    const validConsents = new Set(['GRANTED', 'RESEARCH_OPEN_LICENSE', 'USER_EXPLICIT_GRANTED']);
    const consentValid = validConsents.has(consentStatus) && !Boolean(o.consentRevoked);
    const integrityValid = rawOriginal.length >= 160 && durationSec >= 0.01 && rawOriginal.every((x) => Number.isFinite(x));

    const stage1 = {
      stage: 1,
      title: 'Data Collection',
      sourceType,
      datasetName: String(o.datasetName || (sourceType === 'public_dataset' ? 'SLR36' : 'CUSTOM_USER')),
      speakerId: String(o.speakerId || 'spk_anon_01'),
      consentStatus,
      consentValid,
      licenseStatus,
      provenance: String(o.provenance || (sourceType === 'public_dataset' ? 'authorized_public_corpus' : 'local_user_session')),
      integrityValid,
      rawMetadata: {
        sampleRateHz: inputSampleRate,
        channels: inputChannels,
        bitDepth,
        sampleCount: rawOriginal.length,
        durationSec,
      },
    };

    // ------------------------------------------------------------------
    // STAGE 2: AUDIO PRE-TRAIN & NOISE SLR (Decode/Resample/VAD/STFT/Wiener)
    // ------------------------------------------------------------------
    const resampled = resampleLinear(rawOriginal, inputSampleRate, profile.sampleRateHz);
    const denoiseRes = runStftWienerDenoise(resampled, profile);

    const stage2 = {
      stage: 2,
      title: 'Audio Pre-Train & Noise SLR',
      targetSampleRateHz: profile.sampleRateHz,
      vadSpeechRatio: denoiseRes.speechRatio,
      vadActiveFrames: denoiseRes.vadActiveFrames,
      totalStftFrames: denoiseRes.totalFrames,
      stftMeta: denoiseRes.stftMeta,
      snrBeforeDb: denoiseRes.snrBeforeDb,
      snrAfterDb: denoiseRes.snrAfterDb,
      snrImprovementDb: denoiseRes.snrGainDb,
      noiseFloorRms: denoiseRes.noiseFloorRms,
      status: integrityValid ? 'COMPLETED' : 'FAILED_INTEGRITY',
    };

    // ------------------------------------------------------------------
    // STAGE 3: CLEAN NORMALIZATION (Copy only — never overwrite raw!)
    // ------------------------------------------------------------------
    const normRes = runCleanNormalization(denoiseRes.denoisedSamples, profile.sampleRateHz, profile);

    const stage3 = {
      stage: 3,
      title: 'Clean Normalization',
      rawPreservedSeparately: true,
      dcOffsetRemoved: normRes.dcOffset,
      rmsBefore: normRes.rmsBefore,
      rmsAfter: normRes.rmsAfter,
      dbfsBefore: normRes.dbfsBefore,
      dbfsAfter: normRes.dbfsAfter,
      appliedGainDb: normRes.appliedGainDb,
      peakBefore: normRes.peakBefore,
      peakAfter: normRes.peakAfter,
      clippedSamplesBefore: normRes.clippedSamplesBefore,
      clippingRatio: normRes.clippingRatio,
      trimmedStartMs: normRes.trimmedStartMs,
      trimmedEndMs: normRes.trimmedEndMs,
      channelsNormalized: normRes.channelsOut,
    };

    // ------------------------------------------------------------------
    // STAGE 4: DATA CLASSIFICATION (MFCC, Mel, F0, Centroid, ZCR, Dialect)
    // ------------------------------------------------------------------
    const featRes = extractAcousticFeatures(normRes.cleanSamples, profile.sampleRateHz, profile);
    const dialectInfo = screenDialectText(o.transcript || o.asrTranscript || '');
    const intonationTopic = classifyIntonationAndVoiceTopic({
      transcript: o.transcript || o.asrTranscript || '',
      f0Series: featRes.f0Contour,
      frameEnergies: featRes.frameEnergies,
      speechRatio: denoiseRes.speechRatio,
      spectralCentroidHz: featRes.spectralCentroidHz,
      speakingRate: featRes.speakingRateSyllablesPerSec,
      sampleRateHz: profile.sampleRateHz,
    });
    const noiseCondition =
      (denoiseRes.snrAfterDb || 0) >= 18
        ? 'LOW_NOISE'
        : (denoiseRes.snrAfterDb || 0) >= 10
          ? 'MODERATE_NOISE'
          : 'HIGH_NOISE';
    const qualityClass =
      (denoiseRes.snrAfterDb || 0) >= 18 && normRes.clippingRatio <= 0.005
        ? 'HIGH_QUALITY'
        : (denoiseRes.snrAfterDb || 0) >= 9
          ? 'ACCEPTABLE'
          : 'DEGRADED';

    const stage4 = {
      stage: 4,
      title: 'Data Classification',
      language: dialectInfo.language,
      indonesianDialect: dialectInfo.dialect,
      classificationConfidence: dialectInfo.confidence,
      speakerPseudonym: stage1.speakerId,
      audioQualityTier: qualityClass,
      noiseCondition,
      voiceTopicClass: intonationTopic.predictedTopicId,
      voiceTopicLabel: intonationTopic.predictedTopicLabel,
      voiceTopicPosteriors: intonationTopic.classPosteriors,
      intonationTesting: intonationTopic.intonationTesting,
      deterministicProbabilisticSegmentation: intonationTopic.deterministicSegmentation,
      probabilisticMetrics: intonationTopic.probabilisticMetrics,
      speechStyle: featRes.speakingRateSyllablesPerSec !== null && featRes.speakingRateSyllablesPerSec > 4.2 ? 'FAST_CONVERSATIONAL' : 'CLEAR_ARTICULATED',
      speakingRateSyllablesPerSec: featRes.speakingRateSyllablesPerSec,
      prosody: { pitchF0Hz: featRes.pitchF0Hz, f0RangeHz: featRes.prosodyRangeHz },
      features: {
        mfcc13: featRes.mfccMean,
        melBandMeanDb: featRes.melBandMeanDb,
        pitchF0Hz: featRes.pitchF0Hz,
        spectralCentroidHz: featRes.spectralCentroidHz,
        zcr: featRes.zcr,
      },
    };

    // ------------------------------------------------------------------
    // STAGE 5: ANNOTATION & SYNTHETIC HUMAN DATA
    // ------------------------------------------------------------------
    const transcriptText = String(o.transcript || o.asrTranscript || '').trim();
    const g2p = buildIndonesianG2pAndTimestamps(
      transcriptText,
      durationSec,
      normRes.trimmedStartMs / 1000,
      Math.max(0.1, durationSec - normRes.trimmedEndMs / 1000)
    );
    const expectedWords = Math.max(1, (durationSec || 1) * 2.1);
    const alignmentConsistency = g2p.hasTranscript
      ? roundDp(clamp(1 - Math.abs(g2p.words.length - expectedWords) / (expectedWords + 4), 0.2, 0.99), 3)
      : null;
    const isHumanAuth = sourceType === 'custom_user_recording' || sourceType === 'uploaded_audio' || Boolean(o.isHumanAuthenticated);

    const stage5 = {
      stage: 5,
      title: 'Annotation & Synthetic Human Data',
      transcript: transcriptText || null,
      wordTimestamps: g2p.words,
      phonemeSequence: g2p.phonemes,
      phonemeCount: g2p.phonemes.length,
      textAudioConsistency: alignmentConsistency,
      annotationConfidence: alignmentConsistency !== null ? alignmentConsistency : roundDp(clamp(0.4 + denoiseRes.speechRatio * 0.4, 0.25, 0.9), 3),
      dataProvenanceClass: isHumanAuth ? 'HUMAN_RECORD' : o.syntheticLabel ? 'SINTETIS' : 'AUTHORIZED_CORPUS_FIXTURE',
      isAuthenticHumanRecording: isHumanAuth,
      syntheticTextVariant: transcriptText ? `[SINTETIS_AUGMENTED] ${transcriptText}` : null,
    };

    // ------------------------------------------------------------------
    // STAGE 6: FINE-TUNING & EMBEDDING (Honest Inspection Mode + sim(A,B))
    // ------------------------------------------------------------------
    const embRaw = [
      featRes.mfccMean[0] || 0,
      featRes.mfccMean[1] || 0,
      featRes.mfccMean[2] || 0,
      featRes.mfccMean[3] || 0,
      featRes.mfccMean[4] || 0,
      featRes.mfccMean[5] || 0,
      (featRes.pitchF0Hz || 140) / 300,
      (featRes.spectralCentroidHz || 1200) / 4000,
      featRes.zcr * 5,
      denoiseRes.speechRatio,
      clamp((denoiseRes.snrAfterDb || 0) / 40, 0, 1),
      normRes.rmsAfter * 4,
    ];
    const embNorm = Math.sqrt(embRaw.reduce((s, x) => s + x * x, 0)) || 1;
    const speakerEmbedding = embRaw.map((x) => roundDp(x / embNorm, 5));
    // Centroid referensi profil untuk komparasi kosinus sim(A,B)
    const refCentroid =
      profile.profileId === 'SLR-36'
        ? [0.65, 0.22, -0.1, 0.08, -0.05, 0.04, 0.35, 0.3, 0.22, 0.38, 0.42, 0.25]
        : [0.62, 0.20, -0.08, 0.10, -0.04, 0.05, 0.34, 0.32, 0.24, 0.36, 0.40, 0.28];
    const cosineSim = cosineSimilarity(speakerEmbedding, refCentroid);

    const stage6 = {
      stage: 6,
      title: 'Fine-Tuning & Embedding',
      mode: 'HONEST_TESTING_AND_EMBEDDING_INSPECTION',
      actualModelFinetuned: false,
      trainingRuntimeAvailable: false,
      statusMessage: 'Runtime fine-tuning neural speech encoder tidak terpasang di browser; menampilkan embedding DSP & cosine similarity sim(A,B).',
      embeddingDim: speakerEmbedding.length,
      speakerEmbedding,
      cosineSimilarityToProfileCentroid: cosineSim,
      integrationInterface: {
        supportedAdapterFormat: 'LoRA / Encoder Embedding JSON',
        requiresExternalGpuRuntime: true,
      },
    };

    // ------------------------------------------------------------------
    // STAGE 7: SFT & RLHF (Honest Evaluation & Human Preference Collection)
    // ------------------------------------------------------------------
    const humanRatings = o.humanRatings || null;
    const stage7 = {
      stage: 7,
      title: 'SFT & RLHF',
      actualModelTraining: false,
      trainingStatus: humanRatings ? 'HUMAN_PREFERENCE_COLLECTED_NO_LIVE_TRAINER' : 'STANDBY_AWAITING_HUMAN_PREFERENCE',
      checkpointStatus: 'UNAVAILABLE_IN_BROWSER',
      humanEvaluation: humanRatings
        ? {
            naturalness: humanRatings.naturalness !== undefined ? Number(humanRatings.naturalness) : null,
            pronunciation: humanRatings.pronunciation !== undefined ? Number(humanRatings.pronunciation) : null,
            prosody: humanRatings.prosody !== undefined ? Number(humanRatings.prosody) : null,
            mosActual: humanRatings.mos !== undefined ? Number(humanRatings.mos) : null,
            preferredProfile: humanRatings.preferredProfile || null,
          }
        : {
            naturalness: null,
            pronunciation: null,
            prosody: null,
            mosActual: null,
            preferredProfile: null,
          },
      honestyNote: 'Tidak menjalankan simulasi training RLHF palsu; metrik MOS hanya tampil jika dinilai langsung oleh pengguna.',
    };

    // ------------------------------------------------------------------
    // STAGE 8: QC WORKER (Q = w1*SNR + w2*Intelligibility + w3*Alignment + w4*Naturalness)
    // ------------------------------------------------------------------
    const snrNorm = clamp((((denoiseRes.snrAfterDb !== null ? denoiseRes.snrAfterDb : 0) - 2) / 30) * 100, 0, 100);
    const clipPenalty = normRes.clippingRatio > profile.maxClippingRatio ? 35 : 0;
    const speechScore = clamp(denoiseRes.speechRatio * 140, 0, 100);
    const intelligibilityNorm = clamp(0.65 * snrNorm + 0.35 * speechScore - clipPenalty, 0, 100);
    const alignmentNorm = alignmentConsistency !== null ? clamp(alignmentConsistency * 100, 0, 100) : clamp(speechScore, 20, 85);
    const naturalnessNorm =
      humanRatings && humanRatings.naturalness
        ? clamp((Number(humanRatings.naturalness) / 5) * 100, 0, 100)
        : clamp(100 - normRes.clippingRatio * 1000 - Math.abs(normRes.dbfsAfter - profile.targetRmsDbfs) * 2.5, 0, 100);

    const w = profile.qcWeights;
    const qualityScore = roundDp(
      w.w1 * snrNorm + w.w2 * intelligibilityNorm + w.w3 * alignmentNorm + w.w4 * naturalnessNorm,
      2
    );

    const qcReasons = [];
    if (!consentValid) qcReasons.push('INVALID_OR_MISSING_CONSENT');
    if (!integrityValid) qcReasons.push('AUDIO_INTEGRITY_FAILED');
    if (normRes.clippingRatio > profile.maxClippingRatio) qcReasons.push('EXCESSIVE_CLIPPING');
    if ((denoiseRes.snrAfterDb || 0) < profile.minSnrPassDb) qcReasons.push('LOW_SNR');
    if (denoiseRes.speechRatio < profile.minSpeechRatio) qcReasons.push('EXCESSIVE_SILENCE_OR_NO_SPEECH');
    if (!transcriptText) qcReasons.push('NO_TRANSCRIPT_REVIEW_RECOMMENDED');

    let qcVerdict = 'PASS';
    if (!consentValid || !integrityValid || (denoiseRes.snrAfterDb || 0) < 4 || normRes.clippingRatio > 0.05) {
      qcVerdict = 'REJECT';
    } else if (
      (denoiseRes.snrAfterDb || 0) < profile.minSnrPassDb ||
      denoiseRes.speechRatio < profile.minSpeechRatio ||
      normRes.clippingRatio > profile.maxClippingRatio ||
      !transcriptText
    ) {
      qcVerdict = 'REVIEW';
    }
    const trainingBlocked = !consentValid || qcVerdict === 'REJECT';

    const stage8 = {
      stage: 8,
      title: 'QC Worker',
      verdict: qcVerdict,
      trainingBlocked,
      consentValid,
      integrityValid,
      qualityScore,
      normalizedComponents: {
        snr: roundDp(snrNorm, 2),
        intelligibility: roundDp(intelligibilityNorm, 2),
        alignment: roundDp(alignmentNorm, 2),
        naturalness: roundDp(naturalnessNorm, 2),
      },
      weightsUsed: w,
      checks: {
        snrAfterDb: denoiseRes.snrAfterDb,
        clippingRatio: normRes.clippingRatio,
        speechRatio: denoiseRes.speechRatio,
        languageConfidence: dialectInfo.confidence,
        transcriptConsistency: alignmentConsistency,
      },
      reasons: qcReasons,
    };

    // ------------------------------------------------------------------
    // STAGE 9: ASR & SPL VOICE USER + LATENCY & ENTROPY MONITORING
    // ------------------------------------------------------------------
    const splCalibrated = Boolean(o.splCalibrated && Number.isFinite(Number(o.splCalibrationDb)));
    const calibratedSplDb = splCalibrated
      ? roundDp(clamp(Number(o.splCalibrationDb) + normRes.dbfsBefore, 20, 135), 2)
      : null;

    const entropyAndLoad = computeEntropyAndLoad({
      noiseSpectrumBins: denoiseRes.noiseSpectrumBins,
      phonemeTokens: g2p.phonemes,
      annotationConfidence: stage5.annotationConfidence,
      bufferUtilizationRatio: o.bufferUtilizationRatio !== undefined ? o.bufferUtilizationRatio : 0.28,
      speechRatio: denoiseRes.speechRatio,
      weights: o.entropyWeights,
      workerLatencyMs: denoiseRes.latencyVadMs + denoiseRes.latencyDenoiseMs,
    });

    const totalProcessingMs = Math.max(0.1, (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tPipelineStart);
    const lCapture = Number(o.captureLatencyMs || 0);
    const lBuffer = Number(o.bufferLatencyMs || 0);
    const lVad = denoiseRes.latencyVadMs;
    const lDenoise = denoiseRes.latencyDenoiseMs;
    const lAsr = Number(o.asrLatencyMs || 0);
    const lOutput = roundDp(Math.max(0.05, totalProcessingMs - lVad - lDenoise), 3);
    const lTotal = roundDp(lCapture + lBuffer + lVad + lDenoise + lAsr + lOutput, 3);
    const rtf = durationSec > 0 ? roundDp(totalProcessingMs / 1000 / durationSec, 4) : null;

    entropyAndLoad.computationalWorkload.workerLatencyMs = roundDp(totalProcessingMs, 3);
    entropyAndLoad.computationalWorkload.rtf = rtf;

    // SI-SDR & WER / STOI
    const siSdrVsRef = o.cleanReferenceSamples ? computeSiSdrDb(normRes.cleanSamples, o.cleanReferenceSamples) : null;
    const siSdrCleanVsRaw = computeSiSdrDb(denoiseRes.denoisedSamples, resampled);
    const werPct = computeWordErrorRatePct(o.referenceTranscript, transcriptText);
    const stoiProxy = roundDp(clamp(0.45 + 0.45 * (snrNorm / 100) + 0.1 * (1 - entropyAndLoad.informationEntropy.entropyLoadIndex), 0, 0.99), 3);

    const stage9 = {
      stage: 9,
      title: 'ASR & SPL Voice User',
      asrStatus: transcriptText ? 'TRANSCRIPT_AVAILABLE' : o.speechRecognitionSupported ? 'READY_NO_SPEECH_DETECTED' : 'UNAVAILABLE_IN_ENV',
      partialTranscript: o.partialTranscript || null,
      finalTranscript: transcriptText || null,
      wordTimestamps: g2p.words,
      asrConfidence: o.asrConfidence !== undefined ? roundDp(Number(o.asrConfidence), 3) : null,
      dbfs: normRes.dbfsBefore,
      dbfsClean: normRes.dbfsAfter,
      splCalibrated,
      splDb: calibratedSplDb,
      splDisplayText: calibratedSplDb !== null ? `${calibratedSplDb} dB SPL (Terkalibrasi)` : `N/A (${normRes.dbfsBefore} dBFS, belum dikalibrasi)`,
    };

    const latencyMetrics = {
      L_capture_ms: roundDp(lCapture, 3),
      L_buffer_ms: roundDp(lBuffer, 3),
      L_VAD_ms: roundDp(lVad, 3),
      L_denoise_ms: roundDp(lDenoise, 3),
      L_ASR_ms: roundDp(lAsr, 3),
      L_output_ms: lOutput,
      L_total_ms: lTotal,
      T_processing_ms: roundDp(totalProcessingMs, 3),
      T_audio_sec: durationSec,
      RTF: rtf,
    };

    const comparisonMetrics = {
      snrBeforeDb: denoiseRes.snrBeforeDb,
      snrAfterDb: denoiseRes.snrAfterDb,
      snrGainDb: denoiseRes.snrGainDb,
      siSdrDb: siSdrVsRef !== null ? siSdrVsRef : siSdrCleanVsRaw,
      siSdrBasis: siSdrVsRef !== null ? 'clean_reference' : 'pre_vs_post_wiener',
      stoiProxy,
      werPct,
      mosActual: stage7.humanEvaluation.mosActual,
      qualityScore,
      entropyLoadIndex: entropyAndLoad.informationEntropy.entropyLoadIndex,
      rtf,
      latencyTotalMs: lTotal,
    };

    return {
      ok: !trainingBlocked,
      profile,
      stages: {
        1: stage1,
        2: stage2,
        3: stage3,
        4: stage4,
        5: stage5,
        6: stage6,
        7: stage7,
        8: stage8,
        9: stage9,
      },
      entropyAndLoad,
      latencyMetrics,
      comparisonMetrics,
      rawSamples: rawOriginal,
      denoisedSamples: denoiseRes.denoisedSamples,
      cleanSamples: normRes.cleanSamples,
    };
  }

  // Perbandingan langsung Raw vs Clean vs SLR-34 vs SLR-36
  function compareSlr34AndSlr36(samplesIn, sampleRateHz, opts) {
    const o = opts || {};
    const raw = samplesIn instanceof Float32Array ? samplesIn : Float32Array.from(samplesIn || []);
    const sr = Number(sampleRateHz || 16000);
    const res34 = runFullNineStageAudioPipeline(
      Object.assign({}, o, { samples: raw, sampleRateHz: sr, profile: o.slr34Config || 'SLR-34' })
    );
    const res36 = runFullNineStageAudioPipeline(
      Object.assign({}, o, { samples: raw, sampleRateHz: sr, profile: o.slr36Config || 'SLR-36' })
    );
    return {
      raw: {
        rms: res34.stages[3].rmsBefore,
        dbfs: res34.stages[3].dbfsBefore,
        peak: res34.stages[3].peakBefore,
        clippingRatio: res34.stages[3].clippingRatio,
        snrDb: res34.stages[2].snrBeforeDb,
      },
      cleanNormalizedBaseline: {
        rmsAfter: res36.stages[3].rmsAfter,
        dbfsAfter: res36.stages[3].dbfsAfter,
        peakAfter: res36.stages[3].peakAfter,
      },
      slr34: {
        profile: res34.profile,
        qcVerdict: res34.stages[8].verdict,
        metrics: res34.comparisonMetrics,
        result: res34,
      },
      slr36: {
        profile: res36.profile,
        qcVerdict: res36.stages[8].verdict,
        metrics: res36.comparisonMetrics,
        result: res36,
      },
      winnerByQualityScore:
        (res36.comparisonMetrics.qualityScore || 0) >= (res34.comparisonMetrics.qualityScore || 0) ? 'SLR-36' : 'SLR-34',
    };
  }

  function encodePcmToWavBytes(samplesIn, sampleRateHz, numChannels) {
    const samples = samplesIn instanceof Float32Array ? samplesIn : Float32Array.from(samplesIn || []);
    const sr = Number(sampleRateHz || 16000);
    const ch = Number(numChannels || 1);
    const dataByteLen = samples.length * 2;
    const buf = new ArrayBuffer(44 + dataByteLen);
    const dv = new DataView(buf);
    const writeAscii = (off, str) => {
      for (let i = 0; i < str.length; i += 1) dv.setUint8(off + i, str.charCodeAt(i));
    };
    writeAscii(0, 'RIFF');
    dv.setUint32(4, 36 + dataByteLen, true);
    writeAscii(8, 'WAVE');
    writeAscii(12, 'fmt ');
    dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true);
    dv.setUint16(22, ch, true);
    dv.setUint32(24, sr, true);
    dv.setUint32(28, sr * ch * 2, true);
    dv.setUint16(32, ch * 2, true);
    dv.setUint16(34, 16, true);
    writeAscii(36, 'data');
    dv.setUint32(40, dataByteLen, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i += 1) {
      const s = clamp(samples[i], -1, 1);
      dv.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return new Uint8Array(buf);
  }

  // Penghasil gelombang uji korpus bersuara multi-forman deterministik (selalu ditandai jelas sebagai fixture kalibrasi).
  function generateFormantSpeechTestFixture(seedFreqHz, durationSec, sampleRateHz, noiseAmp) {
    const sr = Number(sampleRateHz || 16000);
    const dur = Number(durationSec || 1.2);
    const ampNoise = Number(noiseAmp !== undefined ? noiseAmp : 0.012);
    const f0Base = Number(seedFreqHz || 145);
    const total = Math.max(160, Math.round(sr * dur));
    const samples = new Float32Array(total);
    let seed = 1337;
    const nextRand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return (seed / 4294967296) * 2 - 1;
    };
    for (let i = 0; i < total; i += 1) {
      const t = i / sr;
      // Envelop suku kata bergantian dengan jeda tenang di awal/akhir agar VAD dan trimming teruji nyata
      const gate = t < 0.14 || t > dur - 0.14 ? 0 : 0.55 + 0.45 * Math.sin(2 * Math.PI * 3.2 * t);
      const env = Math.max(0, gate);
      const f0 = f0Base + 16 * Math.sin(2 * Math.PI * 1.4 * t);
      const formant1 = Math.sin(2 * Math.PI * f0 * t);
      const formant2 = 0.55 * Math.sin(2 * Math.PI * (f0 * 4.2) * t);
      const formant3 = 0.25 * Math.sin(2 * Math.PI * 2150 * t);
      const voice = env * 0.24 * (formant1 + formant2 + formant3);
      samples[i] = clamp(voice + ampNoise * nextRand(), -0.98, 0.98);
    }
    return { samples, sampleRateHz: sr, channels: 1, durationSec: roundDp(total / sr, 3) };
  }

  const exportedApi = {
    DEFAULT_SLR_PROFILES,
    VOICE_TOPIC_CLASSES,
    normalizeProfileConfig,
    validateAudioBinaryHeader,
    decodeWavBytes,
    resampleLinear,
    fftRadix2,
    runStftWienerDenoise,
    runCleanNormalization,
    extractAcousticFeatures,
    computeEntropyAndLoad,
    buildIndonesianG2pAndTimestamps,
    computeWordErrorRatePct,
    computeSiSdrDb,
    cosineSimilarity,
    classifyIntonationAndVoiceTopic,
    screenDialectText,
    runFullNineStageAudioPipeline,
    compareSlr34AndSlr36,
    encodePcmToWavBytes,
    generateFormantSpeechTestFixture,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
  if (globalScope) {
    globalScope.MotionLensAudioCore = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
