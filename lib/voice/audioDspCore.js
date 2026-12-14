// Pembungkus ESM untuk Node.js (lib/voice & tests) yang membaca sumber tunggal CJS/UMD di worker/audio-dsp-core.cjs.
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const core = require('../../worker/audio-dsp-core.cjs');

export const {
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
} = core;

export default core;
