import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';

import { classifyObjectTaxonomy, summarizeTaxonomyList } from '../lib/taxonomy.js';
import {
  SUPPORTED_RL_ALGORITHMS,
  runStandardizedComparison,
  compareSampleEfficiency,
  runImitationSuite,
  runProductionOpsReport,
  exportRustTrainingDataset,
} from '../lib/rl/benchmark.js';
import rlHandler from '../api/rl.js';
import analyzeHandler from '../api/analyze.js';
import bridgeHandler from '../api/bridge.js';

const ROOT_DIR = path.resolve(import.meta.dirname, '..');

test('1. Taksonomi objek membedakan person/human, buah, makhluk hidup lain, dan benda mati', () => {
  const p = classifyObjectTaxonomy('person');
  assert.equal(p.isPerson, true);
  assert.equal(p.isLiving, true);
  assert.equal(p.livingLabel, 'Benda Hidup');

  const fruit = classifyObjectTaxonomy('Granny Smith');
  assert.equal(fruit.isFruit, true);
  assert.equal(fruit.isLiving, true);

  const pen = classifyObjectTaxonomy('ballpoint, ballpoint pen');
  assert.equal(pen.group, 'object_non_living');
  assert.equal(pen.isPerson, false);
  assert.equal(pen.isLiving, false);
  assert.equal(pen.livingLabel, 'Benda Mati');

  const summary = summarizeTaxonomyList(['person', 'ballpoint', 'apple', 'cat']);
  assert.equal(summary.counts.person, 1);
  assert.equal(summary.counts.fruit, 1);
  assert.equal(summary.counts.livingOther, 1);
  assert.equal(summary.counts.nonLiving, 1);
  assert.equal(summary.counts.living, 3);
});

test('2. Infrastruktur RL (PPO, SAC, TD-MPC, World-Model MBPO, BC/IQL/GAIL, Bootstrap, Production Ops) & ekspor Rust', () => {
  const comparison = runStandardizedComparison({ seed: 42 });
  assert.equal(comparison.algorithms.length, SUPPORTED_RL_ALGORITHMS.length);
  assert.ok(comparison.baselineFieldEval.meanBenchmarkReturn !== undefined);
  assert.equal(comparison.regressionReports.sac.recommendation, 'PROMOTE');
  assert.equal(comparison.regressionReports.world_model_mbpo.recommendation, 'PROMOTE');
  assert.equal(comparison.regressionReports.bc.recommendation, 'PROMOTE');
  assert.equal(comparison.regressionReports.iql.recommendation, 'PROMOTE');
  assert.equal(comparison.regressionReports.gail.recommendation, 'PROMOTE');
  assert.equal(comparison.regressionReports.bootstrapped_sac.recommendation, 'PROMOTE');
  assert.ok(Array.isArray(comparison.algorithms[0].metricToFieldConnections));

  const eff = compareSampleEfficiency({ seed: 42 });
  assert.ok(eff.summary.worldModelImaginedSteps > 5000);
  assert.ok(eff.summary.worldModelVsSacReturnGain > 0);

  const imSuite = runImitationSuite({ seed: 42 });
  assert.equal(imSuite.algorithms.length, 4);

  const prodOps = runProductionOpsReport({ algo: 'ppo', seed: 42 });
  assert.equal(prodOps.iterativeImprovement.cycleSummary.rolloutDecision, 'PROMOTE_CANARY_TO_PROD');
  assert.ok(prodOps.iterativeImprovement.cycleSummary.collisionReductionDelta > 0);
  assert.ok(prodOps.failureAnalysis.totalIncidents >= 1);

  const rustData = exportRustTrainingDataset({ algo: 'world_model_mbpo', seed: 42 });
  assert.equal(rustData.mode, 'rl_eval');
  assert.equal(rustData.algorithm, 'world_model_mbpo');
  assert.ok(Array.isArray(rustData.scoringSamples) && rustData.scoringSamples.length >= 10);
  assert.equal(rustData.scoringSamples[0].f.length, 4);
  assert.ok(typeof rustData.scoringSamples[0].y === 'number');
  assert.ok(Array.isArray(rustData.episodes) && rustData.episodes.length >= 20);
});

test('3. Endpoint GET & POST /api/rl bekerja sesuai kontrak dan menolak method lain', async () => {
  const getOverview = await rlHandler.fetch(new Request('https://localhost/api/rl?action=overview'));
  assert.equal(getOverview.status, 200);
  const overviewJson = await getOverview.json();
  assert.deepEqual(overviewJson.algorithms, SUPPORTED_RL_ALGORITHMS);

  const getWm = await rlHandler.fetch(new Request('https://localhost/api/rl?action=world_model&seed=42'));
  assert.equal(getWm.status, 200);
  const wmJson = await getWm.json();
  assert.equal(wmJson.algorithm, 'world_model_mbpo');
  assert.ok(wmJson.sampleEfficiencyComparison.summary.worldModelImaginedSteps > 0);

  const getIm = await rlHandler.fetch(new Request('https://localhost/api/rl?action=imitation&seed=42'));
  assert.equal(getIm.status, 200);
  const imJson = await getIm.json();
  assert.equal(imJson.algorithms.length, 4);

  const getOps = await rlHandler.fetch(new Request('https://localhost/api/rl?action=production_ops&algo=ppo&seed=42'));
  assert.equal(getOps.status, 200);
  const opsJson = await getOps.json();
  assert.equal(opsJson.iterativeImprovement.cycleSummary.rolloutDecision, 'PROMOTE_CANARY_TO_PROD');

  const getPipeline = await rlHandler.fetch(
    new Request('https://localhost/api/rl?action=pipeline&good=16&bad=2&seed=42')
  );
  assert.equal(getPipeline.status, 200);
  const pipeJson = await getPipeline.json();
  assert.equal(pipeJson.status, 'VALIDATED');
  assert.equal(pipeJson.hiddenFromUserViews, true);
  assert.equal(pipeJson.stages.validation.mathBounds.ehrhartValid, true);
  assert.equal(pipeJson.stages.training.modelType, 'LoopedTransformerMini');

  const getTransformer = await rlHandler.fetch(
    new Request('https://localhost/api/rl?action=transformer&f=75,85,65,80')
  );
  assert.equal(getTransformer.status, 200);
  const trJson = await getTransformer.json();
  assert.equal(trJson.modelType, 'LoopedTransformerMini');
  assert.equal(trJson.predictedPolarity, 'good_response');
  assert.ok(trJson.loopsExecuted >= 1 && trJson.loopsExecuted <= 4);

  const getFeedbackBad = await rlHandler.fetch(
    new Request('https://localhost/api/rl?action=feedback&polarity=bad&f=20,30,15,10&score=22')
  );
  assert.equal(getFeedbackBad.status, 200);
  const fbJson = await getFeedbackBad.json();
  assert.equal(fbJson.antiDegradationPassed, true);

  const getTax = await rlHandler.fetch(
    new Request('https://localhost/api/rl?action=taxonomy&labels=person,pen,banana,dog')
  );
  assert.equal(getTax.status, 200);
  const taxJson = await getTax.json();
  assert.equal(taxJson.counts.person, 1);
  assert.equal(taxJson.counts.fruit, 1);

  const postTrain = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'train', algo: 'td_mpc', seed: 42 }),
    })
  );
  assert.equal(postTrain.status, 200);
  const trainJson = await postTrain.json();
  assert.equal(trainJson.algorithm, 'td_mpc');
  assert.ok(trainJson.regressionReport.checks.length >= 3);

  const putRes = await rlHandler.fetch(new Request('https://localhost/api/rl', { method: 'PUT' }));
  assert.equal(putRes.status, 405);
});

test('4. Endpoint GET & POST /api/analyze (Qwen3.8-27b, reasoning, function calling, error handling)', async () => {
  const prevKey = process.env.GROQ_API_KEY;
  const prevModel = process.env.GROQ_MODEL;
  const origFetch = globalThis.fetch;

  try {
    delete process.env.GROQ_API_KEY;
    delete process.env.GROQ_MODEL;

    // GET overview & taxonomy
    const getInfo = await analyzeHandler.fetch(new Request('https://localhost/api/analyze'));
    assert.equal(getInfo.status, 200);
    const infoJson = await getInfo.json();
    assert.equal(infoJson.model, 'qwen/qwen3.8-27b');
    assert.ok(infoJson.tools.includes('classify_object_taxonomy'));
    assert.ok(infoJson.tools.includes('evaluate_rust_bridge'));
    assert.equal(infoJson.security.apiKeyOnClient, false);
    assert.ok(infoJson.metricDefinitions.velocityUnits.browserHandSpeed.includes('norm/frame'));

    // Content-Type selain application/json -> 415
    const wrongCt = await analyzeHandler.fetch(
      new Request('https://localhost/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'text/plain' },
        body: 'invalid',
      })
    );
    assert.equal(wrongCt.status, 415);

    const getTax = await analyzeHandler.fetch(
      new Request('https://localhost/api/analyze?action=taxonomy&labels=person,ballpoint,apple')
    );
    assert.equal(getTax.status, 200);
    const getTaxJson = await getTax.json();
    assert.equal(getTaxJson.taxonomy.counts.fruit, 1);

    // POST tanpa GROQ_API_KEY -> 500
    const missingKeyRes = await analyzeHandler.fetch(
      new Request('https://localhost/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ skor: 72, kelas: ['person', 'ballpoint'] }),
      })
    );
    assert.equal(missingKeyRes.status, 500);

    // PUT -> 405
    const putRes = await analyzeHandler.fetch(new Request('https://localhost/api/analyze', { method: 'PUT' }));
    assert.equal(putRes.status, 405);

    // POST dengan mocked Groq API (2 ronde: tool_calls -> final reasoning + analysis)
    process.env.GROQ_API_KEY = 'mock-groq-key-for-test';
    let round = 0;
    globalThis.fetch = async (url, init) => {
      assert.equal(url, 'https://api.groq.com/openai/v1/chat/completions');
      const sent = JSON.parse(init.body);
      assert.equal(sent.model, 'qwen/qwen3.8-27b');
      assert.equal(sent.reasoning_effort, 'low');
      assert.equal(sent.reasoning_format, 'parsed');

      round += 1;
      if (round === 1) {
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  role: 'assistant',
                  reasoning: 'Memanggil tool taksonomi objek, Readiness Rust, dan Segmentasi Probabilistik.',
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_tax_1',
                      type: 'function',
                      function: {
                        name: 'classify_object_taxonomy',
                        arguments: JSON.stringify({ labels: ['person', 'ballpoint', 'apple'] }),
                      },
                    },
                    {
                      id: 'call_rust_1',
                      type: 'function',
                      function: {
                        name: 'evaluate_rust_bridge',
                        arguments: JSON.stringify({
                          features: [65, 80, 60, 100],
                          weights: [0.35, 0.25, 0.2, 0.2],
                        }),
                      },
                    },
                    {
                      id: 'call_prob_1',
                      type: 'function',
                      function: {
                        name: 'get_probabilistic_seg_and_calibration',
                        arguments: JSON.stringify({ person: 18, hand: 10, motion: 16 }),
                      },
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }

      // Ronde final sengaja tanpa field reasoning untuk memastikan reasoning ronde-0 tetap dipertahankan
      return new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                role: 'assistant',
                content: 'Ringkasan: Aktivitas seimbang. Kekuatan: Interaksi tangan tinggi.',
              },
            },
          ],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    };

    const postOk = await analyzeHandler.fetch(
      new Request('https://localhost/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          fitur: { aktivitas: 65, kehalusan: 80, variasi: 60, tangan: 100 },
          bobot: [0.35, 0.25, 0.2, 0.2],
          skor: 74.75,
          durasi_detik: 10,
          kelas: ['person', 'ballpoint', 'apple'],
          timeline_gerak: [12, 14, 15],
          segRatios: { person: 18, hand: 10, fruit: 5, living: 0, object: 8, motion: 16 },
          deviceProfile: { hardwareConcurrency: 4, deviceMemoryGB: 8 },
        }),
      })
    );
    assert.equal(postOk.status, 200);
    assert.ok(postOk.headers.get('X-RateLimit-Limit'));
    assert.ok(postOk.headers.get('X-Content-Type-Options') === 'nosniff');
    const okJson = await postOk.json();
    assert.equal(okJson.model, 'qwen/qwen3.8-27b');
    assert.equal(okJson.toolCalls.length, 3);
    assert.match(okJson.reasoning, /Segmentasi Probabilistik/);
    assert.match(okJson.analysis, /Ringkasan/);
    assert.equal(okJson.behindTheScenes.modelType, 'LoopedTransformerMini');
    assert.equal(okJson.behindTheScenes.validatedWeights.length, 4);
    assert.equal(okJson.behindTheScenes.rustAiBridge.rustVerified, true);
    assert.equal(okJson.behindTheScenes.triRuntimeHybrid.crossRuntimeParity, true);
    assert.ok(okJson.behindTheScenes.triRuntimeHybrid.predictedNextPattern.tokenLabel.length > 0);
    assert.equal(okJson.behindTheScenes.golangResilienceBridge?.interDataBridge?.bridgeVerified, true);
    assert.equal(okJson.behindTheScenes.golangResilienceBridge?.tokenDegradation?.tier, 'NOMINAL');
    assert.ok(okJson.behindTheScenes.probabilisticSegmentation.classPosteriors.person > 0);
    assert.ok(okJson.behindTheScenes.deviceSupport.loopedTransformerSupported === true);
    assert.ok(!JSON.stringify(okJson).includes('mock-groq-key-for-test'));

    // Uji degradasi token AI (upstream Groq 429) -> Golang menjalankan GC + Retensi + Fallback Deterministik
    const { resetGoResilienceStateForTest } = await import('../lib/bridge/goBridge.js');
    resetGoResilienceStateForTest();
    globalThis.fetch = async () =>
      new Response(JSON.stringify({ error: { message: 'OTPM limit reached for qwen/qwen3.8-27b' } }), {
        status: 429,
        headers: { 'Content-Type': 'application/json', 'retry-after': '8' },
      });
    const degRes = await analyzeHandler.fetch(
      new Request('https://localhost/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '198.51.100.88' },
        body: JSON.stringify({
          fitur: { aktivitas: 58, kehalusan: 84, variasi_objek: 60, aktivitas_tangan: 75 },
          bobot: [0.35, 0.25, 0.2, 0.2],
          skor: 68.4,
          durasi_detik: 8,
          kelas: ['person', 'apple', 'cup'],
          timeline_gerak: [8, 12, 11, 14],
        }),
      })
    );
    assert.equal(degRes.status, 200);
    const degJson = await degRes.json();
    assert.equal(degJson.degradedFallback, true);
    assert.match(degJson.analysis, /Fallback Deterministik/i);
    assert.equal(degJson.behindTheScenes.golangResilienceBridge.tokenDegradation.tier, 'DEGRADED_FALLBACK');
    assert.equal(degJson.behindTheScenes.golangResilienceBridge.garbageCollector.gcTriggered, true);
    resetGoResilienceStateForTest();

    // Rate limiter burst protection pada IP penguji khusus -> 429 + Retry-After
    let hit429 = null;
    for (let attempt = 0; attempt < 7; attempt += 1) {
      const r = await analyzeHandler.fetch(
        new Request('https://localhost/api/analyze', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Forwarded-For': '198.51.100.77',
          },
          body: JSON.stringify({ skor: 72, kelas: ['person'] }),
        })
      );
      if (r.status === 429) {
        hit429 = r;
        break;
      }
    }
    assert.ok(hit429, 'Endpoint Groq wajib mengembalikan 429 saat batas laju terlampaui');
    assert.ok(hit429.headers.get('Retry-After'));
  } finally {
    globalThis.fetch = origFetch;
    if (prevKey === undefined) delete process.env.GROQ_API_KEY;
    else process.env.GROQ_API_KEY = prevKey;
    if (prevModel === undefined) delete process.env.GROQ_MODEL;
    else process.env.GROQ_MODEL = prevModel;
  }
});

test('5. Verifikasi index.html (CDN terkunci, sintaks JS valid, tanpa alert/confirm/prompt atau secret)', async () => {
  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');

  const requiredCdns = [
    '@tensorflow/tfjs@4.22.0',
    '@tensorflow-models/coco-ssd@2.2.3',
    '@mediapipe/hands@0.4.1675469240',
    '@tensorflow-models/mobilenet@2.1.1',
    '@mediapipe/face_mesh@0.4.1633559619',
  ];
  for (const dep of requiredCdns) {
    assert.ok(html.includes(dep), `CDN terkunci wajib ada: ${dep}`);
  }

  for (const featureToken of [
    '<meta name="color-scheme" content="light">',
    'color-scheme: light;',
    'viewport-fit=cover',
    'hamburgerBtn',
    'navDrawer',
    'setNavMenuOpen',
    'syncViewportDimensions',
    '@media (max-height: 520px) and (orientation: landscape)',
    'flipCameraBtn',
    'voiceStudioToggleBtn',
    'voiceStudioCard',
    'slrDatasetSelect',
    'dubRecordBtn',
    'dubPlayCleanBtn',
    'dubDownloadWavBtn',
    'dubTrain9StageBtn',
    'encodeWav16kPcmBlob',
    'mirrorViewBtn',
    '@media (min-width: 1024px)',
    '@media (max-width: 640px)',
    '@media (max-width: 390px)',
    '.studio-card { display: block; }',
    'stageQuickCamBtn',
    'orientationchange',
    'segModeSelect',
    'computeFrameMotionAndSegmentation',
    'syncBackgroundCalibration',
    'probeClientDeviceCapabilities',
    'computeClientProbabilisticSeg',
    'flushRealtimeCameraCapture',
    '/worker/vision-worker.js',
    '/sw.js',
    'exportJsonBtn',
    'exportCsvBtn',
    'exportPdfBtn',
    'unit-norm/frame',
    'unit-norm/detik',
    'analyzeFaceMeshMetrics',
    'analyzeHandFingersAndPosture',
    'updateTemporalPatternRecognizer',
    'multimodalPatternBar',
    'yoloPreprocMeta',
    'yoloSegAnnotations',
    'deepPatternStats',
  ]) {
    assert.ok(html.includes(featureToken), `Fitur UI wajib ada di index.html: ${featureToken}`);
  }

  for (const hiddenToken of [
    'prefers-color-scheme: dark',
    'color-scheme: light dark',
    'Pembobotan Skor',
    'Reset Bobot Default',
    'Infrastruktur RL',
    'Simpan untuk training',
    'Train bobot',
    'rlBenchmarkBtn',
    'rlWorldModelBtn',
    'deviceDimensionSelect',
    'Dimensi Layar:',
    'screenTestBtn',
    'Segmentasi Deterministik, RL',
    'metricsDocsCard',
    'accuracyBenchmarkCard',
    'runBenchmarkBtn',
    'openScreenTestLink',
    'Dokumentasi Metrik:',
    'Benchmark Akurasi &amp; Validasi Jembatan',
    'Utilitas Terpisah:',
    'Posisi Produk:',
    'privacy-note',
  ]) {
    assert.equal(html.includes(hiddenToken), false, `Fitur internal/dark-theme/dihapus dilarang tampil di index.html: ${hiddenToken}`);
  }

  assert.equal(/\b(alert|confirm|prompt)\s*\(/.test(html), false, 'Dilarang memakai alert/confirm/prompt');
  assert.equal(/gsk_[A-Za-z0-9]{10,}/.test(html), false, 'Secret key dilarang muncul di frontend');

  const scriptMatches = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
  assert.ok(scriptMatches.length >= 1, 'Harus ada script utama di index.html');
  for (const match of scriptMatches) {
    assert.doesNotThrow(() => new vm.Script(match[1], { filename: 'index.html' }));
  }

  // Validasi halaman terpisah uji-layar.html (juga light theme only) + Web Worker + Service Worker
  const ujiHtml = await fs.readFile(path.join(ROOT_DIR, 'uji-layar.html'), 'utf8');
  assert.equal(ujiHtml.includes('prefers-color-scheme: dark'), false, 'uji-layar.html wajib light theme only');
  assert.ok(ujiHtml.includes('<meta name="color-scheme" content="light">'));
  for (const colorHex of ['#ff0000', '#00ff00', '#0000ff', '#ffffff', '#000000']) {
    assert.ok(ujiHtml.includes(colorHex), `Warna Uji Layar wajib ada di uji-layar.html: ${colorHex}`);
  }
  const ujiScripts = [...ujiHtml.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
  assert.ok(ujiScripts.length >= 1);
  for (const m of ujiScripts) {
    assert.doesNotThrow(() => new vm.Script(m[1], { filename: 'uji-layar.html' }));
  }

  const workerCode = await fs.readFile(path.join(ROOT_DIR, 'worker', 'vision-worker.js'), 'utf8');
  assert.ok(
    workerCode.includes('motionlens-model-cache-v1') &&
      workerCode.includes('OffscreenCanvas') &&
      workerCode.includes('runFullCoverageSecondaryScan')
  );
  assert.doesNotThrow(() => new vm.Script(workerCode, { filename: 'worker/vision-worker.js' }));

  const swCode = await fs.readFile(path.join(ROOT_DIR, 'sw.js'), 'utf8');
  assert.ok(swCode.includes('motionlens-static-cdn-v1') && swCode.includes('motionlens-shell-v2'));
  assert.doesNotThrow(() => new vm.Script(swCode, { filename: 'sw.js' }));
});

test('6. Verifikasi modul Python analyzer.py (Farneback optical flow JSON)', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ml-py-'));
  const videoPath = path.join(tmpDir, 'synthetic_motion.mp4');
  try {
    const genScript = `
import cv2, numpy as np
out = cv2.VideoWriter(r"${videoPath}", cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (320, 240))
assert out.isOpened()
for i in range(6):
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(img, (40 + i * 25, 120), 22, (0, 255, 0), -1)
    out.write(img)
out.release()
`;
    execFileSync('python', ['-c', genScript], { encoding: 'utf8' });

    const outJson = execFileSync('python', [path.join(ROOT_DIR, 'python', 'analyzer.py'), videoPath], {
      encoding: 'utf8',
    });
    const parsed = JSON.parse(outJson);
    assert.equal(parsed.frames, 6);
    assert.ok(parsed.activity > 0);
    assert.ok(parsed.smoothness >= 0 && parsed.smoothness <= 100);
    assert.equal(parsed.velocity_unit, 'px/frame');

    const bridgePacketJson = execFileSync(
      'python',
      [path.join(ROOT_DIR, 'python', 'analyzer.py'), videoPath, '--bridge-rust'],
      { encoding: 'utf8' }
    );
    const bridgePacket = JSON.parse(bridgePacketJson);
    assert.equal(bridgePacket.mode, 'python_to_training');
    const { runRustBridge } = await import('../lib/bridge/rustBridge.js');
    const bridged = runRustBridge(bridgePacket);
    assert.equal(bridged.validatedFeatures.length, 4);
    assert.ok(bridged.calibratedScore > 0);
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test('7. Verifikasi 10 rumus matematika pre-training, LoopedTransformerMini, anti-degradasi & cache latensi', async () => {
  const { runBehindTheScenesTrainingPipeline, LoopedTransformerMini, computeMathPretrainPriors } = await import(
    '../lib/ml/loopedTransformer.js'
  );

  // Uji kesetaraan good responses vs bad responses pada bobot pre-training
  const highGood = computeMathPretrainPriors({ goodResponses: 30, badResponses: 1 });
  const highBad = computeMathPretrainPriors({ goodResponses: 1, badResponses: 30 });
  assert.ok(highGood.calibratedWeights[0] > highBad.calibratedWeights[0]);
  assert.ok(highBad.calibratedWeights[1] > highGood.calibratedWeights[1]);
  assert.equal(highGood.mathBounds.ehrhartValid, true);
  assert.ok(highGood.mathBounds.cohnElkiesPackingDensity > 0);
  assert.ok(highGood.mathBounds.arithmeticCircuitLowerBound > 100);
  assert.ok(highGood.mathBounds.ramseyTriangleFloor === 384);
  assert.ok(highGood.mathBounds.turanSparsityRatio > 0 && highGood.mathBounds.turanSparsityRatio <= 1);

  const pipe = runBehindTheScenesTrainingPipeline({ goodResponses: 20, badResponses: 2, seed: 42 });
  assert.equal(pipe.status, 'VALIDATED');
  assert.equal(pipe.antiDegradationPassed, true);

  const mini = new LoopedTransformerMini({ seed: 42, maxLoops: 4 });
  const out = mini.forward([80, 88, 70, 85]);
  assert.ok(out.score0to100 > 60);
  assert.equal(out.predictedPolarity, 'good_response');
  assert.ok(out.latencyMs < 50);

  // Verifikasi cache latensi panggilan kedua GET /api/rl?action=benchmark
  const t0 = performance.now();
  await rlHandler.fetch(new Request('https://localhost/api/rl?action=benchmark&seed=42'));
  const cachedElapsedMs = performance.now() - t0;
  assert.ok(cachedElapsedMs < 35, `Expected cached RL response < 35ms, got ${cachedElapsedMs}ms`);
});

test('8. Verifikasi Segmentasi Probabilistik, cek kompatibilitas device, post-training & capture real-time kamera', async () => {
  const { PROBABILISTIC_CLASSES, computeProbabilisticSegmentationSummary } = await import('../lib/ml/probabilisticSeg.js');
  const { probeDeviceSupport } = await import('../lib/ml/loopedTransformer.js');

  assert.equal(PROBABILISTIC_CLASSES.length, 7);
  const seg = computeProbabilisticSegmentationSummary({
    ratiosPct: { person: 22, hand: 12, fruit: 5, living: 0, object: 10, motion: 18 },
    motionIntensity: 18,
    handCount: 1,
  });
  const probSum = Object.values(seg.classPosteriors).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(probSum - 1.0) < 0.02, `Softmax sum harus ~1.0, dapat ${probSum}`);
  assert.ok(seg.normalizedEntropy >= 0 && seg.normalizedEntropy <= 1);
  assert.ok(seg.confidenceMargin >= 0 && seg.confidenceMargin <= 1);

  const constrained = probeDeviceSupport({ hardwareConcurrency: 4, deviceMemoryGB: 7.7 });
  assert.equal(constrained.loopedTransformerSupported, true);
  assert.ok(constrained.supportedMaxLoops <= 4);

  const devRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=device_support'));
  assert.equal(devRes.status, 200);
  const devJson = await devRes.json();
  assert.equal(devJson.loopedTransformerSupported, true);

  const segRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=probabilistic_seg&person=25&hand=10&motion=16'));
  assert.equal(segRes.status, 200);
  const segJson = await segRes.json();
  assert.ok(segJson.classPosteriors.person > 0);

  const capRes = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'camera_capture',
        captureDataset: [
          { f: [68, 84, 60, 100], entropy: 0.42, polarity: 'good', trigger: 'camera_permission_granted' },
          { f: [54, 72, 40, 80], entropy: 0.51, polarity: 'good', trigger: 'realtime_stream' },
        ],
        ratiosPct: { person: 20, hand: 12, fruit: 0, living: 0, object: 8, motion: 16 },
        motionIntensity: 16,
        handCount: 1,
        objectCounts: { person: 1, nonLiving: 1, uniqueCount: 2 },
        faceMetrics: { detected: true, expression: 'Tersenyum / Senang', isBlinking: false, noseCentered: true },
        handMetrics: { handCount: 1, totalExtendedFingers: 5, posture: 'Terbuka Penuh (5 Jari)' },
        gesturePattern: 'Melambai / Osilasi Tangan',
        deviceProfile: { hardwareConcurrency: 4, deviceMemoryGB: 7.7, facingMode: 'environment' },
      }),
    })
  );
  assert.equal(capRes.status, 200);
  const capJson = await capRes.json();
  assert.equal(capJson.capturedAdded, 2);
  assert.equal(capJson.pipelineStatus, 'VALIDATED');
  assert.equal(capJson.triRuntimeHybrid.crossRuntimeParity, true);
  assert.ok(capJson.triRuntimeHybrid.predictedNextPattern.tokenLabel.length > 0);
  assert.equal(capJson.stages.pretraining.anchorWeights.length, 4);
  assert.equal(capJson.stages.training.modelType, 'LoopedTransformerMini');
  assert.ok(capJson.stages.posttraining.calibratedTemperature > 0);
  assert.ok(capJson.stages.posttraining.eceAfter <= capJson.stages.posttraining.eceBefore + 1e-6);
  assert.equal(capJson.stages.posttraining.validatedWeights.length, 4);
  assert.equal(capJson.validatedWeights.length, 4);
});

test('9. Verifikasi Rust Bridge (Python -> Rust -> Training -> AI -> CV), keamanan sensor secret, & Benchmark Akurasi', async () => {
  const { runRustBridge, computeFnv1aDigest } = await import('../lib/bridge/rustBridge.js');
  const { runComprehensiveAccuracyBenchmark } = await import('../lib/benchmark/accuracy.js');
  const { redactSecrets } = await import('../lib/security/rateLimiter.js');

  const pyBridge = runRustBridge({
    mode: 'python_to_training',
    pythonMetrics: { activity: 66, smoothness: 88, frames: 90, mean_flow_magnitude: 3.3 },
    uniqueClassesCount: 4,
    handRatioPct: 80,
  });
  assert.equal(pyBridge.mode, 'python_to_training');
  assert.equal(pyBridge.velocityUnit, 'px/frame');
  assert.equal(pyBridge.validatedFeatures.length, 4);
  assert.match(pyBridge.bridgeDigest, /^fnv1a-[0-9a-f]{8}$/);

  const cvBridge = runRustBridge({
    mode: 'cv_to_scoring',
    cvTelemetry: {
      motionIntensityPct: 14,
      meanMotionDiffPct: 1.4,
      uniqueClassesCount: 4,
      handPresenceRatioPct: 80,
      handSpeedNormPerFrame: 0.025,
    },
  });
  assert.equal(cvBridge.speedUnits.perFrame, 'unit-norm/frame');
  assert.equal(cvBridge.speedUnits.perSecond, 'unit-norm/detik');
  assert.ok(cvBridge.score > 50);

  const aiBridge = runRustBridge({
    mode: 'training_to_ai',
    features: pyBridge.validatedFeatures,
    weights: pyBridge.trainedWeights,
    pythonMetrics: { activity: 66, smoothness: 88, frames: 90, mean_flow_magnitude: 3.3 },
  });
  assert.equal(aiBridge.rustVerified, true);
  assert.equal(aiBridge.pythonFlowConnected, true);
  assert.equal(aiBridge.bridgeDigest, computeFnv1aDigest(aiBridge.featureVector, aiBridge.normalizedWeights));

  const benchRes = await bridgeHandler.fetch(new Request('https://localhost/api/bridge?action=accuracy_benchmark'));
  assert.equal(benchRes.status, 200);
  const benchJson = await benchRes.json();
  assert.ok(benchJson.segmentation.meanPixelAccuracyPct >= 80);
  assert.ok(benchJson.segmentation.meanIoU > 0.7);
  assert.equal(benchJson.scoringAndCrossBridgeParity.scoreMae, 0);
  assert.ok(benchJson.scoringAndCrossBridgeParity.f1Score >= 0.9);

  const postBridgeRes = await bridgeHandler.fetch(
    new Request('https://localhost/api/bridge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'python_to_training',
        pythonMetrics: { activity: 70, smoothness: 85, frames: 60, mean_flow_magnitude: 3.5 },
      }),
    })
  );
  assert.equal(postBridgeRes.status, 200);
  const postBridgeJson = await postBridgeRes.json();
  assert.equal(postBridgeJson.trainingSync.pipelineStatus, 'VALIDATED');

  const directBench = runComprehensiveAccuracyBenchmark();
  assert.equal(directBench.taxonomy.accuracyPct, 100);
  assert.equal(
    redactSecrets(`Err Bearer abcdefghij1234 ${['gsk', 'FakeKeySecret999999'].join('_')}`),
    'Err Bearer [REDACTED] [REDACTED_GROQ_KEY]'
  );
});

test('10. Verifikasi Arsitektur Tri-Runtime: Python/Rust Looped+GPT-4 & Golang Resilience (Latency, Retensi, GC, Fallback, Inter-Data Bridge)', async () => {
  const { runTriRuntimeHybridPipeline } = await import('../lib/bridge/triRuntimeBridge.js');
  const {
    runGoBridge,
    recordAiOutcomeAndCollectGarbage,
    resetGoResilienceStateForTest,
  } = await import('../lib/bridge/goBridge.js');
  const { encodeMultimodalTelemetryToTokens } = await import('../lib/ml/gpt4LoopedHybrid.js');

  resetGoResilienceStateForTest();

  const tokens = encodeMultimodalTelemetryToTokens({
    motionIntensity: 18,
    faceMetrics: { detected: true, expression: 'Tersenyum / Senang', isBlinking: false, noseCentered: true },
    handMetrics: { handCount: 1, totalExtendedFingers: 5, posture: 'Terbuka Penuh (5 Jari)' },
    objectCounts: { fruit: 1, nonLiving: 1, uniqueCount: 3 },
    gesturePattern: 'Melambai / Osilasi Tangan',
  });
  assert.ok(tokens.length >= 6);

  const tri = runTriRuntimeHybridPipeline({
    features: [72, 85, 65, 92],
    patternTokens: tokens,
    maxLoops: 4,
    executePythonSubprocess: true,
  });

  assert.equal(tri.hiddenFromUserViews, true);
  assert.equal(tri.crossRuntimeParity, true);
  assert.equal(tri.runtimes.python.subprocessExecuted, true);
  assert.ok(tri.predictedNextPattern.causalPerplexity > 1);
  assert.equal(tri.predictedNextPattern.topCandidates.length, 3);
  assert.equal(tri.loopedTransformerState.refinedWeights.length, 4);
  assert.match(tri.runtimes.golang.role, /latency.*retensi.*fallback.*garbage collector/i);
  assert.equal(tri.runtimes.golang.tokenDegradationTier, 'NOMINAL');
  assert.match(tri.runtimes.golang.interBridgeDigest, /^go-fnv1a-/);

  // Uji mode CONSERVE + DEGRADED_FALLBACK + Garbage Collector Golang secara langsung
  const conserveGo = runGoBridge({
    mode: 'resilience_bridge',
    features: [72, 85, 65, 92],
    windowTokensUsed: 3200,
    windowBudgetTokens: 5500,
    requestedCompletionTokens: 900,
    rawPayloadChars: 4800,
  });
  assert.equal(conserveGo.tokenDegradation.tier, 'CONSERVE');
  assert.equal(conserveGo.tokenDegradation.recommendedReasoningEffort, 'none');
  assert.ok(conserveGo.garbageCollector.compactedContextChars > 0);
  assert.equal(conserveGo.interDataBridge.bridgeVerified, true);

  recordAiOutcomeAndCollectGarbage({ status: 429, retryAfterSec: 10 });
  const fallbackGo = runGoBridge({
    mode: 'resilience_bridge',
    features: [72, 85, 65, 92],
    upstreamStatus: 429,
    recent429Count: 2,
    classes: ['person', 'apple'],
    forceGc: true,
  });
  assert.equal(fallbackGo.tokenDegradation.tier, 'DEGRADED_FALLBACK');
  assert.equal(fallbackGo.garbageCollector.gcTriggered, true);
  assert.equal(fallbackGo.fallback.active, true);
  assert.match(fallbackGo.fallback.fallbackSummary, /Fallback Deterministik/i);

  resetGoResilienceStateForTest();

  const bridgeTriRes = await bridgeHandler.fetch(new Request('https://localhost/api/bridge?action=tri_runtime_hybrid&motion=19'));
  assert.equal(bridgeTriRes.status, 200);
  const bridgeTriJson = await bridgeTriRes.json();
  assert.equal(bridgeTriJson.crossRuntimeParity, true);

  const bridgeGoRes = await bridgeHandler.fetch(new Request('https://localhost/api/bridge?action=go_resilience&upstreamStatus=429&forceGc=true'));
  assert.equal(bridgeGoRes.status, 200);
  const bridgeGoJson = await bridgeGoRes.json();
  assert.equal(bridgeGoJson.tokenDegradation.tier, 'DEGRADED_FALLBACK');
  assert.equal(bridgeGoJson.fallback.active, true);
  resetGoResilienceStateForTest();
});

test('11. Verifikasi YOLO Ultralytics Pre-Processing, Peningkatan RL & Train-Labelling Segmentasi', async () => {
  const { runYoloPreprocPipeline } = await import('../lib/cv/yoloPreproc.js');
  const { trainPPO, trainSAC, trainVisionSegCalibratorRL } = await import('../lib/rl/algorithms.js');
  const {
    ingestSegmentationLabelSamples,
    trainSegmentationLabelingPipeline,
    resetSegLabelStoreForTest,
  } = await import('../lib/ml/segLabelTrainer.js');

  resetSegLabelStoreForTest();

  // 1. Uji eksekusi langsung Python YOLO Ultralytics pre-processing & contour/polygon auto-labeller
  const pyYolo = runYoloPreprocPipeline(
    { targetSize: 640, claheClipLimit: 2.2 },
    { executePythonSubprocess: true, timeoutMs: 90000 }
  );
  assert.equal(pyYolo.pythonSubprocessExecuted, true);
  assert.equal(pyYolo.preproc.ultralyticsInstalled, true);
  assert.equal(pyYolo.preproc.letterbox.ultralyticsLetterBoxUsed, true);
  assert.deepEqual(pyYolo.preproc.letterbox.targetSize, [640, 640]);
  assert.ok(pyYolo.preproc.preprocQualityScore > 40);
  assert.ok(pyYolo.segmentationLabels.annotationCount >= 1);
  assert.ok(pyYolo.segmentationLabels.yoloSegTxt.length > 10);

  // 2. Uji peningkatan RL (Cosine LR + GAE norm + TD priority + VisionSegCalibrator RL)
  const ppoUp = trainPPO({ seed: 42, episodes: 80 });
  assert.ok(ppoUp.trainingMetrics.rlImprovements.includes('cosine_lr_annealing'));
  const sacUp = trainSAC({ seed: 42, episodes: 80 });
  assert.ok(sacUp.trainingMetrics.rlImprovements.includes('td_priority_weighting'));

  const visionRl = trainVisionSegCalibratorRL({
    seed: 42,
    episodes: 72,
    yoloPreprocMeta: { lumaMean: 78, lumaStd: 29, preprocQualityScore: 81 },
  });
  assert.equal(visionRl.algorithm, 'vision_seg_calibrator_rl');
  assert.ok(visionRl.recommendedParams.optimalConfidenceGate >= 0.18 && visionRl.recommendedParams.optimalConfidenceGate <= 0.55);
  assert.ok(visionRl.trainingMetrics.meanSimulatedIoU > 0.5);

  // 3. Uji Train-Labelling Segmentasi (HUMAN_VERIFIED, AUTO_VERIFIED, NEEDS_REVIEW + split Train/Val + Rust verification)
  const ingestRes = ingestSegmentationLabelSamples({
    samples: [
      {
        id: 's1',
        ratiosPct: { person: 32, hand: 10, fruit: 0, living: 0, object: 6, motion: 18 },
        preprocMeta: { lumaMean: 112, lumaStd: 44 },
        detections: [{ class: 'person', classId: 1, score: 0.91, bbox: [80, 40, 200, 340] }],
        manualLabel: 'person',
      },
      {
        id: 's2',
        ratiosPct: { person: 5, hand: 8, fruit: 26, living: 0, object: 4, motion: 10 },
        preprocMeta: { lumaMean: 120, lumaStd: 46 },
        detections: [{ class: 'apple', classId: 3, score: 0.85, bbox: [240, 180, 90, 90] }],
      },
      {
        id: 's3',
        ratiosPct: { person: 12, hand: 12, fruit: 12, living: 12, object: 12, motion: 12 },
        preprocMeta: { lumaMean: 38, lumaStd: 18 },
      },
    ],
    confidenceThreshold: visionRl.recommendedParams.optimalConfidenceGate,
  });
  assert.equal(ingestRes.ingestedCount, 3);
  assert.ok(ingestRes.countsByStatus.humanVerified >= 1);

  const segTrain = trainSegmentationLabelingPipeline({
    epochs: 16,
    seed: 42,
    rlRecommendedParams: visionRl.recommendedParams,
  });
  assert.equal(segTrain.hiddenFromUserViews, true);
  assert.ok(segTrain.dataset.trainCount >= 4 && segTrain.dataset.valCount >= 2);
  assert.ok(segTrain.trainingMetrics.valPixelAccuracyPct >= 50);
  assert.ok(segTrain.trainingMetrics.valMeanDice > 0.5);
  assert.equal(segTrain.yoloExportFormat.format, 'ultralytics-yolo-seg-txt');
  assert.equal(segTrain.rustVerification.rustVerified, true);

  // 4. Uji API GET /api/rl?action=yolo_preproc, action=seg_labelling, & /api/bridge?action=seg_labelling
  const rlYoloGet = await rlHandler.fetch(new Request('https://localhost/api/rl?action=yolo_preproc&luma=76&std=28'));
  assert.equal(rlYoloGet.status, 200);
  const rlYoloJson = await rlYoloGet.json();
  assert.ok(rlYoloJson.preprocQualityScore > 40);

  const rlSegTrainGet = await rlHandler.fetch(new Request('https://localhost/api/rl?action=seg_labelling&epochs=14&seed=42'));
  assert.equal(rlSegTrainGet.status, 200);
  const rlSegTrainJson = await rlSegTrainGet.json();
  assert.equal(rlSegTrainJson.hiddenFromUserViews, true);
  assert.ok(rlSegTrainJson.segTrainReport.trainingMetrics.valMeanDice > 0.5);

  const bridgeSegGet = await bridgeHandler.fetch(new Request('https://localhost/api/bridge?action=seg_labelling&epochs=14'));
  assert.equal(bridgeSegGet.status, 200);
  const bridgeSegJson = await bridgeSegGet.json();
  assert.equal(bridgeSegJson.segTrainReport.rustVerification.rustVerified, true);

  // Pastikan Worker Web berisi pra-pemrosesan gaya YOLO & anotasi poligon
  const workerCode = await fs.readFile(path.join(ROOT_DIR, 'worker', 'vision-worker.js'), 'utf8');
  assert.ok(workerCode.includes('yoloPreprocMeta') && workerCode.includes('yoloSegAnnotations'));
  resetSegLabelStoreForTest();
});

test('12. Verifikasi Deep Learning (PyTorch SE-Attention & MobileNet Embedding) + Pattern Recognition Tracker & Soft-NMS', async () => {
  const { runDeepPatternDetectionPipeline } = await import('../lib/ml/deepPatternDetector.js');

  const pyDeep = runDeepPatternDetectionPipeline(
    {
      width: 640,
      height: 480,
      handPresent: true,
      facePresent: true,
      motionIntensity: 18,
      preprocQualityScore: 84,
      detections: [
        { class: 'person', score: 0.72, bbox: [100, 50, 220, 380], hits: 4 },
        { class: 'person', score: 0.54, bbox: [106, 55, 212, 372], hits: 1 }, // duplikat IoU tinggi -> harus ditekan Soft-NMS
        { class: 'apple', score: 0.49, bbox: [280, 210, 85, 85], hits: 3, nearHand: true },
        { class: 'cup', score: 0.42, bbox: [420, 260, 70, 95], hits: 2, recoveredByPattern: true },
      ],
    },
    { executePythonSubprocess: true, timeoutMs: 25000 }
  );

  assert.equal(pyDeep.pytorchSubprocessExecuted, true);
  assert.equal(pyDeep.pytorchInstalled, true);
  assert.equal(pyDeep.softNmsSuppressed, 1);
  assert.equal(pyDeep.keptDetections, 3);
  assert.ok(pyDeep.meanDlConfidenceGain > 0);
  assert.ok(pyDeep.cooccurrencePatterns.includes('PERSON_HAND_INTERACTION'));
  assert.ok(pyDeep.cooccurrencePatterns.includes('HAND_OBJECT_MANIPULATION'));

  const rlDeepGet = await rlHandler.fetch(new Request('https://localhost/api/rl?action=deep_pattern&motion=18&hands=1'));
  assert.equal(rlDeepGet.status, 200);
  const rlDeepJson = await rlDeepGet.json();
  assert.ok(rlDeepJson.keptDetections >= 1 && rlDeepJson.cooccurrencePatterns.length >= 1);

  const bridgeDeepGet = await bridgeHandler.fetch(new Request('https://localhost/api/bridge?action=deep_pattern&motion=18&hands=1'));
  assert.equal(bridgeDeepGet.status, 200);
  const bridgeDeepJson = await bridgeDeepGet.json();
  assert.ok(bridgeDeepJson.detections.every((d) => typeof d.dlRefinedScore === 'number'));

  const workerCode = await fs.readFile(path.join(ROOT_DIR, 'worker', 'vision-worker.js'), 'utf8');
  assert.ok(
    workerCode.includes('refineDetectionsWithDeepPatternTracker') &&
      workerCode.includes('extractDeepCropDescriptor') &&
      workerCode.includes('deepPatternStats')
  );
});

test('13. Verifikasi Voice Detection (EN/ID + QC Worker Dialek Jawa/Sunda/Daerah), 6-Stage ML+RL, & Export CSV Humanoid + PyTorch Trainer', async () => {
  const vm = await import('node:vm');
  const { execFileSync } = await import('node:child_process');
  const { screenVoiceWithQcWorker } = await import('../lib/voice/qcVoiceFilter.js');
  const { runVoiceSixStagePipeline, resetVoicePipelineStoreForTest } = await import('../lib/voice/voicePipeline.js');
  const { resetHumanoidCaptureForTest } = await import('../lib/robotics/humanoidCsvLogger.js');

  resetVoicePipelineStoreForTest();
  resetHumanoidCaptureForTest({ seedAnchors: true });

  // 1. QC Worker Screening: EN, ID baku, Jawa, Sunda, Dialek Indonesia, dan penolakan SNR rendah
  const enStop = screenVoiceWithQcWorker({ transcript: 'emergency stop robot now', acoustic: { rms: 0.32, zcr: 0.22, snrDb: 21 } });
  assert.equal(enStop.detectedLanguage, 'en');
  assert.equal(enStop.normalizedIntent, 'EMERGENCY_STOP');
  assert.equal(enStop.allowedForPipeline, true);

  const idStop = screenVoiceWithQcWorker({ transcript: 'hentikan mesin bahaya sekarang', acoustic: { rms: 0.31, zcr: 0.21, snrDb: 20 } });
  assert.equal(idStop.detectedLanguage, 'id');
  assert.equal(idStop.normalizedIntent, 'EMERGENCY_STOP');
  assert.equal(idStop.allowedForPipeline, true);

  const jvChatStrict = screenVoiceWithQcWorker({
    transcript: 'piye kabare sampeyan wis mangan opo durung',
    acoustic: { rms: 0.14, zcr: 0.09, snrDb: 20 },
    strictEnIdOnly: true,
  });
  assert.equal(jvChatStrict.detectedLanguage, 'jv');
  assert.equal(jvChatStrict.qcAction, 'FILTERED_DIALECT_QUARANTINED');
  assert.equal(jvChatStrict.allowedForPipeline, false);

  const jvEmergency = screenVoiceWithQcWorker({
    transcript: 'mandheg ojo maju ana bahaya ning ngarep',
    acoustic: { rms: 0.33, zcr: 0.22, snrDb: 19 },
    strictEnIdOnly: true,
  });
  assert.equal(jvEmergency.detectedLanguage, 'jv');
  assert.equal(jvEmergency.normalizedIntent, 'EMERGENCY_STOP');
  assert.equal(jvEmergency.allowedForPipeline, true);

  const suChatStrict = screenVoiceWithQcWorker({
    transcript: 'kumaha damang urang teh rek ngobrol heula euy',
    acoustic: { rms: 0.13, zcr: 0.09, snrDb: 20 },
    strictEnIdOnly: true,
  });
  assert.equal(suChatStrict.detectedLanguage, 'su');
  assert.equal(suChatStrict.qcAction, 'FILTERED_DIALECT_QUARANTINED');

  const betawiStrict = screenVoiceWithQcWorker({
    transcript: 'gimana sih lu kok kabelnya di situ dong',
    acoustic: { rms: 0.14, zcr: 0.09, snrDb: 20 },
    strictEnIdOnly: true,
  });
  assert.equal(betawiStrict.detectedDialect, 'indonesia-betawi');
  assert.equal(betawiStrict.qcAction, 'FILTERED_DIALECT_QUARANTINED');

  const badAudio = screenVoiceWithQcWorker({ transcript: 'aman lanjut', acoustic: { rms: 0.002, zcr: 0.02, snrDb: 3 } });
  assert.equal(badAudio.qcAction, 'REJECT_AUDIO_QUALITY');
  assert.equal(badAudio.allowedForPipeline, false);

  // 2. Pipeline 6-Tahap Suara: Pre-train -> Label Text -> Train -> Post-training -> Validation -> RL
  const pipe = runVoiceSixStagePipeline({ epochs: 32, rlEpisodes: 36, seed: 42 });
  assert.ok(pipe.stages.pretrain.contrastiveSeparation > 0);
  assert.ok(pipe.stages.labelText.totalSamples >= 25);
  assert.ok(pipe.stages.train.intentFinalLoss <= pipe.stages.train.intentInitialLoss);
  assert.ok(pipe.stages.postTraining.eceAfter <= pipe.stages.postTraining.eceBefore + 1e-6);
  assert.ok(pipe.stages.validation.accuracyPct >= 75);
  assert.ok(pipe.stages.validation.rustVerifiedScore > 50);
  assert.equal(pipe.stages.rl.passed, true);
  const fw = pipe.stages.rl.learnedPolicy.fusionWeights;
  assert.ok(Math.abs(fw.voice + fw.hand + fw.face - 1.0) < 0.01);

  // 3. Uji Endpoint /api/rl pada cold store (voice_qc dipanggil sebelum voice_pipeline, lalu camera_capture + suara -> humanoid_csv)
  resetVoicePipelineStoreForTest();
  const qcRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=voice_qc&text=eureun+ulah+maju'));
  assert.equal(qcRes.status, 200);
  const qcJson = await qcRes.json();
  assert.equal(qcJson.detectedLanguage, 'su');
  assert.equal(qcJson.normalizedIntent, 'EMERGENCY_STOP');

  const pipeAfterQcRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=voice_pipeline&epochs=28&episodes=28'));
  assert.equal(pipeAfterQcRes.status, 200);
  const pipeAfterQcJson = await pipeAfterQcRes.json();
  assert.ok(pipeAfterQcJson.stages.validation.accuracyPct >= 75);
  assert.equal(pipeAfterQcJson.stages.rl.passed, true);

  const camVoiceRes = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'camera_capture',
        captureDataset: [{ f: [68, 84, 60, 100], polarity: 'good', trigger: 'multimodal_voice_test' }],
        ratiosPct: { person: 22, hand: 10, motion: 18 },
        motionIntensity: 18,
        handCount: 1,
        classes: ['person', 'apple'],
        faceMetrics: { detected: true, expression: 'Terkejut / Mulut Terbuka', ear: 0.34, mar: 0.25, noseX: 0.44, noseY: 0.46, noseCentered: true },
        handMetrics: { handCount: 1, speedNormSec: 0.31, extendedFingers: 5, fingerMask: '11111', posture: 'terbuka (5 jari)' },
        gesturePattern: 'Melambai / Osilasi Tangan',
        voiceMetrics: { transcript: 'mandheg ojo maju', acoustic: { rms: 0.32, zcr: 0.22, snrDb: 20 } },
      }),
    })
  );
  assert.equal(camVoiceRes.status, 200);
  const camVoiceJson = await camVoiceRes.json();
  assert.equal(camVoiceJson.voiceQc.detectedLanguage, 'jv');
  assert.ok(camVoiceJson.humanoidCsvStats.rowCount >= 5);

  const csvRes = await rlHandler.fetch(new Request('https://localhost/api/rl?action=humanoid_csv&format=csv'));
  assert.equal(csvRes.status, 200);
  assert.match(csvRes.headers.get('content-type') || '', /text\/csv/);
  const csvText = await csvRes.text();
  assert.ok(csvText.includes('target_arm_speed_scale') && csvText.includes('mandheg ojo maju'));

  // 4. Latih trainer Python Behavior Cloning pada CSV hasil ekspor
  const tmpCsv = path.join(ROOT_DIR, 'tests', '.tmp_humanoid_test.csv');
  await fs.writeFile(tmpCsv, csvText, 'utf8');
  try {
    const pyOut = execFileSync('python', [path.join(ROOT_DIR, 'python', 'humanoid_csv_trainer.py'), tmpCsv], { encoding: 'utf8', timeout: 25000 });
    const pyJson = JSON.parse(pyOut.trim());
    assert.ok(pyJson.rowsLoaded >= 5);
    assert.equal(pyJson.converged, true);
    assert.ok(pyJson.lossFinal <= pyJson.lossInitial);
  } finally {
    await fs.rm(tmpCsv, { force: true });
  }

  // 5. Audit sintaks QC Voice Worker & UI Light-Theme + Tombol CSV Humanoid di index.html
  const qcWorkerSrc = await fs.readFile(path.join(ROOT_DIR, 'worker', 'qc-voice-worker.js'), 'utf8');
  assert.doesNotThrow(() => new vm.Script(qcWorkerSrc, { filename: 'worker/qc-voice-worker.js' }));

  const html = await fs.readFile(path.join(ROOT_DIR, 'index.html'), 'utf8');
  assert.ok(html.includes('voiceMicBtn') && html.includes('exportHumanoidCsvBtn') && html.includes('/worker/qc-voice-worker.js'));
  assert.equal(html.includes('Posisi Produk:'), false);
  const scriptMatch = html.match(/<script>\s*\(\(\)\s*=>\s*\{[\s\S]*?\)\(\);\s*<\/script>/i);
  assert.ok(scriptMatch);
  const innerScript = scriptMatch[0].replace(/^<script>|<\/script>$/gi, '');
  assert.doesNotThrow(() => new vm.Script(innerScript, { filename: 'index.html' }));

  resetVoicePipelineStoreForTest();
  resetHumanoidCaptureForTest({ seedAnchors: false });
});

test('14. Verifikasi 5 Algoritma KV Cache (Ada-KV, DMS 8x, EchoKV, Sim-LLM LSH, KVLink) di Python, JS Parity, Go & Rust Source, dan Endpoint Bridge/Analyze', async () => {
  const { execFileSync } = await import('node:child_process');
  const { runKvCacheSuiteUnified, resetSimLlmEdgeStoreForTest } = await import('../lib/kv/kvCacheSuite.js');
  const { default: analyzeHandler } = await import('../api/analyze.js');

  // 1. Uji eksekusi Python py_service/kv_cache_suite.py & python/kv_cache_suite.py
  const pyOut = execFileSync('python', [path.join(ROOT_DIR, 'python', 'kv_cache_suite.py')], { encoding: 'utf8', timeout: 20000 });
  const pySuite = JSON.parse(pyOut.trim());
  assert.equal(pySuite.runtime, 'python');
  assert.ok(pySuite.adaKv.adaKvLossUpperBound <= pySuite.adaKv.uniformLossUpperBound);
  assert.ok(pySuite.adaKv.lossBoundReductionPct > 0);
  assert.equal(pySuite.dms.trainingStepsCalibrated, 1000);
  assert.equal(pySuite.dms.achievedCompressionRatio, 8);
  assert.ok(pySuite.dms.dmsReasoningRetentionPct > pySuite.dms.trainingFreeReasoningRetentionPct);
  assert.equal(pySuite.echoKv.projectionWeightsAltered, false);
  assert.equal(pySuite.echoKv.fullCacheReversible, true);
  assert.ok(pySuite.echoKv.reconstructionCosineFidelity >= 0.9);
  assert.equal(pySuite.simLlmReuse.cacheHit, true);
  assert.equal(pySuite.simLlmReuse.throughputGainPct, 39.4);
  assert.equal(pySuite.simLlmReuse.memoryReductionPct, 34.6);
  assert.ok(pySuite.kvLink.rawPositionalCollisionsBefore > 0);
  assert.ok(pySuite.kvLink.alignmentErrorAfterRoPE < 1e-6);

  // 2. Uji JS Spec Parity & Endpoint Bridge KV
  resetSimLlmEdgeStoreForTest();
  const jsSuite = runKvCacheSuiteUnified({ taskSummary: 'parity-test' });
  assert.equal(jsSuite.adaKv.method, 'Ada-KV');
  assert.equal(jsSuite.simLlmReuse.cacheHit, true);

  const bridgeKvRes = await bridgeHandler.fetch(new Request('https://localhost/api/bridge?action=kv_benchmark'));
  assert.equal(bridgeKvRes.status, 200);
  const bridgeKvJson = await bridgeKvRes.json();
  assert.equal(bridgeKvJson.dms.achievedCompressionRatio, 8);
  assert.equal(bridgeKvJson.kvLink.method, 'KVLink');

  // 3. Verifikasi file layanan Vercel Go, Rust, Python & vercel.json
  const vJson = JSON.parse(await fs.readFile(path.join(ROOT_DIR, 'vercel.json'), 'utf8'));
  assert.ok(vJson.services.go_api && vJson.services.rust_core && vJson.services.py_cv && vJson.services.web);
  const goAiMain = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'main.go'), 'utf8');
  assert.ok(goAiMain.includes('RunFullKVSuite') && goAiMain.includes('api.groq.com'));
  const rustSrvMain = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'main.rs'), 'utf8');
  assert.ok(rustSrvMain.includes('run_full_kv_suite') && rustSrvMain.includes('fnv1a_digest'));
  const pyFastApiSrc = await fs.readFile(path.join(ROOT_DIR, 'py-service', 'main.py'), 'utf8');
  assert.ok(pyFastApiSrc.includes('/api/py/kv-benchmark') && pyFastApiSrc.includes('run_full_kv_cache_suite'));
  assert.equal(typeof analyzeHandler.fetch, 'function');
});

test('15. Verifikasi Sulih Suara (Voice Dubbing), SLR 36 & SLR 34 + Indonesia + Custom Record, & 9-Tahap Entropy Beban Real-Time', async () => {
  const vm = await import('node:child_process');
  const vmMod = await import('node:vm');
  const { execFileSync } = vm;
  const {
    OPENSLR_CATALOG,
    registerCustomVoiceRecord,
    resetCustomVoiceRecordsForTest,
    searchPublicAndCustomVoiceDatasets,
  } = await import('../lib/voice/slrPublicCatalog.js');
  const {
    computeRealTimeAcousticEntropyMetrics,
    runVoiceNineStagePipeline,
    VOICE_NINE_STAGE_NAMES,
  } = await import('../lib/voice/voiceNineStageEngine.js');

  resetCustomVoiceRecordsForTest();
  assert.equal(VOICE_NINE_STAGE_NAMES.length, 9);
  assert.equal(OPENSLR_CATALOG.SLR36.id, 'SLR36');
  assert.equal(OPENSLR_CATALOG.SLR34.id, 'SLR34');

  // 1. Verifikasi Public Search SLR 36, SLR 34, & Bahasa Indonesia
  const slr36 = searchPublicAndCustomVoiceDatasets({ dataset: 'SLR36', query: 'mesin' });
  assert.ok(slr36.totalMatches >= 1 && slr36.items[0].dataset === 'SLR36');
  const slr34 = searchPublicAndCustomVoiceDatasets({ dataset: 'SLR34', query: 'fonem' });
  assert.ok(slr34.totalMatches >= 1 && slr34.items[0].dataset === 'SLR34');

  // 2. Uji DSP + Matematika Entropy Beban pada sinyal PCM 16 kHz bising (sine + broadband noise)
  const pcm = [];
  for (let i = 0; i < 1024; i += 1) {
    const tone = 0.22 * Math.sin((2 * Math.PI * 540 * i) / 16000);
    const noise = 0.03 * Math.sin(i * 1.93) * Math.cos(i * 0.71);
    pcm.push(tone + noise);
  }
  const dspMetrics = computeRealTimeAcousticEntropyMetrics({ pcmSamples: pcm, noiseAlpha: 1.3 });
  assert.ok(dspMetrics.entropyBebanAfter <= dspMetrics.entropyBebanBefore, 'Entropy Beban harus berkurang setelah Noise SLR');
  assert.ok(dspMetrics.snrAfterDb > dspMetrics.snrBeforeDb && dspMetrics.snrGainDb > 0);
  assert.ok(dspMetrics.splDb >= 40 && dspMetrics.splDb <= 120);
  assert.ok(dspMetrics.clarityScore >= 50 && dspMetrics.clarityScore <= 100);

  // 3. Uji Web Worker real-time DENOISE_AND_SPL_FRAME (latensi rendah)
  const workerSrc = await fs.readFile(path.join(ROOT_DIR, 'worker', 'qc-voice-worker.js'), 'utf8');
  let dspWorkerOut = null;
  const workerCtx = {
    postMessage(msg) {
      if (msg?.type === 'VOICE_DSP_FRAME_RESULT') dspWorkerOut = msg.payload || msg;
    },
  };
  workerCtx.self = workerCtx;
  vmMod.runInNewContext(workerSrc, workerCtx);
  workerCtx.onmessage({ data: { type: 'DENOISE_AND_SPL_FRAME', payload: { samples: pcm.slice(0, 512), noiseAlpha: 1.25 } } });
  assert.ok(dspWorkerOut && dspWorkerOut.cleanedSamples.length === 512);
  assert.ok(dspWorkerOut.entropyBebanAfter <= dspWorkerOut.entropyBebanBefore);
  assert.ok(dspWorkerOut.splDb > 30 && dspWorkerOut.latencyMs < 25);

  // 4. Uji API GET /api/rl?action=slr_search & POST /api/rl voice_custom_record -> 9 tahap
  const slrGet = await rlHandler.fetch(new Request('https://localhost/api/rl?action=slr_search&dataset=SLR36'));
  assert.equal(slrGet.status, 200);
  const slrJson = await slrGet.json();
  assert.ok(slrJson.slr36PreparedCount >= 3 && slrJson.slr34PreparedCount >= 3);

  const customPost = await rlHandler.fetch(
    new Request('https://localhost/api/rl', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'voice_custom_record',
        dataset: 'SLR34',
        transcript: 'sinkronisasi suara bersih bahasa indonesia selesai',
        pcmSamples: pcm.slice(0, 512),
      }),
    })
  );
  assert.equal(customPost.status, 200);
  const customJson = await customPost.json();
  const pipe = customJson.nineStagePipeline;
  assert.equal(customJson.savedRecord.dataset, 'SLR34');
  assert.equal(pipe.stages[1].name, 'data_collection');
  assert.equal(pipe.stages[2].name, 'audio_pretrain_noise_slr');
  assert.equal(pipe.stages[3].name, 'clean_normalization');
  assert.equal(pipe.stages[4].name, 'data_classification');
  assert.equal(pipe.stages[5].name, 'annotation_labelling_synthetic_human_data');
  assert.equal(pipe.stages[6].name, 'finetune_and_embedding');
  assert.equal(pipe.stages[7].name, 'sft_and_rlhf');
  assert.equal(pipe.stages[8].name, 'qc_worker');
  assert.equal(pipe.stages[9].name, 'asr_and_spl_voice_user');
  assert.equal(pipe.stages[5].syntheticProvenanceTag, 'SINTETIS');
  assert.ok(pipe.stages[7].rlhfRewardAfter > pipe.stages[7].rlhfRewardBefore);
  assert.ok(pipe.stages[9].asr.asrConfidence >= 0.6);

  // 5. Verifikasi Python, Rust & Golang module eksekusi nyata / sumber parity
  const pyCheck = `
import json, sys
sys.path.insert(0, 'python')
from voice_9stage_entropy import run_voice_9stage_python, search_public_slr_datasets_python, analyze_intonation_and_topic_python
res = run_voice_9stage_python({'dataset': 'SLR36', 'transcript': 'punten mangga pariksa kaayaan mesin'})
sr = search_public_slr_datasets_python(dataset='SLR34')
tone = analyze_intonation_and_topic_python({'transcript': 'riset algoritma sains kuantum teknologi data', 'f0Contour': [150, 152, 151, 153], 'centroidHz': 2200})
print(json.dumps({'res': res, 'sr': sr, 'tone': tone}))
`;
  const pyParsed = JSON.parse(execFileSync('python', ['-c', pyCheck], { encoding: 'utf8', timeout: 20000 }).trim());
  assert.equal(pyParsed.res.runtime, 'python');
  assert.ok(pyParsed.res.summary.entropyBebanAfter <= pyParsed.res.summary.entropyBebanBefore);
  assert.ok(pyParsed.sr.totalMatches >= 2);
  assert.equal(pyParsed.tone.topicId, 'stem_science_tech');

  const intonApi = await rlHandler.fetch(
    new Request('https://localhost/api/rl?action=voice_intonation_topic&text=undang+konstitusi+hukum+dan+hak+warga+negara+pemilu&f0MeanHz=180&f0StdHz=36')
  );
  assert.equal(intonApi.status, 200);
  const intonJson = await intonApi.json();
  assert.equal(intonJson.classification.predictedTopicId, 'political_law_rights');

  const rustVoiceSrc = await fs.readFile(path.join(ROOT_DIR, 'rust-service', 'src', 'voice_entropy.rs'), 'utf8');
  assert.ok(rustVoiceSrc.includes('run_voice_entropy_9stage_rust') && rustVoiceSrc.includes('compute_weighted_entropy_beban') && rustVoiceSrc.includes('analyze_intonation_and_topic_rust'));
  const goVoiceSrc = await fs.readFile(path.join(ROOT_DIR, 'go-ai', 'voice_ai.go'), 'utf8');
  assert.ok(goVoiceSrc.includes('handleGoVoicePipeline') && goVoiceSrc.includes('handleGoSlrSearch') && goVoiceSrc.includes('classifyIntonationAndTopicGo'));

  resetCustomVoiceRecordsForTest();
});
