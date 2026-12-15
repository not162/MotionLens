// Entrypoint Service `web` MotionLens di Vercel Services:
// Menyajikan aset frontend statis, Web Workers, Service Worker, serta rute /api/rl & /api/bridge
// sambil mengorkestrasi binding internal ke Go API/AI, Rust Core, dan Python FastAPI.
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import analyzeHandler from './analyze.js';
import bridgeHandler from './bridge.js';
import rlHandler from './rl.js';
import { HTML_CSP_POLICY, OWASP_SECURITY_HEADERS } from '../lib/security/complianceEngine.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

async function serveStaticFile(relPath, contentType, cacheControl = 'no-cache', isHtml = false) {
  const fullPath = path.join(ROOT_DIR, relPath);
  const content = await fs.readFile(fullPath, 'utf8');
  return new Response(content, {
    status: 200,
    headers: {
      'Content-Type': contentType,
      'Cache-Control': cacheControl,
      'X-Content-Type-Options': OWASP_SECURITY_HEADERS['X-Content-Type-Options'],
      'X-Frame-Options': OWASP_SECURITY_HEADERS['X-Frame-Options'],
      'Referrer-Policy': OWASP_SECURITY_HEADERS['Referrer-Policy'],
      'Permissions-Policy': OWASP_SECURITY_HEADERS['Permissions-Policy'],
      'Strict-Transport-Security': OWASP_SECURITY_HEADERS['Strict-Transport-Security'],
      'X-Security-Standards': OWASP_SECURITY_HEADERS['X-Security-Standards'],
      ...(isHtml ? { 'Content-Security-Policy': HTML_CSP_POLICY } : {}),
    },
  });
}

export default {
  async fetch(request) {
    try {
      const url = new URL(request.url, 'http://localhost');
      const pathname = url.pathname;

      if (request.method === 'GET' && (pathname === '/' || pathname === '/index.html')) {
        return await serveStaticFile('index.html', 'text/html; charset=utf-8', 'no-cache', true);
      }
      if (request.method === 'GET' && pathname === '/uji-layar.html') {
        return await serveStaticFile('uji-layar.html', 'text/html; charset=utf-8', 'no-cache', true);
      }
      if (request.method === 'GET' && pathname === '/sw.js') {
        return await serveStaticFile('sw.js', 'application/javascript; charset=utf-8', 'no-cache');
      }
      if (request.method === 'GET' && pathname === '/worker/vision-worker.js') {
        return await serveStaticFile('worker/vision-worker.js', 'application/javascript; charset=utf-8', 'no-cache');
      }
      if (request.method === 'GET' && pathname === '/worker/qc-voice-worker.js') {
        return await serveStaticFile('worker/qc-voice-worker.js', 'application/javascript; charset=utf-8', 'no-cache');
      }
      if (request.method === 'GET' && pathname === '/worker/audio-dsp-core.js') {
        return await serveStaticFile('worker/audio-dsp-core.cjs', 'application/javascript; charset=utf-8', 'no-cache');
      }
      if (request.method === 'GET' && pathname === '/worker/audio-worklet-processor.js') {
        return await serveStaticFile('worker/audio-worklet-processor.js', 'application/javascript; charset=utf-8', 'no-cache');
      }

      if (pathname === '/api/rl' || pathname.startsWith('/api/rl/')) {
        return await rlHandler.fetch(request);
      }
      if (pathname === '/api/bridge' || pathname.startsWith('/api/bridge/')) {
        return await bridgeHandler.fetch(request);
      }
      if (pathname === '/api/analyze' || pathname.startsWith('/api/analyze/')) {
        if (process.env.GO_AI_INTERNAL_URL) {
          try {
            const target = new URL(pathname + url.search, process.env.GO_AI_INTERNAL_URL);
            const init = {
              method: request.method,
              headers: { 'Content-Type': request.headers.get('content-type') || 'application/json' },
              ...(request.method !== 'GET' && request.method !== 'HEAD' ? { body: await request.text() } : {}),
            };
            const resp = await fetch(target, init);
            return new Response(await resp.text(), {
              status: resp.status,
              headers: { 'Content-Type': 'application/json; charset=utf-8', 'X-MotionLens-Backend': 'golang-service' },
            });
          } catch {
            // Fallback bila binding Go belum merespons
          }
        }
        return await analyzeHandler.fetch(request);
      }

      return Response.json({ error: 'Rute tidak ditemukan.' }, { status: 404, headers: OWASP_SECURITY_HEADERS });
    } catch (err) {
      return Response.json({ error: 'Kesalahan internal server.' }, { status: 500, headers: OWASP_SECURITY_HEADERS });
    }
  },
};
