// Service Worker MotionLens: Cache Shell & Aset Pustaka CDN Terkunci (Tanpa Cache Endpoint API)
'use strict';

const STATIC_CACHE_NAME = 'motionlens-static-cdn-v1';
const SHELL_CACHE_NAME = 'motionlens-shell-v2';
const CACHEABLE_CDN_HOSTS = ['cdn.jsdelivr.net', 'storage.googleapis.com', 'tfhub.dev', 'kaggle.com'];

self.addEventListener('install', (event) => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    Promise.all([
      self.caches
        .keys()
        .then((keys) =>
          Promise.all(
            keys
              .filter(
                (k) =>
                  (k.startsWith('motionlens-static-cdn-') && k !== STATIC_CACHE_NAME) ||
                  (k.startsWith('motionlens-shell-') && k !== SHELL_CACHE_NAME)
              )
              .map((k) => self.caches.delete(k))
          )
        ),
      // Hapus shell lama yg sempat tersimpan di cache CDN agar update UI langsung aktif
      self.caches.open(STATIC_CACHE_NAME).then(async (cache) => {
        for (const shellPath of ['/', '/index.html', '/uji-layar.html', '/worker/vision-worker.js', '/worker/qc-voice-worker.js', '/worker/audio-dsp-core.js', '/worker/audio-worklet-processor.js']) {
          try { await cache.delete(shellPath); } catch {}
        }
      }),
    ]).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (!req || req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.pathname.startsWith('/api/')) {
    return;
  }

  const isCdnAsset = CACHEABLE_CDN_HOSTS.some((h) => url.hostname.includes(h));
  const isLocalShell =
    url.origin === self.location.origin &&
    (url.pathname === '/' ||
      url.pathname === '/index.html' ||
      url.pathname === '/uji-layar.html' ||
      url.pathname === '/worker/vision-worker.js' ||
      url.pathname === '/worker/qc-voice-worker.js' ||
      url.pathname === '/worker/audio-dsp-core.js' ||
      url.pathname === '/worker/audio-worklet-processor.js');

  if (!isCdnAsset && !isLocalShell) return;

  if (isLocalShell) {
    // Strategi Network-First untuk UI shell & worker agar pembaruan layout langsung tampil
    event.respondWith(
      self.caches.open(SHELL_CACHE_NAME).then(async (cache) => {
        try {
          const fresh = await fetch(req, { cache: 'no-cache' });
          if (fresh && fresh.ok && fresh.status === 200 && fresh.type !== 'opaque') {
            try {
              await cache.put(req, fresh.clone());
            } catch {}
          }
          return fresh;
        } catch {
          const cached = await cache.match(req);
          if (cached) return cached;
          throw new Error('Network unavailable and shell not cached');
        }
      })
    );
    return;
  }

  event.respondWith(
    self.caches.open(STATIC_CACHE_NAME).then(async (cache) => {
      const cached = await cache.match(req);
      if (cached) return cached;

      const fresh = await fetch(req);
      if (fresh && fresh.ok && fresh.status === 200 && fresh.type !== 'opaque') {
        try {
          await cache.put(req, fresh.clone());
        } catch {}
      }
      return fresh;
    })
  );
});
