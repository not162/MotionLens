// Pembatas Laju (Rate Limiter) & Keamanan Endpoint AI (Tanpa Key di Klien + Validasi Ketat)

const WINDOW_STORE = new Map();
const MAX_TRACKED_KEYS = 2000;

export const SECURITY_HEADERS = {
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'X-Frame-Options': 'DENY',
  'Cache-Control': 'no-store',
};

// Menyensor pola API key atau token otorisasi bila sempat muncul di pesan kesalahan hulu
export function redactSecrets(input) {
  return String(input || '')
    .replace(/\bgsk_[A-Za-z0-9_-]{8,}\b/g, '[REDACTED_GROQ_KEY]')
    .replace(/\bBearer\s+[A-Za-z0-9._-]{8,}\b/gi, 'Bearer [REDACTED]');
}

export function extractClientIp(requestOrHeaders) {
  const getter =
    typeof requestOrHeaders?.headers?.get === 'function'
      ? (name) => requestOrHeaders.headers.get(name)
      : (name) => requestOrHeaders?.[name] || requestOrHeaders?.[name.toLowerCase()];

  const forwarded = String(getter('x-forwarded-for') || '').split(',')[0].trim();
  const realIp = String(getter('x-real-ip') || '').trim();
  return forwarded || realIp || 'local-client';
}

function pruneStoreIfNeeded(nowMs) {
  if (WINDOW_STORE.size < MAX_TRACKED_KEYS) return;
  for (const [k, entry] of WINDOW_STORE.entries()) {
    if (nowMs - entry.windowStartMs > 120000) {
      WINDOW_STORE.delete(k);
    }
    if (WINDOW_STORE.size < MAX_TRACKED_KEYS * 0.75) break;
  }
  while (WINDOW_STORE.size >= MAX_TRACKED_KEYS) {
    const oldest = WINDOW_STORE.keys().next().value;
    WINDOW_STORE.delete(oldest);
  }
}

async function checkUpstashRateLimit(key, { maxRequests, windowMs }) {
  const url = (process.env.UPSTASH_REDIS_REST_URL || '').trim().replace(/\/+$/, '');
  const token = (process.env.UPSTASH_REDIS_REST_TOKEN || '').trim();
  if (!url || !token) return null;

  try {
    const redisKey = `ml:rl:${key}`;
    const res = await fetch(`${url}/pipeline`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify([
        ['INCR', redisKey],
        ['PTTL', redisKey],
        ['PEXPIRE', redisKey, windowMs, 'NX'],
      ]),
      signal: AbortSignal.timeout(1500),
    });
    if (!res.ok) return null;
    const data = await res.json();
    const count = Number(data?.[0]?.result ?? 1);
    const ttlMs = Math.max(1000, Number(data?.[1]?.result ?? windowMs));
    return { count, resetEpochSec: Math.ceil((Date.now() + ttlMs) / 1000), store: 'upstash-redis' };
  } catch {
    return null;
  }
}

export async function enforceRateLimit(
  requestOrIp,
  { namespace = 'groq-ai', maxRequests = 12, windowMs = 60000, burstMax = 5, burstWindowMs = 10000 } = {}
) {
  const ip = typeof requestOrIp === 'string' ? requestOrIp : extractClientIp(requestOrIp);
  const key = `${namespace}:${ip}`;
  const nowMs = Date.now();

  const distributed = await checkUpstashRateLimit(key, { maxRequests, windowMs });
  if (distributed) {
    const remaining = Math.max(0, maxRequests - distributed.count);
    const allowed = distributed.count <= maxRequests;
    const retryAfterSec = allowed ? 0 : Math.max(1, distributed.resetEpochSec - Math.floor(nowMs / 1000));
    return {
      allowed,
      limit: maxRequests,
      remaining,
      resetEpochSec: distributed.resetEpochSec,
      retryAfterSec,
      store: distributed.store,
    };
  }

  pruneStoreIfNeeded(nowMs);

  let entry = WINDOW_STORE.get(key);
  if (!entry || nowMs - entry.windowStartMs >= windowMs) {
    entry = {
      windowStartMs: nowMs,
      timestamps: [],
    };
  }
  entry.timestamps = entry.timestamps.filter((t) => nowMs - t < windowMs);
  const burstCount = entry.timestamps.filter((t) => nowMs - t < burstWindowMs).length;
  const resetEpochSec = Math.ceil((entry.windowStartMs + windowMs) / 1000);

  if (entry.timestamps.length >= maxRequests || burstCount >= burstMax) {
    const isBurst = burstCount >= burstMax && entry.timestamps.length < maxRequests;
    const retryAfterSec = isBurst
      ? Math.max(1, Math.ceil(burstWindowMs / 1000))
      : Math.max(1, Math.ceil((entry.windowStartMs + windowMs - nowMs) / 1000));
    WINDOW_STORE.set(key, entry);
    return {
      allowed: false,
      limit: maxRequests,
      remaining: 0,
      resetEpochSec,
      retryAfterSec,
      reason: isBurst ? 'burst_limit_exceeded' : 'window_limit_exceeded',
      store: 'memory-sliding-window',
    };
  }

  entry.timestamps.push(nowMs);
  WINDOW_STORE.set(key, entry);

  return {
    allowed: true,
    limit: maxRequests,
    remaining: Math.max(0, maxRequests - entry.timestamps.length),
    resetEpochSec,
    retryAfterSec: 0,
    store: 'memory-sliding-window',
  };
}

export function buildRateLimitHeaders(rateMeta) {
  if (!rateMeta) return {};
  const headers = {
    'X-RateLimit-Limit': String(rateMeta.limit),
    'X-RateLimit-Remaining': String(rateMeta.remaining),
    'X-RateLimit-Reset': String(rateMeta.resetEpochSec),
  };
  if (!rateMeta.allowed && rateMeta.retryAfterSec) {
    headers['Retry-After'] = String(rateMeta.retryAfterSec);
  }
  return headers;
}
