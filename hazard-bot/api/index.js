// Entrypoint Vercel Serverless Function (Node.js Fluid Compute) untuk API HazardBot.

import { createHazardBotContext } from '../src/server.js';

let cachedContextPromise = null;

function getContext() {
  if (!cachedContextPromise) {
    cachedContextPromise = createHazardBotContext({
      allowGenerateKeys: false,
      allowInitialPolicySign: false,
      useBlobState: true,
    }).catch((err) => {
      cachedContextPromise = null;
      throw err;
    });
  }
  return cachedContextPromise;
}

export default {
  async fetch(request) {
    try {
      const ctx = await getContext();
      return await ctx.handleWebRequest(request);
    } catch (error) {
      console.error('HazardBot init/request error:', error?.message || 'UnknownError');
      return Response.json(
        { error: error?.message || 'Layanan HazardBot gagal diinisialisasi (fail-closed).' },
        { status: 500, headers: { 'Cache-Control': 'no-store' } }
      );
    }
  },
};
