// Jembatan worker Python OpenCV:
// - Mode lokal: subproses stdin/stdout JSON-lines tanpa membuka port jaringan tak terenkripsi.
// - Mode Vercel Services / remote: HTTP internal ke VISION_INTERNAL_URL bertanda tangan HMAC-SHA256.

import crypto from 'node:crypto';
import { spawn } from 'node:child_process';
import readline from 'node:readline';

export class PythonSensorBridge {
  constructor(
    scriptPath,
    {
      pythonBin = process.env.PYTHON_BIN || 'python',
      timeoutMs = 15000,
      visionServiceUrl = process.env.VISION_INTERNAL_URL || null,
      visionHmacSecret = process.env.VISION_HMAC_SECRET || null,
    } = {}
  ) {
    this.scriptPath = scriptPath;
    this.pythonBin = pythonBin;
    this.timeoutMs = timeoutMs;
    this.visionServiceUrl = visionServiceUrl ? visionServiceUrl.replace(/\/+$/, '') : null;
    this.visionHmacSecret = visionHmacSecret;
    this.proc = null;
    this.pending = new Map();
    this.rl = null;
  }

  start() {
    if (this.visionServiceUrl || this.proc) return;
    this.proc = spawn(this.pythonBin, [this.scriptPath], {
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on('line', (line) => {
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        return;
      }
      const entry = this.pending.get(msg.requestId);
      if (entry) {
        this.pending.delete(msg.requestId);
        clearTimeout(entry.timer);
        entry.resolve(msg);
      }
    });

    this.proc.on('exit', (code) => {
      for (const [id, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(new Error(`Worker Python berhenti tak terduga (kode ${code}).`));
        this.pending.delete(id);
      }
      this.proc = null;
      this.rl = null;
    });
  }

  async sendRemoteHttpCommand(payload) {
    const rawBody = JSON.stringify(payload);
    const timestamp = String(Date.now());
    const headers = {
      'Content-Type': 'application/json',
      'x-vision-timestamp': timestamp,
    };

    if (this.visionHmacSecret) {
      const mac = crypto
        .createHmac('sha256', this.visionHmacSecret)
        .update(`${timestamp}.${rawBody}`)
        .digest('hex');
      headers['x-vision-signature'] = mac;
    }

    const res = await fetch(`${this.visionServiceUrl}/dispatch`, {
      method: 'POST',
      headers,
      body: rawBody,
      signal: AbortSignal.timeout(this.timeoutMs),
    });

    const data = await res.json().catch(() => null);
    if (!res.ok) {
      throw new Error(data?.error || `Layanan Python vision mengembalikan HTTP ${res.status}.`);
    }
    return data;
  }

  sendCommand(payload) {
    if (this.visionServiceUrl) {
      return this.sendRemoteHttpCommand(payload);
    }

    if (!this.proc) {
      this.start();
    }
    const requestId = crypto.randomUUID();
    const message = { ...payload, requestId };

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(requestId);
        reject(new Error('Permintaan ke worker Python melebihi batas waktu.'));
      }, this.timeoutMs);

      this.pending.set(requestId, { resolve, reject, timer });
      this.proc.stdin.write(`${JSON.stringify(message)}\n`, (err) => {
        if (err) {
          this.pending.delete(requestId);
          clearTimeout(timer);
          reject(err);
        }
      });
    });
  }

  async stop() {
    if (!this.proc) return;
    const target = this.proc;
    this.proc = null;
    if (this.rl) {
      this.rl.close();
      this.rl = null;
    }
    target.stdin.end();
    target.kill();
  }
}
