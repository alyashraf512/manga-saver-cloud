import express from 'express';
import multer from 'multer';
import puppeteer from 'puppeteer-core';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = parseInt(process.env.PORT || '7860', 10);
const TOKEN = (process.env.TOKEN || '').trim();
const POOL_SIZE = Math.min(3, Math.max(1, parseInt(process.env.POOL_SIZE || '2', 10)));
const MAX_QUEUE = 12;

const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 12 * 1024 * 1024, files: 4 } });

// Serve local assets inside Chromium so zero external CDN calls happen during OCR
const ocrHtml = fs.readFileSync(path.join(__dirname, 'ocr.html'), 'utf8');
const tessMin = fs.readFileSync(path.join(__dirname, 'node_modules/tesseract.js/dist/tesseract.min.js'));
const workerMin = fs.readFileSync(path.join(__dirname, 'node_modules/tesseract.js/dist/worker.min.js'));
const coreDir = path.join(__dirname, 'node_modules/tesseract.js-core');

app.get('/__local/ocr.html', (_req, res) => res.type('text/html').send(ocrHtml.split('__SRV_TOKEN__').join(TOKEN)));
app.get('/__local/ocr/tesseract.min.js', (_req, res) => res.type('application/javascript').send(tessMin));
app.get('/__local/ocr/worker.min.js', (_req, res) => res.type('application/javascript').send(workerMin));
app.get('/__local/ocr/:file', (req, res) => {
  const safe = path.basename(req.params.file);
  const full = path.join(coreDir, safe);
  if (!fs.existsSync(full)) return res.sendStatus(404);
  res.type(safe.endsWith('.wasm') ? 'application/wasm' : 'application/javascript').sendFile(full);
});
app.get('/__local/tessdata/:file', (req, res) => {
  const safe = path.basename(req.params.file);
  const full = path.join(__dirname, 'tessdata', safe);
  if (!fs.existsSync(full)) return res.sendStatus(404);
  res.type('application/octet-stream').sendFile(full);
});

// Browser & Tab Pool
let browser = null;
const workers = []; // { id, page, busy, jobs }
const waitQueue = [];

async function createWorker(id) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 1800, deviceScaleFactor: 1 });
  page.on('pageerror', () => {});
  await page.goto(`http://127.0.0.1:${PORT}/__local/ocr.html`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForFunction(() => Boolean(window.TR && window.TR.runCloud), { timeout: 20000 });
  return { id, page, busy: false, jobs: 0 };
}

async function initPool() {
  browser = await puppeteer.launch({
    executablePath: process.env.PUPPETEER_EXECUTABLE_PATH || '/usr/bin/chromium',
    headless: 'new',
    args: [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--disable-dev-shm-usage',
      '--disable-gpu',
      '--no-first-run',
      '--no-zygote'
    ]
  });
  for (let i = 0; i < POOL_SIZE; i++) {
    workers.push(await createWorker(i));
  }
}

function acquireWorker() {
  const free = workers.find(w => !w.busy);
  if (free) {
    free.busy = true;
    return Promise.resolve(free);
  }
  if (waitQueue.length >= MAX_QUEUE) return Promise.resolve(null);
  return new Promise(resolve => waitQueue.push(resolve));
}

function releaseWorker(w) {
  w.jobs++;
  const next = waitQueue.shift();
  if (next) {
    next(w);
  } else {
    w.busy = false;
  }
}

async function recycleWorker(w) {
  try { await w.page.close(); } catch {}
  const idx = workers.indexOf(w);
  const fresh = await createWorker(w.id);
  if (idx >= 0) workers[idx] = fresh;
  releaseWorker(fresh);
}

// Server-side translation with provider chain (gtx -> MyMemory)
async function trGemini(texts, sl) {
  const key = (process.env.GEMINI_KEY || '').trim();
  if (!key) throw new Error('no GEMINI_KEY');
  const numbered = texts.map((t, i) => (i + 1) + '. ' + t).join('\n');
  const prompt = 'Translate each numbered webtoon speech-bubble text below from ' + sl +
    ' to Arabic. Return ONLY a JSON array of ' + texts.length +
    ' strings in the same order, no numbering, no commentary. Keep character names as-is.\n\n' + numbered;
  const ctrl = new AbortController();
  const to = setTimeout(() => ctrl.abort(), 30000);
  try {
    const r = await fetch('https://generativelanguage.googleapis.com/v1beta/models/' + (process.env.GEMINI_MODEL || 'gemini-flash-lite-latest') + ':generateContent?key=' + key, {
      method: 'POST',
      signal: ctrl.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.2 }
      })
    });
    if (!r.ok) throw new Error('gemini ' + r.status + ' ' + (await r.text()).slice(0, 120));
    const j = await r.json();
    let txt = (((j.candidates || [])[0] || {}).content || {}).parts;
    txt = txt && txt[0] && txt[0].text ? txt[0].text : '';
    txt = txt.replace(/```json|```/g, '').trim();
    const arr = JSON.parse(txt.slice(txt.indexOf('['), txt.lastIndexOf(']') + 1));
    if (!Array.isArray(arr) || arr.length !== texts.length) throw new Error('gemini count mismatch');
    return arr.map(String);
  } finally { clearTimeout(to); }
}

async function trGtxOne(text, sl) {
  const u = 'https://translate.googleapis.com/translate_a/single?client=gtx&sl=' +
    encodeURIComponent(sl) + '&tl=ar&dt=t&q=' + encodeURIComponent(text);
  const ctrl = new AbortController();
  const to = setTimeout(() => ctrl.abort(), 15000);
  try {
    const r = await fetch(u, { signal: ctrl.signal, headers: { 'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36' } });
    if (!r.ok) throw new Error('gtx ' + r.status);
    const j = await r.json();
    if (!Array.isArray(j) || !Array.isArray(j[0])) throw new Error('gtx bad shape');
    return j[0].map(s => s[0]).join('');
  } finally { clearTimeout(to); }
}

async function trMyMemory(text, sl) {
  const u = 'https://api.mymemory.translated.net/get?q=' + encodeURIComponent(text) +
    '&langpair=' + encodeURIComponent(sl + '|ar');
  const ctrl = new AbortController();
  const to = setTimeout(() => ctrl.abort(), 15000);
  try {
    const r = await fetch(u, { signal: ctrl.signal });
    if (!r.ok) throw new Error('mm ' + r.status);
    const j = await r.json();
    const t = j && j.responseData && j.responseData.translatedText;
    if (!t || /MYMEMORY WARNING|QUERY LENGTH LIMIT|INVALID/i.test(t)) throw new Error('mm bad');
    return t;
  } finally { clearTimeout(to); }
}

app.post('/translate', checkAuth, express.json({ limit: '1mb' }), async (req, res) => {
  const texts = Array.isArray(req.body && req.body.texts) ? req.body.texts.slice(0, 40).map(String) : [];
  const sl = ['en', 'ja', 'ko', 'zh', 'es'].includes(req.body && req.body.sl) ? req.body.sl : 'en';
  if (!texts.length) return res.json({ translations: [] });
  try {
    const tr = await trGemini(texts, sl);
    return res.json({ translations: tr, provider: 'gemini' });
  } catch (e) {
    console.log('gemini unavailable:', e.message);
  }
  const results = await Promise.all(texts.map(async (t) => {
    try { return await trGtxOne(t, sl); } catch (e) { return null; }
  }));
  if (results.every(t => typeof t === 'string')) {
    return res.json({ translations: results, provider: 'gtx' });
  }
  console.log('gtx partial/total failure, falling back to mymemory');
  const out = [];
  for (let i = 0; i < texts.length; i++) {
    if (typeof results[i] === 'string') { out.push(results[i]); continue; }
    try { out.push(await trMyMemory(texts[i], sl)); }
    catch (e) { out.push(''); }
  }
  res.json({ translations: out, provider: 'mixed' });
});

// Auth Middleware
function checkAuth(req, res, next) {
  if (!TOKEN) return res.status(500).json({ error: 'Server TOKEN not configured' });
  const got = (req.headers['x-token'] || '').trim();
  if (got !== TOKEN) return res.status(401).json({ error: 'Unauthorized' });
  next();
}

// Health check
app.get('/health', (_req, res) => {
  const busy = workers.filter(w => w.busy).length;
  res.json({ ok: true, pool: workers.length, busy, queued: waitQueue.length, version: '1' });
});

// Diagnostics: full pipeline probe with captured texts (POST raw image like /page)
app.get('/diag-gtx', checkAuth, async (req, res) => {
  const worker = await acquireWorker();
  if (!worker) return res.status(429).json({ error: 'busy' });
  try {
    const r = await worker.page.evaluate(async () => {
      const out = {};
      const urls = [
        ['gtx', 'https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=ar&dt=t&q=hello%20world'],
        ['clients5', 'https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl=en&tl=ar&q=hello'],
        ['geminiApi', 'https://generativelanguage.googleapis.com/v1beta/models?key=invalid']
      ];
      for (const [name, url] of urls) {
        try {
          const f = await fetch(url);
          const t = await f.text();
          out[name] = { status: f.status, body: t.slice(0, 200) };
        } catch (e) { out[name] = { err: String(e) }; }
      }
      return out;
    });
    releaseWorker(worker);
    res.json(r);
  } catch (e) {
    recycleWorker(worker).catch(() => {});
    res.status(500).json({ error: String(e && e.message || e) });
  }
});

app.post('/diag' , checkAuth, express.raw({ type: 'image/*', limit: '12mb' }), async (req, res) => {
  if (!Buffer.isBuffer(req.body) || req.body.length < 100) return res.status(400).json({ error: 'Invalid image payload' });
  const worker = await acquireWorker();
  if (!worker) return res.status(429).json({ error: 'busy' });
  try {
    const r = await worker.page.evaluate(async (imgB64) => {
      const captured = [];
      const origBatch = window.translateBatch;
      window.translateBatch = async (texts, sl) => { captured.push.apply(captured, texts); return origBatch(texts, sl); };
      let err = null, res2 = null;
      try { res2 = await window.TR.runCloud(imgB64, 'en'); } catch (e) { err = String(e && e.message || e); }
      return { captured: captured, err: err, n: res2 && res2.n, leftover: res2 && res2.leftover };
    }, req.body.toString('base64'));
    releaseWorker(worker);
    res.json(r);
  } catch (e) {
    recycleWorker(worker).catch(() => {});
    res.status(500).json({ error: String(e && e.message || e) });
  }
});

// Single page processing
async function processBuffer(buf, srcLang) {
  const worker = await acquireWorker();
  if (!worker) {
    const err = new Error('Server busy');
    err.status = 429;
    throw err;
  }
  const t0 = Date.now();
  const b64 = buf.toString('base64');
  try {
    const result = await Promise.race([
      worker.page.evaluate(
        (imgB64, lang) => window.TR.runCloud(imgB64, lang),
        b64,
        srcLang
      ),
      new Promise((_, rej) => setTimeout(() => rej(new Error('Page OCR timeout')), 75000))
    ]);
    const sec = ((Date.now() - t0) / 1000).toFixed(2);
    if (worker.jobs >= 80) {
      recycleWorker(worker).catch(() => {});
    } else {
      releaseWorker(worker);
    }
    return { ...result, sec };
  } catch (err) {
    recycleWorker(worker).catch(() => {});
    throw err;
  }
}

app.post('/page', checkAuth, express.raw({ type: 'image/*', limit: '12mb' }), async (req, res) => {
  if (!Buffer.isBuffer(req.body) || req.body.length < 100) {
    return res.status(400).json({ error: 'Invalid image payload' });
  }
  const src = ['en', 'ja', 'ko', 'zh', 'es'].includes(req.query.src) ? req.query.src : 'en';
  try {
    const out = await processBuffer(req.body, src);
    res.set('x-bubbles', String(out.n || 0));
    res.set('x-leftover', String(out.leftover || 0));
    res.set('x-seconds', String(out.sec));
    if (!out.n || !out.img) {
      return res.status(204).end();
    }
    const jpeg = Buffer.from(out.img, 'base64');
    res.type('image/jpeg').status(200).send(jpeg);
  } catch (err) {
    if (err.status === 429) {
      res.set('Retry-After', '3');
      return res.status(429).json({ error: 'Busy' });
    }
    res.status(500).json({ error: 'Processing failed' });
  }
});

// Optional batch endpoint (up to 4 pages)
app.post('/pages', checkAuth, upload.array('pages', 4), async (req, res) => {
  if (!req.files || !req.files.length) return res.status(400).json({ error: 'No pages uploaded' });
  const src = ['en', 'ja', 'ko', 'zh', 'es'].includes(req.query.src) ? req.query.src : 'en';
  try {
    const results = await Promise.all(req.files.map(async (f, idx) => {
      const r = await processBuffer(f.buffer, src);
      return { index: idx, bubbles: r.n || 0, leftover: r.leftover || 0, seconds: r.sec, img: r.img || null };
    }));
    res.json({ results });
  } catch (err) {
    if (err.status === 429) {
      res.set('Retry-After', '4');
      return res.status(429).json({ error: 'Busy' });
    }
    res.status(500).json({ error: 'Batch failed' });
  }
});

app.listen(PORT, '0.0.0.0', async () => {
  await initPool();
  console.log(`Manga Saver OCR server listening on :${PORT} (pool=${POOL_SIZE})`);
});


