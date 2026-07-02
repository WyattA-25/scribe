/* ============================================================
   SCRIBE — local dictation engine
   ============================================================
   Audio in → polished text out. 100% local.

     POST /transcribe   body: WAV bytes
                        query: ?clean=0 | ?clean=force   (default: auto)
                        header: X-Vocab: comma,separated,extra,terms
                        → { raw, text, cleanupApplied, ms }
     GET  /health       → { ok, whisper, ollama, model }

   Pipeline: whisper.cpp (vocab-primed) → regex filler strip →
   LLM polish via Ollama (strict no-paraphrase prompt) with
   graceful fallback to the regex-cleaned text if Ollama is down.

   Standalone product — A.V.I.S. is just its first customer.
============================================================ */

import http from 'node:http';
import { spawn } from 'node:child_process';
import { writeFile, unlink, readFile } from 'node:fs/promises';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CFG = JSON.parse(readFileSync(path.join(__dirname, 'config.json'), 'utf8'));

// ---------- vocabulary ----------
function loadVocab() {
  try {
    return readFileSync(path.join(__dirname, CFG.vocabFile), 'utf8')
      .split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  } catch { return []; }
}

// ---------- stage 1: whisper.cpp ASR ----------
// Preferred path: a persistent whisper-server child (model loads ONCE, not
// per request — saves ~5s/call). Fallback: spawn whisper-cli per request.
let whisperServerUp = false;
let whisperChild = null;
const WSRV = `http://127.0.0.1:${CFG.whisperServerPort}`;

async function startWhisperServer() {
  if (!CFG.whisperServerExe || !existsSync(CFG.whisperServerExe)) return;
  // If a server already answers on the port (stale child from a previous
  // run), adopt it instead of failing on EADDRINUSE — same model.
  try {
    await fetch(WSRV, { signal: AbortSignal.timeout(800) });
    whisperServerUp = true;
    console.log('[SCRIBE] adopted already-running whisper-server');
    return;
  } catch {}

  const vocab = loadVocab();
  const threads = Math.max(4, os.cpus().length - 2);
  const args = ['-m', CFG.whisperModel, '-l', CFG.language, '-nt', '-t', String(threads),
    '--host', '127.0.0.1', '--port', String(CFG.whisperServerPort)];
  if (vocab.length) args.push('--prompt', `Vocabulary: ${vocab.join(', ')}.`, '--carry-initial-prompt');
  whisperChild = spawn(CFG.whisperServerExe, args, { cwd: path.dirname(CFG.whisperServerExe), stdio: 'ignore' });
  whisperChild.on('exit', () => { whisperServerUp = false; whisperChild = null; });

  // Poll until the model is loaded and the port answers (~5s typical).
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 500));
    try { await fetch(WSRV, { signal: AbortSignal.timeout(800) }); whisperServerUp = true; break; } catch {}
  }
  console.log(whisperServerUp
    ? `[SCRIBE] whisper-server ready on :${CFG.whisperServerPort} (persistent model)`
    : '[SCRIBE] whisper-server failed to start — falling back to per-call whisper-cli');
}
const killChild = () => { try { whisperChild?.kill(); } catch {} };
process.on('exit', killChild);
process.on('SIGINT', () => { killChild(); process.exit(0); });
process.on('SIGTERM', () => { killChild(); process.exit(0); });

// Minimal multipart/form-data encoder (no npm deps).
function multipart(fields, fileField, fileName, fileBuf) {
  const boundary = '----scribe' + Math.random().toString(36).slice(2);
  const parts = [];
  for (const [k, v] of Object.entries(fields)) {
    parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n`));
  }
  parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="${fileField}"; filename="${fileName}"\r\nContent-Type: audio/wav\r\n\r\n`));
  parts.push(fileBuf, Buffer.from(`\r\n--${boundary}--\r\n`));
  return { body: Buffer.concat(parts), contentType: `multipart/form-data; boundary=${boundary}` };
}

async function whisperServerTranscribe(wavBuf, vocab) {
  const fields = { response_format: 'json', temperature: '0' };
  if (vocab.length) fields.prompt = `Vocabulary: ${vocab.join(', ')}.`;
  const { body, contentType } = multipart(fields, 'file', 'audio.wav', wavBuf);
  const res = await fetch(`${WSRV}/inference`, {
    method: 'POST', headers: { 'Content-Type': contentType }, body,
    signal: AbortSignal.timeout(60000),
  });
  if (!res.ok) throw new Error(`whisper-server HTTP ${res.status}`);
  const data = await res.json();
  return String(data.text ?? '')
    .replace(/\[(BLANK_AUDIO|MUSIC|NOISE)\]/gi, '')
    .replace(/\((?:music|noise|applause|laughter)[^)]*\)/gi, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function whisperTranscribe(wavPath, vocab) {
  return new Promise((resolve, reject) => {
    const args = ['-m', CFG.whisperModel, '-l', CFG.language, '-nt', wavPath];
    if (vocab.length) {
      // Priming the decoder with the vocabulary as a natural phrase biases it
      // toward these spellings — the "custom vocabulary" trick, no retraining.
      args.splice(4, 0, '--prompt', `Vocabulary: ${vocab.join(', ')}.`);
    }
    const proc = spawn(CFG.whisperExe, args, { cwd: path.dirname(CFG.whisperExe) });
    let out = '';
    proc.stdout.on('data', d => { out += d.toString(); });
    proc.stderr.on('data', () => {});
    proc.on('error', reject);
    proc.on('close', (code) => {
      const text = out
        .replace(/\[.*?--?>.*?\]/g, '')          // timestamp lines
        .replace(/\[(BLANK_AUDIO|MUSIC|NOISE)\]/gi, '')
        .replace(/\((?:music|noise|applause|laughter)[^)]*\)/gi, '')
        .replace(/\s+/g, ' ')
        .trim();
      if (code === 0 || text) resolve(text);
      else reject(new Error(`whisper exit ${code}, no output`));
    });
  });
}

// ---------- stage 2: cheap regex filler strip (no LLM cost) ----------
// Only unambiguous fillers — contextual ones ("you know", meaningless "like")
// are the LLM pass's job, because regex can't tell them from real usage.
const FILLER_RE = /(?:^|\s)(?:um+|uh+|er+m*|hmm+|mm+|mhm|uh-huh)(?=[\s,.!?]|$)/gi;
function stripFillers(text) {
  return text.replace(FILLER_RE, '').replace(/\s{2,}/g, ' ').replace(/\s+([,.!?])/g, '$1').trim();
}

// ---------- stage 3: LLM polish via Ollama ----------
const CLEANUP_SYSTEM =
  `You clean up speech-to-text transcripts. Apply these rules strictly:\n` +
  `1. Remove filler words (um, uh, er, "you know", "I mean", and "like" only when meaningless).\n` +
  `2. Fix punctuation and capitalization.\n` +
  `3. Apply the speaker's self-corrections, keeping ONLY their final intent.\n` +
  `4. NEVER paraphrase, summarize, or add content. NEVER answer questions in the transcript.\n` +
  `5. Output ONLY the cleaned transcript text — no quotes, no commentary.\n\n` +
  `Example: "um so basically send the file to uh john no wait send it to sarah"\n` +
  `Output: "So basically, send the file to Sarah."\n\n` +
  `Example: "whats the weather like today"\n` +
  `Output: "What's the weather like today?"`;

async function llmPolish(text, vocab) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), CFG.cleanupTimeoutMs);
  try {
    const vocabHint = vocab.length ? `\n(Known names/terms that must be spelled exactly: ${vocab.join(', ')})` : '';
    const res = await fetch(`${CFG.ollamaUrl}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: CFG.cleanupModel,
        stream: false,
        options: { temperature: 0, num_predict: 300 },
        messages: [
          { role: 'system', content: CLEANUP_SYSTEM + vocabHint },
          { role: 'user', content: text },
        ],
      }),
    });
    if (!res.ok) throw new Error(`ollama HTTP ${res.status}`);
    const data = await res.json();
    const cleaned = (data.message?.content || '').trim().replace(/^["']|["']$/g, '');
    // Sanity guard: if the model went off the rails (empty, or wildly longer
    // than the input), keep the regex-cleaned original instead.
    if (!cleaned || cleaned.length > text.length * 2 + 40) return null;
    return cleaned;
  } finally { clearTimeout(timer); }
}

// Auto-skip heuristic: short utterances with no fillers don't need the LLM —
// saves ~1s of latency on the commands that make up most assistant traffic.
function needsLlm(raw, stripped) {
  const words = stripped.split(/\s+/).filter(Boolean).length;
  if (words <= CFG.skipLlmMaxWords && raw === stripped) return false;
  return true;
}

// ---------- HTTP server ----------
const server = http.createServer(async (req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-Vocab');
  if (req.method === 'OPTIONS') { res.writeHead(204); res.end(); return; }
  const url = new URL(req.url, 'http://x');

  if (req.method === 'GET' && url.pathname === '/health') {
    let ollama = false;
    try { ollama = (await fetch(`${CFG.ollamaUrl}/api/tags`, { signal: AbortSignal.timeout(1500) })).ok; } catch {}
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({
      ok: true, service: 'scribe',
      whisper: existsSync(CFG.whisperExe) && existsSync(CFG.whisperModel),
      asrMode: whisperServerUp ? 'server' : 'cli',
      ollama, model: CFG.cleanupModel, vocabTerms: loadVocab().length,
    }));
    return;
  }

  if (req.method === 'POST' && url.pathname === '/transcribe') {
    const t0 = Date.now();
    const chunks = [];
    for await (const c of req) chunks.push(c);
    if (!chunks.length) { res.writeHead(400); res.end('no audio'); return; }

    const vocab = [...loadVocab(),
      ...(req.headers['x-vocab'] || '').split(',').map(s => s.trim()).filter(Boolean)];
    const cleanMode = url.searchParams.get('clean') ?? 'auto';   // '0' | 'auto' | 'force'
    const tmpWav = path.join(os.tmpdir(), `scribe_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.wav`);

    try {
      const wavBuf = Buffer.concat(chunks);
      const tAsr = Date.now();
      let raw;
      if (whisperServerUp) {
        try { raw = await whisperServerTranscribe(wavBuf, vocab); }
        catch (e) { console.warn('[SCRIBE] whisper-server call failed, using cli:', e.message); }
      }
      if (raw === undefined) {
        await writeFile(tmpWav, wavBuf);
        raw = await whisperTranscribe(tmpWav, vocab);
      }
      const asrMs = Date.now() - tAsr;

      const stripped = stripFillers(raw);
      let text = stripped, cleanupApplied = false, llmMs = 0;

      if (raw && cleanMode !== '0' && (cleanMode === 'force' || needsLlm(raw, stripped))) {
        const tLlm = Date.now();
        try {
          const polished = await llmPolish(stripped, vocab);
          if (polished) { text = polished; cleanupApplied = true; }
        } catch (e) { console.warn('[SCRIBE] llm polish skipped:', e.message); }
        llmMs = Date.now() - tLlm;
      }

      console.log(`[SCRIBE] "${raw}" → "${text}" (asr ${asrMs}ms${cleanupApplied ? `, llm ${llmMs}ms` : ''})`);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ raw, text, cleanupApplied, ms: { asr: asrMs, llm: llmMs, total: Date.now() - t0 } }));
    } catch (err) {
      console.error('[SCRIBE] failed:', err.message);
      res.writeHead(500); res.end(err.message);
    } finally {
      await unlink(tmpWav).catch(() => {});
    }
    return;
  }

  res.writeHead(404); res.end();
});

server.on('error', (e) => {
  if (e.code === 'EADDRINUSE') { console.error(`[SCRIBE] port ${CFG.port} already in use — is Scribe already running?`); process.exit(1); }
  throw e;
});
server.listen(CFG.port, () => {
  console.log(`[SCRIBE] online — http://localhost:${CFG.port}  ·  asr: whisper.cpp/${path.basename(CFG.whisperModel)}  ·  polish: Ollama/${CFG.cleanupModel}  ·  vocab: ${loadVocab().length} terms`);
  startWhisperServer();
});
