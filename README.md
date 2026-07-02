# SCRIBE

Local dictation engine. Audio in → polished text out. No cloud, no telemetry.

Mimics the Wispr Flow / Superwhisper pipeline entirely on-device:
**Whisper ASR → regex filler strip → LLM transcript polish (Ollama)** with
vocabulary injection for names and jargon.

## Requirements

- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) build + a ggml model
- [Ollama](https://ollama.com) running locally with the cleanup model pulled
- Node 18+ (no npm dependencies)

Paths and models are set in `config.json`.

## Run

```
npm start        # → http://localhost:8091
```

## API

### `POST /transcribe`
Body: WAV bytes (16-bit PCM mono, 16 kHz recommended).

| Query / header | Meaning |
|---|---|
| `?clean=auto` (default) | LLM polish runs unless the utterance is short and filler-free |
| `?clean=0` | Skip the LLM — regex-cleaned raw only (fastest) |
| `?clean=force` | Always run the LLM polish |
| `X-Vocab: a,b,c` header | Extra vocabulary terms for this request (merged with `vocab.txt`) |

Response:
```json
{ "raw": "um whats the uh weather", "text": "What's the weather?",
  "cleanupApplied": true, "ms": { "asr": 800, "llm": 900, "total": 1750 } }
```

### `GET /health`
`{ ok, whisper, ollama, model, vocabTerms }`

## The polish pass

The LLM prompt is strict by design: remove fillers, fix punctuation and
capitalization, apply verbal self-corrections ("send it to John — no wait,
Sarah" → "Send it to Sarah."), and **never paraphrase or add content**. If the
output smells wrong (empty, or much longer than the input), Scribe falls back
to the regex-cleaned text. If Ollama is down, transcription still works —
you just get raw Whisper with fillers stripped.

## Vocabulary

`vocab.txt` — one term per line, server-wide. Injected into Whisper's decoder
prompt (biases spelling, no retraining) and into the polish prompt. Clients
add per-request terms with the `X-Vocab` header.

## ASR runtime

Scribe spawns a **persistent `whisper-server`** child on startup (model loads
once — ~3× faster per call than spawning the CLI) and adopts an
already-running one if the port is taken. If the server can't start, it falls
back to per-call `whisper-cli` automatically. Threads are set to
`cores − 2`. Check which mode is active via `/health` → `asrMode`.

## Degradation ladder

1. whisper-server + Ollama up → fast ASR, full polish
2. whisper-server down → per-call whisper-cli (slower, same output)
3. Ollama down → regex-cleaned Whisper output
4. Whisper missing → 500 with a clear error

Consumers: A.V.I.S. (its Brain proxies `/stt` here), or anything that can
POST a WAV.
