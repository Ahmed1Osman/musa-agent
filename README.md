# Musa مُوسى — Arabic Voice AI Agent

> A production-grade Arabic-first voice AI agent with persistent memory, multi-provider LLM routing, multimodal vision analysis, real-time tool calling, and a full REST API.
>
> Built by **Ahmed Othman** — AI Engineer

---

## Live Demo — UI Screenshots

### 💬 Chat — Arabic Conversation

Natural Arabic/English conversation with RTL text rendering, response timing, and quick-prompt shortcuts.

![Chat Tab](docs/screenshots/tab-chat.png)

User asks **"من أنت؟"** → Musa responds in Arabic with full identity and context.
Response time shown under each message. Green status dot confirms the API is live.

---

### 🎙️ Voice — Speak and Get an Audio Response

Full voice pipeline: browser microphone → Groq Whisper STT → LangGraph agent → edge-tts → MP3 playback.

![Voice Tab](docs/screenshots/tab-voice.png)

User speaks **"مرحبا بكم. ما اسمك؟"** → transcript displayed → Musa replies in Arabic and plays the response audio automatically.

---

### 👁️ Vision — Image and Document Analysis

Upload any image or document and get an AI-powered analysis in Arabic or English.

![Vision Tab](docs/screenshots/tab-vision.png)

An Arabic screenshot is uploaded → Musa analyzes it with **Gemini 2.5 Flash** and returns a structured Arabic description with key points.

---

### 🧠 Memory & System Status

Cross-session persistent memory powered by mem0. System health, capability tags, conversation logs, and quick-test panel.

![Memory Tab](docs/screenshots/tab-memory.png)

System status: **ok** · Version: **1.0.0** · Capabilities: text · voice · vision · memory · tools.
Quick-test buttons (`من أنت؟`, `what time is it?`, `calculate 99 * 99`) verify each capability live.

---

## Architecture

```
User Voice / Text Input (Arabic or English)
            │
            ▼
   ┌─────────────────┐
   │  Safety Check   │ ← Rule-based (0ms) + LLM fallback
   └────────┬────────┘
            │ safe
            ▼
   ┌─────────────────┐
   │ Memory Retrieve │ ← mem0 local vector store (fastembed)
   └────────┬────────┘
            │
            ▼
   ┌─────────────────────────────────────┐
   │           LangGraph Agent           │
   │                                     │
   │  detect_language → detect_task      │
   │         │                           │
   │         ▼                           │
   │    LLM Router                       │
   │   ├─ Groq llama-3.3-70b  (general) │
   │   └─ Gemini 2.5 Flash  (reasoning) │
   │         │                           │
   │         ▼                           │
   │    Tool Calling (MCP pattern)       │
   │   ├─ get_current_time              │
   │   ├─ calculate                     │
   │   ├─ search_web_stub               │
   │   ├─ analyze_image_tool            │
   │   └─ analyze_document_tool         │
   │         │                           │
   │         ▼                           │
   │  Structured Output (Pydantic v2)    │
   └────────┬────────────────────────────┘
            │
            ▼
   ┌─────────────────┐
   │  Memory Save    │ ← Persists to disk across sessions
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │ LangSmith Trace │ ← Full run visibility (optional)
   └────────┬────────┘
            │
            ▼
   TTS Response (edge-tts — ar-EG-SalmaNeural)
            │
            ▼
       Voice Output / Chat Bubble / API Response
```

---

## Tech Stack

| Category | Technology | Details |
|---|---|---|
| **Agent Framework** | LangGraph + LangChain | Stateful multi-node graph with conditional routing |
| **LLM — General / Fast** | Groq `llama-3.3-70b-versatile` | Sub-2s responses, tool calling, Arabic support |
| **LLM — Vision / Reasoning** | Google `gemini-2.5-flash` | Multimodal image + document analysis |
| **Voice STT** | Groq Whisper `large-v3` | Arabic + English transcription from microphone |
| **Voice TTS** | edge-tts `ar-EG-SalmaNeural` | Egyptian Arabic neural voice, free, no API key |
| **Memory** | mem0 + fastembed (local) | Cross-session persistent memory, ONNX embeddings, no cloud |
| **Vector Store** | Qdrant (local, on-disk) | 384-dim vectors, BAAI/bge-small-en-v1.5 embeddings |
| **Structured Output** | Pydantic v2 `AgentResponse` | Typed schema: answer, language, confidence, follow_up |
| **Safety** | Rule-based + LLM guardrails | Blocks harmful inputs before any LLM call |
| **Observability** | LangSmith | Full trace per run: nodes, tools, latency, tokens |
| **Logging** | JSONL file logger | Every turn: timestamp, user_id, input, response, elapsed |
| **Backend API** | FastAPI + Uvicorn | REST API with auto-docs at `/docs` |
| **Frontend UI** | Vanilla HTML/CSS/JS | Single file, no build step, 4 tabs, dark theme |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server status, version, and capabilities |
| `POST` | `/chat/` | Text message → agent response (JSON) |
| `POST` | `/voice/process` | Audio upload → STT → agent → TTS → MP3 response |
| `POST` | `/voice/transcribe` | Audio upload → transcript only (no agent) |
| `POST` | `/vision/image` | Image upload → Gemini vision analysis |
| `POST` | `/vision/document` | PDF/TXT/MD upload → summary + key points |

Interactive API docs: **http://localhost:8000/docs**

### Example — Chat Request

```bash
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -d '{"message": "ما هي عاصمة مصر؟", "user_id": "ahmed", "session_id": "demo"}'
```

```json
{
  "response": "عاصمة مصر هي القاهرة.",
  "user_id": "ahmed",
  "session_id": "demo",
  "elapsed_seconds": 1.34,
  "was_safe": true
}
```

### Example — Vision / Document

```bash
curl -X POST http://localhost:8000/vision/document \
  -F "file=@report.pdf" \
  -F "question=ما أهم النقاط في هذا التقرير؟" \
  -F "language=ar"
```

---

## Project Structure

```
musa-agent/
│
├── main.py                     # Interactive CLI voice loop
├── .env                        # API keys (not committed)
├── requirements.txt
│
├── agent/                      # LangGraph core
│   ├── graph.py                # Graph wiring + run_agent()
│   ├── nodes.py                # All node functions (safety → memory → LLM → tools → format)
│   ├── state.py                # AgentState TypedDict
│   ├── schemas.py              # Pydantic AgentResponse schema
│   └── providers.py            # LLM routing: Groq / Gemini
│
├── api/                        # FastAPI backend
│   ├── app.py                  # App init, CORS, router mounts
│   └── routes/
│       ├── chat.py             # POST /chat/
│       ├── voice.py            # POST /voice/process, /transcribe
│       └── vision.py           # POST /vision/image, /document
│
├── voice/
│   ├── stt.py                  # Groq Whisper transcription
│   └── tts.py                  # edge-tts synthesis (async-safe for FastAPI)
│
├── vision/
│   ├── image_analyzer.py       # Gemini Vision with model fallback chain
│   └── document_analyzer.py   # Gemini document analysis with model fallback chain
│
├── memory/
│   └── mem0_store.py           # mem0 local persistence (fastembed, 384-dim)
│
├── tools/
│   └── tool_registry.py        # 5 LangChain tools following MCP pattern
│
├── safety/
│   └── guardrails.py           # Two-stage input + output safety
│
├── utils/
│   └── logger.py               # JSONL turn logger
│
├── ui/
│   └── index.html              # Single-file frontend — 4 tabs, no build step
│
├── docs/
│   └── screenshots/            # UI screenshots
│
├── logs/
│   └── conversations.jsonl     # Auto-generated (gitignored)
│
└── test_data/
    └── sample.txt
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/musa-agent
cd musa-agent
pip install -r requirements.txt
```

### 2. Mac audio dependencies

```bash
brew install portaudio ffmpeg
```

### 3. Configure API keys

Edit `.env`:

```env
GROQ_API_KEY=        # Free at groq.com — used for LLM + Whisper STT
GEMINI_API_KEY=      # Free at aistudio.google.com — used for vision + reasoning
LANGCHAIN_API_KEY=   # Free at smith.langchain.com — optional, enables LangSmith tracing
LANGCHAIN_TRACING_V2=false
LANGCHAIN_PROJECT=musa-agent
```

---

## Run

**CLI mode** (interactive voice loop):
```bash
python main.py
```

**API + UI mode**:
```bash
# Terminal 1 — start the backend
uvicorn api.app:app --reload

# Terminal 2 — open the UI
open ui/index.html
```

---

## Skills Demonstrated

| Skill | Implementation |
|---|---|
| **Arabic NLP** | Full Arabic STT (Whisper), TTS (Egyptian Arabic voice), RTL rendering, language auto-detection |
| **LangGraph agents** | Multi-node stateful graph with conditional edges, tool loops, memory injection |
| **MCP tool pattern** | 5 tools registered and dynamically selected by the LLM at runtime |
| **Multi-provider LLM routing** | Task classifier routes to Groq (fast) or Gemini (reasoning/vision) automatically |
| **Persistent memory (mem0)** | Cross-session user memory — agent recalls facts from previous conversations |
| **Multimodal vision** | Gemini Vision for image analysis; PyPDF2 + Gemini for document understanding |
| **Structured outputs** | Pydantic `AgentResponse` model — typed answer, confidence score, follow-up suggestion |
| **Production safety** | Two-stage guardrails: instant rule-based block (0ms) + LLM verification for edge cases |
| **LangSmith monitoring** | Per-run traces with node-level latency, tool calls, and token usage |
| **FastAPI REST API** | Full async API with 6 endpoints, Pydantic request/response models, auto docs |
| **Async-safe TTS** | `asyncio` context detection — runs correctly inside FastAPI event loop and CLI |

---

## Known Fixes

These issues were encountered during build and are documented to save future engineers time:

| Issue | Fix |
|---|---|
| `llama-3.1-70b-versatile` decommissioned by Groq | Use `llama-3.3-70b-versatile` |
| `google.generativeai` deprecated | Use `google.genai` (already installed via `mem0ai`) |
| `gemini-1.5-flash` not available on new keys | Probe available models; `gemini-2.5-flash` works |
| Gemini returns 503 on high demand | Added 5-model fallback chain in both vision modules |
| mem0 v2 API changed | `search(filters={"user_id": ...})` — not `search(user_id=...)` |
| mem0 defaults Qdrant to 1536-dim (OpenAI) | Set `embedding_model_dims: 384` explicitly in vector store config |
| `sentence-transformers` fails on Python 3.13 | Use `fastembed` (ONNX-based, no PyTorch dependency) |
| `asyncio.run()` fails inside FastAPI | Detect running loop; delegate to `ThreadPoolExecutor` when inside FastAPI |
| Arabic text in HTTP response headers crashes h11 | Base64-encode header values; decode with `atob()` + `TextDecoder` in browser |
| Groq generates malformed tool calls for simple questions | Catch `tool_use_failed` error and retry without tools |
| Gemini returns `content` as `list` not `str` | Flatten list parts to string before processing |

---

## License

MIT — free to use, modify, and distribute.
