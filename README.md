# Musa — Arabic Voice AI Agent

An Arabic-first voice AI agent with persistent memory, multi-provider LLM routing,
multimodal analysis, MCP tools, and production monitoring.
Built by Ahmed Othman.

---

## Architecture

```
Voice Input (Arabic/English)
↓
Whisper STT (Groq)
↓
Safety Guardrails ──→ blocked → instant refusal
↓ safe
Memory Retrieval (mem0)
↓
LangGraph Agent
├── Language Detection
├── Task Classification → LLM Router
│     ├── Groq llama-3.3-70b  (general, fast)
│     └── Gemini 2.5 Flash    (reasoning, vision)
├── Tool Calling (MCP pattern)
│     ├── get_current_time
│     ├── calculate
│     ├── search_web_stub
│     ├── analyze_image_tool
│     └── analyze_document_tool
└── Structured Output (Pydantic)
↓
Memory Save (mem0)
↓
LangSmith Tracing
↓
TTS Response (edge-tts, ar-EG-SalmaNeural)
↓
Voice Output
```

---

## Tech Stack

| Category | Technologies |
|---|---|
| Voice STT | Groq Whisper large-v3 |
| Voice TTS | edge-tts (ar-EG-SalmaNeural) |
| Agent Framework | LangGraph, LangChain |
| LLM — General | Groq llama-3.3-70b-versatile |
| LLM — Vision/Reasoning | Gemini 2.5 Flash |
| Memory | mem0 (local, fastembed) |
| Tools | MCP pattern via LangChain tools |
| Structured Output | Pydantic v2 |
| Observability | LangSmith |
| Safety | Rule-based + LLM guardrails |
| Backend | FastAPI |

---

## CV Skills Demonstrated

| Gap closed | How |
|---|---|
| MCP (Model Context Protocol) | Tool registry follows MCP pattern — agent dynamically selects tools |
| Speech STT/TTS | Groq Whisper (Arabic STT) + edge-tts Egyptian Arabic voice |
| Multimodal / Vision | Gemini Vision for images, PyPDF2 + Gemini for documents |
| LangSmith monitoring | Full trace of every agent run in LangSmith dashboard |
| Structured outputs | Pydantic AgentResponse with confidence, language, follow_up |
| Agent memory (mem0) | Cross-session persistent memory — agent remembers users |
| Multi-provider routing | Groq for speed, Gemini for reasoning — auto-routed by task |
| Guardrails | Two-stage safety: rule-based (0ms) + LLM fallback |

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/musa-agent
cd musa-agent
pip install -r requirements.txt
```

Copy `.env` and fill in your keys:

```
GROQ_API_KEY=        # groq.com — free
GEMINI_API_KEY=      # aistudio.google.com — free
LANGCHAIN_API_KEY=   # smith.langchain.com — free
LANGCHAIN_TRACING_V2=false
LANGCHAIN_PROJECT=musa-agent
```

Mac audio dependencies:
```bash
brew install portaudio ffmpeg
```

---

## Run

Terminal (voice loop):
```bash
python main.py
```

API server:
```bash
uvicorn api.app:app --reload
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Server status + capabilities |
| POST | /chat/ | Text chat with the agent |
| POST | /voice/process | Voice in → voice out (full pipeline) |
| POST | /voice/transcribe | Audio file → transcript only |
| POST | /vision/image | Analyze uploaded image |
| POST | /vision/document | Analyze PDF or text file |

Interactive docs: http://localhost:8000/docs

### Example: chat

```bash
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -d '{"message": "من أنت؟", "user_id": "ahmed", "session_id": "demo"}'
```

### Example: vision/document

```bash
curl -X POST http://localhost:8000/vision/document \
  -F "file=@test_data/sample.txt" \
  -F "language=ar"
```

---

## Project Structure

```
musa-agent/
├── main.py                     # Interactive voice loop
├── .env                        # API keys
├── requirements.txt
├── README.md
│
├── agent/                      # LangGraph core
│   ├── graph.py                # Graph definition + run_agent()
│   ├── nodes.py                # All node functions
│   ├── state.py                # AgentState TypedDict
│   ├── schemas.py              # Pydantic output schemas
│   └── providers.py            # LLM routing (Groq / Gemini)
│
├── api/                        # FastAPI backend
│   ├── app.py
│   └── routes/
│       ├── chat.py             # POST /chat/
│       ├── voice.py            # POST /voice/process, /transcribe
│       └── vision.py           # POST /vision/image, /document
│
├── voice/
│   ├── stt.py                  # Groq Whisper transcription
│   └── tts.py                  # edge-tts synthesis + playback
│
├── vision/
│   ├── image_analyzer.py       # Gemini Vision
│   └── document_analyzer.py   # Gemini document analysis
│
├── memory/
│   └── mem0_store.py           # mem0 local persistence
│
├── tools/
│   └── tool_registry.py        # 5 LangChain tools (MCP pattern)
│
├── safety/
│   └── guardrails.py           # Input/output safety checks
│
├── utils/
│   └── logger.py               # JSONL conversation logger
│
├── logs/
│   └── conversations.jsonl     # Auto-generated turn logs
│
└── test_data/
    └── sample.txt
```

---

## Known Fixes (save others time)

- `llama-3.1-70b-versatile` decommissioned by Groq → use `llama-3.3-70b-versatile`
- `google.generativeai` deprecated → use `google.genai`
- `gemini-1.5-flash` unavailable → use `gemini-2.5-flash`
- mem0 v2 API: `search(filters={"user_id": ...})` not `search(user_id=...)`
- mem0 + fastembed needs explicit `embedding_model_dims: 384` in vector store config
- sentence-transformers conflicts with Python 3.13 → use fastembed instead
- Groq `tool_use_failed` on simple questions → catch and retry without tools
- Gemini returns `content` as `list` not `str` → flatten before string ops
