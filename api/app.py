from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

load_dotenv()

if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "musa-agent"

from api.routes import chat, voice, vision

app = FastAPI(
    title="Musa Agent API",
    version="1.0.0",
    description="Arabic Voice AI Agent — LangGraph + mem0 + Gemini + Groq",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/chat", tags=["chat"])
app.include_router(voice.router, prefix="/voice", tags=["voice"])
app.include_router(vision.router, prefix="/vision", tags=["vision"])


@app.get("/health")
def health():
    return {
        "status": "ok",
        "agent": "musa",
        "version": "1.0.0",
        "capabilities": ["text", "voice", "vision", "memory", "tools"],
    }
