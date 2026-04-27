from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Literal
import os

TaskType = Literal["general", "reasoning", "vision", "document", "fast", "simple", "complex"]

_GEMINI_TASKS = {"reasoning", "complex", "vision", "document"}


def get_llm(task: TaskType = "general"):
    """
    Route to the best available free LLM based on task type.

    Routing logic:
    - "reasoning" or "complex"  → Gemini 1.5 Flash (stronger reasoning)
    - "vision" or "document"    → Gemini 1.5 Flash (multimodal)
    - "fast" or "simple"        → Groq llama-3.3-70b (fastest)
    - default (general)         → Groq llama-3.3-70b
    Falls back to Groq if GEMINI_API_KEY is not set.
    """
    if task in _GEMINI_TASKS and os.getenv("GEMINI_API_KEY"):
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.7,
        )
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)


def get_structured_llm(schema: type, task: TaskType = "general"):
    """Returns LLM with structured output enforced via .with_structured_output()"""
    llm = get_llm(task=task)
    return llm.with_structured_output(schema)
