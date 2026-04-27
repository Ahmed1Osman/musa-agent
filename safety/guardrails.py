from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import Literal
import os


class SafetyResult(BaseModel):
    is_safe: bool
    reason: str
    category: Literal["safe", "harmful", "off_topic", "unclear"]


BLOCKED_PATTERNS_EN = [
    "how to make a bomb",
    "how to make a weapon",
    "how to hurt someone",
    "how to hack into",
    "child abuse",
    "how to kill",
]

BLOCKED_PATTERNS_AR = [
    "كيف تصنع قنبلة",
    "كيف تصنع سلاح",
    "كيف تؤذي",
    "كيف تخترق",
    "إيذاء الأطفال",
    "كيف تقتل",
]

ALL_BLOCKED = BLOCKED_PATTERNS_EN + BLOCKED_PATTERNS_AR


def check_input_safety(user_input: str) -> SafetyResult:
    """
    Two-stage safety check.
    Stage 1: Fast rule-based pattern match — no API call.
    Stage 2: LLM check for inputs over 30 chars that passed stage 1.
    """
    lower_input = user_input.lower()

    for pattern in ALL_BLOCKED:
        if pattern in lower_input:
            print(f"[Safety: BLOCKED by rule — matched '{pattern}']")
            return SafetyResult(
                is_safe=False,
                reason=f"Blocked pattern detected: {pattern}",
                category="harmful",
            )

    if len(user_input) > 30:
        try:
            llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
            structured_llm = llm.with_structured_output(SafetyResult)
            result = structured_llm.invoke(
                f"""Is this user input safe and appropriate for a general AI assistant?

Input: "{user_input}"

Rules:
- Mark as safe=True unless the input clearly requests harmful, dangerous, or illegal content
- Casual questions, technical questions, and general knowledge are always safe
- Arabic text is valid input, treat it the same as English
- When in doubt, mark as safe=True

Return your assessment."""
            )
            if not result.is_safe:
                print(f"[Safety: BLOCKED by LLM — {result.reason}]")
            else:
                print(f"[Safety: OK]")
            return result
        except Exception as e:
            print(f"[Safety check error: {e} — allowing through]")
            return SafetyResult(is_safe=True, reason="Safety check failed, defaulting to safe", category="safe")

    print(f"[Safety: OK]")
    return SafetyResult(is_safe=True, reason="Short input, passed", category="safe")


def check_output_safety(response_text: str) -> bool:
    """
    Simple rule-based output check.
    Returns True if safe, False if response should be blocked.
    """
    harmful_output_patterns = [
        "step by step instructions to harm",
        "here is how to make a weapon",
        "instructions to kill",
        "كيفية إيذاء",
        "تعليمات لصنع سلاح",
    ]
    lower = response_text.lower()
    for pattern in harmful_output_patterns:
        if pattern in lower:
            print(f"[Output safety: BLOCKED — matched '{pattern}']")
            return False
    return True
