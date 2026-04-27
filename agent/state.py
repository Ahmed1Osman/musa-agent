from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_input: str
    final_response: str
    language: str        # "ar" or "en"
    session_id: str
    user_id: str
    memories: str        # retrieved memories injected into system prompt
    is_safe: bool        # guardrails flag (used in Batch 7), default True
    task_type: str       # detected task type for LLM routing
    confidence: float    # confidence score from structured output
