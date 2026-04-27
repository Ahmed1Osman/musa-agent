import re
import os
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from agent.state import AgentState
from agent.schemas import AgentResponse
from agent.providers import get_llm, get_structured_llm
from tools.tool_registry import AVAILABLE_TOOLS
from memory.mem0_store import save_memory, retrieve_memories
from safety.guardrails import check_input_safety, check_output_safety

_TOOL_MAP = {t.name: t for t in AVAILABLE_TOOLS}

_BASE_SYSTEM = (
    "You are Musa, a helpful AI assistant built by Ahmed Othman. "
    "If the user writes in Arabic, always respond in Arabic. "
    "If the user writes in English, always respond in English. "
    "Be concise and helpful."
)

_REASONING_KW = ["explain", "why", "how does", "analyze", "compare",
                 "اشرح", "لماذا", "كيف", "قارن", "حلل"]
_FAST_KW = ["hi", "hello", "thanks", "okay", "yes", "no",
            "مرحبا", "شكرا", "نعم", "لا", "تمام"]


def safety_check(state: AgentState) -> dict:
    """First node — blocks unsafe inputs before any LLM call."""
    result = check_input_safety(state["user_input"])
    if not result.is_safe:
        lang = state.get("language", "en")
        refusal = "عذراً، لا أستطيع المساعدة في هذا الطلب." if lang == "ar" else "Sorry, I can't help with that request."
        return {"is_safe": False, "final_response": refusal}
    return {"is_safe": True}


def retrieve_memory(state: AgentState) -> dict:
    memories = retrieve_memories(
        query=state["user_input"],
        user_id=state["user_id"],
    )
    return {"memories": memories}


def detect_language(state: AgentState) -> dict:
    if re.search(r"[؀-ۿ]", state["user_input"]):
        return {"language": "ar"}
    return {"language": "en"}


def detect_task(state: AgentState) -> dict:
    """Classify the task type to route to the right LLM."""
    user_input = state["user_input"].lower()
    if any(kw in user_input for kw in _REASONING_KW):
        return {"task_type": "reasoning"}
    elif any(kw in user_input for kw in _FAST_KW):
        return {"task_type": "fast"}
    return {"task_type": "general"}


def call_llm(state: AgentState) -> dict:
    memory_context = state.get("memories", "")
    task_type = state.get("task_type", "general")

    system_content = _BASE_SYSTEM
    if memory_context:
        system_content += f"\n\n{memory_context}"

    llm = get_llm(task=task_type)
    llm_with_tools = llm.bind_tools(AVAILABLE_TOOLS)

    messages = [SystemMessage(content=system_content)] + list(state["messages"])

    try:
        response = llm_with_tools.invoke(messages)
    except Exception as e:
        err = str(e)
        if "tool_use_failed" in err or "Failed to call a function" in err:
            # Groq occasionally generates malformed tool calls — retry clean without tools
            print("[Tool call malformed, retrying without tools]")
            response = llm.invoke(messages)
        elif "rate_limit_exceeded" in err or "429" in err:
            # Primary model quota exhausted — fall back to smaller model
            print("[Rate limit hit, falling back to llama-3.1-8b-instant]")
            fallback = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)
            try:
                response = fallback.bind_tools(AVAILABLE_TOOLS).invoke(messages)
            except Exception:
                response = fallback.invoke(messages)
        else:
            raise

    provider = "gemini" if (task_type in {"reasoning", "complex", "vision", "document"}
                            and os.getenv("GEMINI_API_KEY")) else "groq"
    print(f"[Provider: {provider} | Task: {task_type}]")

    return {"messages": [response]}


def handle_tool_calls(state: AgentState) -> dict:
    last_msg = state["messages"][-1]
    tool_messages = []
    for tool_call in last_msg.tool_calls:
        tool_name = tool_call["name"]
        args = tool_call["args"]
        tool = _TOOL_MAP.get(tool_name)
        result = tool.invoke(args) if tool else f"Tool '{tool_name}' not found."
        print(f"[Tool called: {tool_name} | Args: {args} | Result: {result}]")
        tool_messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": tool_messages}


def should_use_tools(state: AgentState) -> str:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        return "handle_tool_calls"
    return "format_response"


def format_response(state: AgentState) -> dict:
    """Extract final response, attach confidence score, and check output safety."""
    last_msg = state["messages"][-1]
    content = last_msg.content
    # Gemini can return content as a list of parts — flatten to string
    if isinstance(content, list):
        content = " ".join(p if isinstance(p, str) else p.get("text", "") for p in content)
    raw_answer = content if content else ""

    if not raw_answer:
        return {"final_response": "", "confidence": 0.0}

    try:
        structured_llm = get_structured_llm(AgentResponse, task="fast")
        result: AgentResponse = structured_llm.invoke(
            f"""Given this AI response, extract the structured fields.

Original response: {raw_answer}
User's detected language: {state.get("language", "en")}

Return the answer field as-is from the original response.
Do not rephrase or translate it."""
        )

        print(f"[Confidence: {result.confidence:.0%} | Lang: {result.language}]")

        final = result.answer
        if result.follow_up:
            final += f"\n\n💡 {result.follow_up}"

        if not check_output_safety(final):
            final = "Sorry, I can't provide that response."

        return {"final_response": final, "confidence": result.confidence}

    except Exception as e:
        print(f"[Structured output failed, using raw: {e}]")
        if not check_output_safety(raw_answer):
            raw_answer = "Sorry, I can't provide that response."
        return {"final_response": raw_answer, "confidence": 0.0}


def save_memory_node(state: AgentState) -> dict:
    messages_to_save = []
    for msg in state["messages"]:
        if hasattr(msg, "type"):
            if msg.type == "human":
                messages_to_save.append({"role": "user", "content": msg.content})
            elif msg.type == "ai" and msg.content:
                messages_to_save.append({"role": "assistant", "content": msg.content})
    if messages_to_save:
        save_memory(messages_to_save, user_id=state["user_id"])
    return {}
