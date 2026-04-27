from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import (
    safety_check,
    retrieve_memory,
    detect_language,
    detect_task,
    call_llm,
    format_response,
    handle_tool_calls,
    should_use_tools,
    save_memory_node,
)


def route_after_safety(state: AgentState) -> str:
    if not state.get("is_safe", True):
        return "blocked"
    return "continue"


graph = StateGraph(AgentState)
graph.add_node("safety_check", safety_check)
graph.add_node("retrieve_memory", retrieve_memory)
graph.add_node("detect_language", detect_language)
graph.add_node("detect_task", detect_task)
graph.add_node("call_llm", call_llm)
graph.add_node("handle_tool_calls", handle_tool_calls)
graph.add_node("format_response", format_response)
graph.add_node("save_memory_node", save_memory_node)

graph.set_entry_point("safety_check")
graph.add_conditional_edges(
    "safety_check",
    route_after_safety,
    {
        "blocked": END,
        "continue": "retrieve_memory",
    },
)
graph.add_edge("retrieve_memory", "detect_language")
graph.add_edge("detect_language", "detect_task")
graph.add_edge("detect_task", "call_llm")
graph.add_conditional_edges(
    "call_llm",
    should_use_tools,
    {
        "handle_tool_calls": "handle_tool_calls",
        "format_response": "format_response",
    },
)
graph.add_edge("handle_tool_calls", "call_llm")
graph.add_edge("format_response", "save_memory_node")
graph.add_edge("save_memory_node", END)

agent_graph = graph.compile()


def run_agent(user_input: str, session_id: str = "default", user_id: str = "ahmed") -> str:
    from langchain_core.messages import HumanMessage
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "user_input": user_input,
        "final_response": "",
        "language": "en",
        "session_id": session_id,
        "user_id": user_id,
        "memories": "",
        "is_safe": True,
        "task_type": "general",
        "confidence": 0.0,
    }
    result = agent_graph.invoke(initial_state)
    return result["final_response"]
