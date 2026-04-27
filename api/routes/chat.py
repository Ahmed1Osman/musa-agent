from fastapi import APIRouter
from pydantic import BaseModel
from agent.graph import run_agent
from safety.guardrails import check_input_safety
from utils.logger import log_turn
import time

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    user_id: str = "default"
    session_id: str = "default"


class ChatResponse(BaseModel):
    response: str
    user_id: str
    session_id: str
    elapsed_seconds: float
    was_safe: bool


@router.post("/", response_model=ChatResponse)
async def chat(req: ChatRequest):
    safety = check_input_safety(req.message)

    if not safety.is_safe:
        return ChatResponse(
            response="Sorry, I can't help with that request.",
            user_id=req.user_id,
            session_id=req.session_id,
            elapsed_seconds=0.0,
            was_safe=False,
        )

    start = time.time()
    response = run_agent(req.message, session_id=req.session_id, user_id=req.user_id)
    elapsed = round(time.time() - start, 2)

    log_turn(
        user_id=req.user_id,
        user_input=req.message,
        response=response,
        elapsed=elapsed,
        was_safe=True,
    )

    return ChatResponse(
        response=response,
        user_id=req.user_id,
        session_id=req.session_id,
        elapsed_seconds=elapsed,
        was_safe=True,
    )
