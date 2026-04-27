from pydantic import BaseModel, Field
from typing import Optional, Literal


class AgentResponse(BaseModel):
    answer: str = Field(description="The main answer to the user in their language")
    language: Literal["ar", "en"] = Field(description="Language used in the answer")
    used_tools: list[str] = Field(default=[], description="Names of any tools used")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score between 0.0 and 1.0",
    )
    follow_up: Optional[str] = Field(
        None,
        description="One short follow-up question to offer the user, in their language. Only include if genuinely useful.",
    )
