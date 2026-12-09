"""Inference session inherited by auxiliary calls and parallel tasks in a turn."""

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class InferenceSession:
    # Filled after the conversation store has created or loaded the conversation.
    conversation_id: str | None = None


inference_session: ContextVar[InferenceSession | None] = ContextVar(
    "domyn_inference_session", default=None
)
