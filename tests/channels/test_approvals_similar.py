"""Allow similar: the third approval button, shown when the tool proposes a pattern for
its call. It approves the call and asks the runner to remember the pattern for the
conversation, so a later call the pattern covers is not asked about again."""

from collections.abc import AsyncGenerator
from typing import Any

import pytest

from domyn.agents import Runner
from domyn.agents.agents import Agent
from domyn.agents.channels._approvals import (
    Answered,
    PendingApprovals,
    Refused,
    Verdict,
    approval_text,
    offered_pattern,
    outcome,
    verdicts,
)
from domyn.agents.core import (
    ApprovalType,
    BaseEvent,
    ExecutionEventType,
    FeedbackAction,
    FeedbackParameters,
    Part,
)
from domyn.agents.llm import BaseLLMProvider, LLMResponse
from domyn.agents.planner_strategy import ToolUsePlannerStrategy
from domyn.agents.tools import FunctionTool

CHAT = "chat-1"


def _request(pattern: str | None = "$ git *", scopes: list[str] | None = None) -> BaseEvent:
    metadata: dict[str, Any] = {"approval_scopes": ["conversation"] if scopes is None else scopes}
    if pattern is not None:
        metadata["approval_pattern"] = pattern
    return BaseEvent(
        event_type=ExecutionEventType.TOOL_NEEDS_FEEDBACK,
        author="Agent",
        metadata=metadata,
        action=FeedbackAction(
            call_id="call-1",
            name="run",
            approval_type=ApprovalType.USER_CONFIRM,
            parameters=[FeedbackParameters(name="command", value="git status")],
        ),
    )


def _waiting(request: BaseEvent) -> tuple[PendingApprovals, str]:
    pending = PendingApprovals()
    token = pending.new_token()
    pending.wait(token, CHAT, request)
    return pending, token


def test_a_proposed_pattern_gives_a_third_button() -> None:
    assert verdicts(_request()) == [Verdict.APPROVE, Verdict.SIMILAR, Verdict.DENY]
    assert "everything matching $ git *" in approval_text(_request(), 3000)


@pytest.mark.parametrize(
    ("pattern", "scopes"),
    [(None, ["conversation"]), ("$ git *", []), ("$ git *", ["once"])],
    ids=["no pattern", "no scope", "no conversation scope"],
)
def test_no_third_button_without_a_pattern_the_runner_can_remember(
    pattern: str | None, scopes: list[str]
) -> None:
    request = _request(pattern, scopes)
    assert offered_pattern(request) is None
    assert verdicts(request) == [Verdict.APPROVE, Verdict.DENY]
    assert "Allow similar" not in approval_text(request, 3000)


def test_allow_similar_asks_the_runner_to_remember_the_offered_pattern() -> None:
    pending, token = _waiting(_request())
    answer = pending.answer(f"similar:{token}", CHAT)

    assert isinstance(answer, Answered)
    action = answer.feedback.action
    assert action.approve is True
    assert (action.remember_scope, action.remember_pattern) == ("conversation", "$ git *")
    assert outcome(answer.approve, answer.allowed) == "Approved, and allowed in this chat: $ git *"


def test_approve_alone_remembers_nothing() -> None:
    pending, token = _waiting(_request())
    answer = pending.answer(f"approve:{token}", CHAT)

    assert isinstance(answer, Answered)
    assert (answer.feedback.action.remember_scope, answer.feedback.action.remember_pattern) == (
        None,
        None,
    )


def test_allow_similar_on_a_request_without_a_pattern_answers_nothing() -> None:
    pending, token = _waiting(_request(pattern=None))
    assert pending.answer(f"similar:{token}", CHAT) is Refused.NOT_WAITING
    assert len(pending) == 1  # still waiting for Approve or Deny


# --- Through the runner: the second call the pattern covers is not asked about ---------


class _TwoCommands(BaseLLMProvider):
    """Calls ``git status``, then ``git log``, then answers."""

    type: str = "mock"
    name: str = "mock"
    model_name: str = "mock"
    supported_structured_outputs: None = None

    async def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        results = sum(1 for m in messages if m.role == "tool")
        if results >= 2:
            return LLMResponse(content="Done.", generated_tokens=1, execution_time=0.0)
        command = "git status" if results == 0 else "git log"
        return LLMResponse(
            content="",
            generated_tokens=1,
            execution_time=0.0,
            tool_calls=[
                {
                    "id": f"call-{results}",
                    "type": "function",
                    "function": {"name": "run", "arguments": f'{{"command": "{command}"}}'},
                }
            ],
        )

    async def generate_streaming(
        self, messages: Any, **kwargs: Any
    ) -> AsyncGenerator[LLMResponse, None]:
        yield await self.generate(messages, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("button", "asked_again", "ran_after"),
    [("similar", False, ["git status", "git log"]), ("approve", True, ["git status"])],
    ids=["allow similar", "approve only"],
)
async def test_after_allow_similar_a_covered_call_runs_without_asking(
    button: str, asked_again: bool, ran_after: list[str]
) -> None:
    ran: list[str] = []

    def run(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "ok"

    tool = FunctionTool(
        func=run,
        approval_type=ApprovalType.USER_CONFIRM,
        approval_subject=lambda command: f"$ {command}",
        approval_pattern=lambda command: f"$ {command.split()[0]} *",
    )
    agent = Agent(
        name="Agent",
        description="test",
        instruction="Run commands.",
        llm_provider=_TwoCommands(model_name="mock"),
        planner=ToolUsePlannerStrategy(),
        tools=[tool],
    )
    runner = Runner()

    async def turn(user_input: BaseEvent) -> list[BaseEvent]:
        return [
            e
            async for e in runner.run(
                application_name="t",
                user_id="u",
                conversation_id=CHAT,
                root=agent,
                user_input=user_input,
            )
        ]

    first = await turn(
        BaseEvent(
            event_type=ExecutionEventType.USER_INPUT,
            author="user",
            content=[Part(text="check the repo")],
        )
    )
    [request] = [e for e in first if e.event_type == ExecutionEventType.TOOL_NEEDS_FEEDBACK]
    assert offered_pattern(request) == "$ git *"

    pending, token = _waiting(request)
    answer = pending.answer(f"{button}:{token}", CHAT)
    assert isinstance(answer, Answered)
    resumed = await turn(answer.feedback)

    asked = [e for e in resumed if e.event_type == ExecutionEventType.TOOL_NEEDS_FEEDBACK]
    assert bool(asked) is asked_again
    assert ran == ran_after  # with the pattern allowed, `git log` was not asked about
