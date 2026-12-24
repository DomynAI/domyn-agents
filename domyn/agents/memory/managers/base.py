import asyncio
import re
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, ClassVar

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PrivateAttr

from domyn.agents.core import BaseAgent, ExecutionEventType, InteractionContext
from domyn.agents.decisions import runtime_of
from domyn.agents.decisions.memory import Verdict, decide, last_exchange
from domyn.agents.llm import LLMMessage
from domyn.agents.llm.base import filter_run_config
from domyn.agents.logger import get_logger
from domyn.agents.memory.render import MAX_ENTRY_CHARS, entry_line, render_block
from domyn.agents.memory.search import MemorySearch

# What a manager is asked for when it has no pages of its own: everything it has.
_READ_AT_MOST = 100_000
# Room in a page for its heading and its closing line.
_FRAME_CHARS = 400
# A page of the `recall` tool: the model asked for it, so it may be longer than
# the recall every turn starts with (`max_chars`).
RECALL_TOOL_CHARS = 20_000
# Turns whose recall is remembered, so the next request of a turn reuses it.
_CACHED_TURNS = 64
# How long closing waits for the memory updates still running before dropping them.
UPDATE_DRAIN_SECONDS = 30.0


def _known_section(known: Sequence[str], instruction: str) -> str:
    """The already-remembered list appended to a writing prompt; empty for none."""
    if not known:
        return ""
    lines = "\n".join(f"- {memory}" for memory in known)
    return f"\n\nAlready remembered about the user:\n{lines}\n\n{instruction}"


def _run_config_arg(agent: BaseAgent, context: InteractionContext) -> dict[str, Any]:
    """What the agent's provider's ``visibility`` grants of the turn's ``run_config``,
    when its ``generate`` names it: a provider's ``**kwargs`` may go into the body.
    """
    provider = getattr(agent, "llm_provider", None)
    generate = getattr(provider, "generate", None)
    if generate is None:
        return {}
    return filter_run_config(provider, generate, context.run_config)


def _conversation_text(context: InteractionContext) -> str:
    """The user's messages and the replies of the conversation so far, the turn
    that just ended included, as the memory writers are shown it.

    The turn that just ended is in ``interaction_history`` when the post-agent hook
    runs, not yet in ``conversation_history``: reading only the latter gave the LLM
    an empty conversation on a first turn, and it stored nothing. An event in both
    is read once.
    """
    seen: set[str] = set()
    texts: list[str] = []
    for e in [*context.conversation_history, *context.interaction_history]:
        if e.event_type not in (ExecutionEventType.USER_INPUT, ExecutionEventType.RESPONSE):
            continue
        if e.event_id is not None:
            if e.event_id in seen:
                continue
            seen.add(e.event_id)
        texts.extend(part.text or "" for part in e.content)
    return "\n".join(texts)


class MemoryAsset(StrEnum):
    """What a memory manager attaches to an agent, by name: the tools of the
    ``AGENTIC`` mode and the hook of the ``AUTOMATIC`` one."""

    REMEMBER_TOOL = "remember"
    """``AGENTIC``: the tool that stores a fact."""
    RECALL_TOOL = "recall"
    """``AGENTIC``: the tool that reads what is remembered, a page at a time."""
    FORGET_TOOL = "forget"
    """``AGENTIC``: the tool that removes a fact by its id."""
    UPDATE_HOOK = "update_memory"
    """``AUTOMATIC``: the post-agent hook. It starts :meth:`BaseMemoryManager.update_memory`
    in the background and returns at once, so its ``HOOK_END`` carries nothing."""


class MemoryExecutionMode(StrEnum):
    AUTOMATIC = "automatic"
    AGENTIC = "agentic"


class Memory(BaseModel):
    """Base memory model.

    Contains only framework-generic fields. Platform-specific metadata
    (e.g. tenant IDs, configuration IDs) should be added by subclassing
    this model in the service layer.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime
    memory: str
    agent_name: str | None = None
    user_id: str | None = None
    read_only_source: str | None = Field(default=None, exclude=True)
    """Where the memory was read from, when the manager reads it there but never writes
    there (`FilesystemMemoryManager.read_only_sources`): it cannot be forgotten through this
    manager. ``None`` for a memory the manager can change. Never serialized: it says
    how this manager reached the memory, not something the memory is."""


class MemoryPage(BaseModel):
    """One page of memories, and where the next one starts."""

    items: list[Memory] = Field(default_factory=list)
    next_cursor: str | None = None
    """Opaque: only the manager that issued it reads it. ``None``: there is no more."""
    total: int | None = None
    """How many there are in all, when the manager knows."""


class BaseMemoryManager(BaseModel, ABC):
    """Abstract base class for memory managers."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # register subclasses
    _registry: ClassVar[dict[str, type["BaseMemoryManager"]]] = {}
    type: str = Field(..., description="Type identifier for the memory manager")

    execution_mode: MemoryExecutionMode = Field(
        default=MemoryExecutionMode.AUTOMATIC, description="Execution mode for memory management"
    )

    # ── Configurable prompt and parsing tokens for build_memory_content ──
    memory_extraction_prompt: str = Field(
        default=(
            "You are an assistant that extracts and summarizes user preferences and important "
            "information about the user based on their inputs. Provide a concise summary that "
            "can be used as memory for future interactions. Store information on the user, their "
            "preferences, such as name, location, etc, or anything else that might be relevant "
            "in the future. Don't store comments like 'This information is relevant', just store "
            "the information. Always write the memory content in English, regardless of the "
            "conversation language. Provide a yes/no telling whether you have to store relevant "
            "user info or preferences, and then the information to store. Reply in the following "
            "structure:\nStoreMemory: <yes/no>\n MemoryContent: <summary>"
        ),
        description="System prompt for memory extraction. Must produce output matching the parsing tokens.",
    )
    memory_writing_prompt: str = Field(
        default=(
            "You write memories about a user from a conversation. It has already been "
            "decided that the latest exchange reveals something about the user worth "
            "remembering in future conversations: who they are, a lasting preference, "
            "their situation or an ongoing goal. Write it as a concise, self-contained "
            "fact about the user (e.g. 'The user lives in Milan', not 'Milan'), in "
            "English regardless of the conversation language. Reply with the fact only, "
            "no preamble. If there is nothing worth remembering after all, reply NONE."
        ),
        description=(
            "System prompt used when a decision model has already said yes: the LLM "
            "only writes the memory."
        ),
    )
    memory_store_token: str = Field(
        default="StoreMemory",
        description="Token prefix for the store decision (e.g. 'StoreMemory')",
    )
    memory_store_positive: str = Field(
        default="yes", description="Positive value for the store decision (e.g. 'yes')"
    )
    memory_content_token: str = Field(
        default="MemoryContent",
        description="Token prefix for the memory content (e.g. 'MemoryContent')",
    )
    recency_limit: int = Field(
        default=5,
        description="Maximum number of memories a direct call to recall_memories returns",
    )
    max_chars: int = Field(
        default=10_000,
        gt=0,
        description=(
            "The most characters of memories read at once: the recall at the start of a "
            "turn, and what is already remembered when the automatic mode decides whether "
            "to store. A page of the `recall` tool has its own, RECALL_TOOL_CHARS"
        ),
    )
    search: MemorySearch = Field(
        default_factory=MemorySearch,
        description="How a query is matched against the memories (see memory/search.py)",
    )
    recall_timeout_s: float = Field(
        default=2.0,
        gt=0,
        description="How long the recall at the start of a turn may take before it is skipped",
    )

    _turns: OrderedDict[tuple[str | None, str | None, str], str] = PrivateAttr(
        default_factory=OrderedDict
    )
    # The updates started by the AUTOMATIC hook and not finished yet: held here so
    # the event loop does not collect them mid-flight, and so closing can wait.
    _updates: set[asyncio.Task[str | None]] = PrivateAttr(default_factory=set)

    # auto-register sub types
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        tag = getattr(cls, "type", None)
        if tag is not None and hasattr(cls, "type") and cls.type != "BaseMemoryManager":
            # Extract the literal value if it's a Literal type
            if hasattr(cls.__annotations__.get("type", None), "__args__"):
                tag = cls.__annotations__["type"].__args__[0]
            BaseMemoryManager._registry[tag] = cls

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BaseMemoryManager":
        """
        Create a memory manager instance from configuration dictionary.

        Uses model_validate to leverage Pydantic's field-aware parsing
        (aliases, coercion, nested models). Unknown keys are ignored.
        Subclasses can override this method to provide custom configuration logic.
        """
        return cls.model_validate({k: v for k, v in config.items() if k != "type"})

    async def remember(
        self,
        agent: BaseAgent,
        memory_content: Annotated[
            str,
            Field(
                description=(
                    "The fact to store, complete and self-contained ('The user lives in Italy', "
                    "not just 'Italy')."
                ),
                validation_alias=AliasChoices("content", "fact", "memory", "text"),
            ),
        ],
        run_config: dict[str, Any] | None = None,
    ) -> str:
        """Store a fact about the user for future conversations.

        Use it whenever the user says something about themselves, their preferences,
        interests or opinions, even in passing.
        """
        logger = get_logger()
        user_id = run_config.get("user_id") if run_config else None
        if not user_id:
            logger.warning("remember called without user_id in run_config — memory not stored")
            return "Memory not stored: no user_id available."
        fact = " ".join(memory_content.split())
        if not fact:
            return "Nothing to remember: the text is empty."
        if len(fact) > MAX_ENTRY_CHARS:
            return (
                f"Too long to remember ({len(fact)} characters, at most {MAX_ENTRY_CHARS}): "
                "write one short, self-contained fact."
            )
        if await self._is_remembered(user_id, agent, fact):
            return "Already remembered."
        await self.write_single_memory(
            user_id=user_id,
            agent=agent,
            memory_content=fact,
            run_config=run_config,
        )
        return "Memory stored."

    async def _is_remembered(self, user_id: str, agent: BaseAgent, fact: str) -> bool:
        """Whether the same fact, give or take case and punctuation, is already there."""

        def normalized(text: str) -> str:
            return re.sub(r"[\W_]+$", "", " ".join(text.split()).casefold())

        try:
            page = await self.recall_page(user_id, agent)
        except Exception as exc:
            get_logger().debug(f"memory: could not check for a repeat: {type(exc).__name__}")
            return False
        return normalized(fact) in {normalized(m.memory) for m in page.items}

    @abstractmethod
    async def write_single_memory(
        self,
        user_id: str,
        agent: BaseAgent,
        memory_content: str,
        **kwargs: Any,
    ) -> None:
        """Write a single memory entry.

        Args:
            user_id: The user this memory belongs to.
            memory_content: The memory text to store.
            agent: The agent instance that created this memory.
            **kwargs: Platform-specific metadata (e.g. run_config, tenant IDs).
                      Subclasses extract what they need.
        """
        ...

    async def build_memory_content(
        self,
        agent: BaseAgent,
        context: InteractionContext,
        known: Sequence[str] = (),
    ) -> str | None:
        """Extract user preferences from a conversation using the LLM.

        The extraction prompt and parsing tokens are configurable via class
        attributes (memory_extraction_prompt, memory_store_token, etc.). ``known``
        is what is already remembered, shown so that it is not stored again.
        """
        conversation_parts = _conversation_text(context)
        llm_response = await agent.llm_provider.generate(
            messages=[
                LLMMessage(role="system", content=self.memory_extraction_prompt),
                LLMMessage(
                    role="user",
                    content=f"Conversation:\n{conversation_parts}"
                    + _known_section(
                        known,
                        f"If the conversation adds nothing new to these, reply "
                        f"{self.memory_store_token}: no.",
                    ),
                ),
            ],
            temperature=0.3,
            max_tokens=500,
            **_run_config_arg(agent, context),
        )

        content = llm_response.content
        store_pattern = rf"{re.escape(self.memory_store_token)}:\s*(\S+)"
        store_match = re.search(store_pattern, content, re.IGNORECASE)
        if (
            not store_match
            or store_match.group(1).strip().lower() != self.memory_store_positive.lower()
        ):
            return None
        content_pattern = rf"{re.escape(self.memory_content_token)}:\s*(.+)"
        content_match = re.search(content_pattern, content, re.DOTALL | re.IGNORECASE)
        if not content_match:
            return None
        return content_match.group(1).strip() or None

    async def write_memory_content(
        self,
        agent: BaseAgent,
        context: InteractionContext,
        exchange: tuple[str, str],
        known: Sequence[str] = (),
    ) -> str | None:
        """Have the LLM write the memory a decision model said the turn holds.

        Unlike :meth:`build_memory_content` it is not asked whether to store: that
        was decided. It may still answer ``NONE``, which stores nothing, and does
        when what it would write is among ``known``, what is already remembered.
        """
        conversation = _conversation_text(context)
        user, assistant = exchange
        llm_response = await agent.llm_provider.generate(
            messages=[
                LLMMessage(role="system", content=self.memory_writing_prompt),
                LLMMessage(
                    role="user",
                    content=(
                        f"Conversation:\n{conversation}\n\n"
                        f"Latest exchange:\nUser: {user}\nAssistant: {assistant}"
                        + _known_section(
                            known,
                            "Write only what is not already there; if nothing is new, reply NONE.",
                        )
                    ),
                ),
            ],
            temperature=0.3,
            max_tokens=500,
            **_run_config_arg(agent, context),
        )
        content = (llm_response.content or "").strip()
        content = re.sub(rf"^{re.escape(self.memory_content_token)}:\s*", "", content, flags=re.I)
        if not content or content.rstrip(".").upper() == "NONE":
            return None
        return content

    async def _extract_memory_from_turn(
        self, agent: BaseAgent, context: InteractionContext
    ) -> str | None:
        """The memory to store for this turn, or ``None``.

        With a decision model whose ``memory`` use case is active, the model says
        whether and the LLM only writes; without one, or when its answer is not
        confident either way, the LLM decides and writes in one call as before.
        """
        exchange = last_exchange(context)
        known = await self._already_remembered(agent, context, exchange[0])
        runtime = runtime_of(agent)
        if runtime is None:
            return await self.build_memory_content(agent, context, known)
        verdict = await decide(runtime, user=exchange[0], assistant=exchange[1], known=known)
        if verdict is Verdict.SKIP:
            return None
        if verdict is Verdict.SAVE:
            return await self.write_memory_content(agent, context, exchange, known)
        return await self.build_memory_content(agent, context, known)

    async def _already_remembered(
        self, agent: BaseAgent, context: InteractionContext, query: str
    ) -> list[str]:
        """What is already remembered that the turn is about, for the store decision.

        The best matches for the user's message, else the most recent, within
        ``max_chars``; the same recall the turn starts with. Slow or failing,
        it is empty: the decision is then taken as before, never skipped.
        """
        try:
            page = await self._turn_page(agent, context, query)
        except Exception as exc:
            get_logger().warning(f"memory: could not read what is remembered: {type(exc).__name__}")
            get_logger().debug(f"memory: already-remembered failure detail: {exc}")
            return []
        return [m.memory for m in page.items]

    async def start_memory_update(self, agent: BaseAgent, context: InteractionContext) -> None:
        """Start :meth:`update_memory` in the background and return at once.

        The ``AUTOMATIC`` mode's post-agent hook: deciding and writing a memory takes
        model calls, and the turn has nothing to wait for. ``context`` is the copy
        the runner hands its listener hooks, so the task owns it. What it stores is
        only logged; :meth:`wait_for_updates` waits for what is still running.
        """
        task = asyncio.create_task(self.update_memory(agent, context))
        self._updates.add(task)
        task.add_done_callback(self._updates.discard)

    async def wait_for_updates(self, timeout: float | None = UPDATE_DRAIN_SECONDS) -> None:
        """Wait for the background memory updates still running, at most ``timeout``.

        Those still running then are cancelled, with a warning: a process exiting
        would cancel them anyway, and an endpoint that hangs must not hang the exit.
        """
        pending = set(self._updates)
        if not pending:
            return
        _, still_running = await asyncio.wait(pending, timeout=timeout)
        if still_running:
            get_logger().warning(
                f"memory: {len(still_running)} update(s) still running after {timeout}s, dropped"
            )
            for task in still_running:
                task.cancel()
            await asyncio.gather(*still_running, return_exceptions=True)

    async def update_memory(self, agent: BaseAgent, context: InteractionContext) -> str | None:
        """Store what the turn holds worth remembering, and return it; ``None`` for nothing.

        The work of the ``AUTOMATIC`` mode's post-agent hook, which runs it in the
        background (:meth:`start_memory_update`). Errors are logged, never propagated.
        """
        try:
            memory_content = await self._extract_memory_from_turn(agent, context)
            if memory_content and await self._is_remembered(context.user_id, agent, memory_content):
                get_logger().info("memory: already remembered, not stored again")
                return None
            if memory_content:
                await self.write_single_memory(
                    user_id=context.user_id,
                    agent_name=agent.name,
                    memory_content=memory_content,
                    agent=agent,
                    run_config=context.run_config,
                )
                get_logger().info("memory: stored a fact from the turn")
                return memory_content
        except Exception as e:
            get_logger().warning(f"update_memory failed, skipping: {type(e).__name__}")
            get_logger().debug(f"update_memory detail: {e}", exc_info=True)
        return None

    @abstractmethod
    async def recall_memories(
        self,
        user_id: str,
        agent: BaseAgent | None = None,
        recency_limit: int = 5,
        question: str = "",
        **kwargs: Any,
    ) -> list[Memory]:
        """Retrieve memories for a user.

        Args:
            user_id: The user to retrieve memories for.
            agent: If provided, filter to memories from this agent and its sub-agents.
            recency_limit: Maximum number of memories to return.
            question: Current user query, used for semantic retrieval by backends that support it.
            **kwargs: Platform-specific filters (e.g. run_config, workspace scoping).
                      Subclasses extract what they need.
        """
        ...

    async def recall_page(
        self,
        user_id: str,
        agent: BaseAgent | None = None,
        *,
        query: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> MemoryPage:
        """Memories from ``cursor`` on, the most recent first or the best match for ``query``.

        ``limit`` caps how many; without one, every memory from ``cursor`` on is
        returned, since what reaches a model is bounded in characters, not in
        memories (:meth:`_fitting_page`). The default is built on
        :meth:`recall_memories`, so every manager has pages and a search without
        changes: it reads what the manager has, ranks it with :attr:`search` and cuts
        it. A backend with pages of its own (a server) overrides this, and its
        ``cursor`` is whatever it likes.
        """
        memories = await self.recall_memories(
            user_id=user_id,
            agent=agent,
            recency_limit=_READ_AT_MOST,
            question=query or "",
            **kwargs,
        )
        if query:
            # Off the event loop: on a large memory a search is CPU for a while.
            memories = await asyncio.to_thread(self.search.search, memories, query)
        return self.cut_page(memories, limit, cursor)

    @staticmethod
    def cut_page(memories: list[Memory], limit: int | None, cursor: str | None) -> MemoryPage:
        """A page of an offset cursor over a list already in order; ``None``: the rest."""
        try:
            start = int(cursor) if cursor else 0
        except ValueError as exc:
            raise ValueError("not a cursor of this memory") from exc
        if start < 0:
            raise ValueError("not a cursor of this memory")
        window = memories[start:] if limit is None else memories[start : start + limit]
        more = start + len(window) < len(memories)
        return MemoryPage(
            items=window,
            next_cursor=str(start + len(window)) if more else None,
            total=len(memories),
        )

    async def _fitting_page(
        self,
        user_id: str,
        agent: BaseAgent | None,
        *,
        query: str | None,
        cursor: str | None,
        budget: int,
        **kwargs: Any,
    ) -> MemoryPage:
        """As many memories as fit in ``budget`` characters, with a cursor that follows them.

        The characters are the only bound. Everything from ``cursor`` on is fetched
        once and cut where the budget ends. With the default pages, whose cursor is a
        position in the list, the next cursor is that position plus what fits. A
        manager with pages of its own (a server) has cursors that cannot be computed
        here: the entries that fit are asked for again with that many as the limit,
        so its cursor starts after the last one shown and not after the last fetched.
        """
        page = await self.recall_page(user_id, agent, query=query, cursor=cursor, **kwargs)
        room = budget - _FRAME_CHARS
        used = 0
        fit = 0
        for memory in page.items:
            used += len(entry_line(memory)) + 1
            if used > room and fit > 0:
                break
            fit += 1
        if not 0 < fit < len(page.items):
            return page
        if type(self).recall_page is BaseMemoryManager.recall_page:
            start = int(cursor) if cursor else 0  # validated by the call above
            return MemoryPage(
                items=page.items[:fit], next_cursor=str(start + fit), total=page.total
            )
        return await self.recall_page(
            user_id, agent, query=query, limit=fit, cursor=cursor, **kwargs
        )

    async def _turn_page(
        self, agent: BaseAgent, context: InteractionContext, query: str
    ) -> MemoryPage:
        """What a turn is shown of the memory: the best matches for ``query``, else
        the most recent, within ``max_chars`` and ``recall_timeout_s``.

        The one recall of a turn, read by the block the model starts with and by the
        decision to store (what is already remembered). Raises on a timeout or a
        failing manager; each caller says what that means for it.
        """
        asked = query.strip() or None
        # Passed on: a manager may filter on what the caller configured.
        extra = {"run_config": context.run_config}
        async with asyncio.timeout(self.recall_timeout_s):
            page = await self._fitting_page(
                context.user_id, agent, query=asked, cursor=None, budget=self.max_chars, **extra
            )
            if asked and not page.items:
                page = await self._fitting_page(
                    context.user_id, agent, query=None, cursor=None, budget=self.max_chars, **extra
                )
        return page

    async def recall_block(self, agent: BaseAgent, context: "InteractionContext") -> str:
        """The markdown the model is given at the start of the turn; empty for none.

        Asked once per turn, under a timeout: a second request of the same turn gets
        the same text, and a manager that is slow or fails means no memory this time,
        never a failed turn.
        """
        key = (
            getattr(context, "conversation_id", None),
            getattr(context, "turn_id", None) or getattr(context, "interaction_id", None),
            agent.name,
        )
        cacheable = key[1] is not None
        if cacheable and key in self._turns:
            self._turns.move_to_end(key)
            return self._turns[key]

        question = ""
        agent_input = getattr(context, "agent_input", None)
        if agent_input is not None and getattr(agent_input, "content", None):
            question = (agent_input.content[0].text or "").strip()
        block = ""
        try:
            page = await self._turn_page(agent, context, question)
            block = render_block(
                page.items, total=page.total, next_cursor=page.next_cursor, query=question or None
            )
        except Exception as exc:
            get_logger().warning(f"memory: recall skipped: {type(exc).__name__}")
            get_logger().debug(f"memory: recall failure detail: {exc}")
        if cacheable:
            self._turns[key] = block
            while len(self._turns) > _CACHED_TURNS:
                self._turns.popitem(last=False)
        return block

    async def recall(
        self,
        agent: BaseAgent,
        query: Annotated[
            str,
            Field(
                description="Words to look for. Empty for the most recent facts.", alias="question"
            ),
        ] = "",
        cursor: Annotated[
            str, Field(description="Where the next page starts, as the previous answer gives it.")
        ] = "",
        run_config: dict[str, Any] | None = None,
    ) -> str:
        """Read what is remembered about the user, a page at a time.

        Without arguments: the most recent. With a query: the best matches. With the
        cursor of a previous answer: the next page.
        """
        user_id = run_config.get("user_id") if run_config else None
        if not user_id:
            return "Memory is not available: no user_id."
        asked = query.strip() or None
        try:
            page = await self._fitting_page(
                user_id, agent, query=asked, cursor=cursor or None, budget=RECALL_TOOL_CHARS
            )
        except Exception as exc:
            get_logger().warning(f"memory: recall failed: {type(exc).__name__}")
            get_logger().debug(f"memory: recall failure detail: {exc}")
            return "Memory is not available right now."
        if not page.items:
            return f'No memory matches "{asked}".' if asked else "Nothing is remembered yet."
        return render_block(page.items, total=page.total, next_cursor=page.next_cursor, query=asked)

    async def forget(
        self,
        agent: BaseAgent,
        memory_id: Annotated[
            str, Field(description="The fact's id, as shown with it.", alias="id")
        ],
        run_config: dict[str, Any] | None = None,
    ) -> str:
        """Remove one remembered fact, when the user asks to forget it or it is no longer true."""
        # Only one of this user's, or one nobody wrote (added by hand, seen by every user).
        user_id = (run_config or {}).get("user_id")
        if not user_id:
            return "Memory is not available: no user_id."
        memory_id = memory_id.strip()
        try:
            found = await self.get_memory(memory_id)
            # Another user's memory is answered as one that does not exist: saying it
            # exists would tell the caller something of another user's.
            if found is None or found.user_id not in (None, user_id):
                return f"No memory has the id {memory_id!r}."
            done = await self.delete_memory(memory_id)
        except Exception as exc:
            get_logger().warning(f"memory: forget failed: {type(exc).__name__}")
            get_logger().debug(f"memory: forget failure detail: {exc}")
            return "Memory is not available right now: nothing was forgotten."
        return "Forgotten." if done else f"No memory has the id {memory_id!r}."

    @abstractmethod
    async def get_memory(self, memory_id: str) -> Memory | None:
        """Retrieve a single memory by ID. Returns None if not found."""
        ...

    @abstractmethod
    async def delete_memory(self, memory_id: str) -> bool:
        """Delete a single memory by ID. Returns True if deleted, False if not found."""
        ...

    @abstractmethod
    async def reset_memory(self, user_id: str, agent_name: str | None = None) -> None:
        """Clear all memories for a user, optionally filtered by agent name."""
        ...

    @abstractmethod
    async def complete_reset(self) -> None:
        """Clear all memories for all users and all agents."""
        ...
