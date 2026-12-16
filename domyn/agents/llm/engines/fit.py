"""Which quant and how much context fit in the memory a machine has.

Pure arithmetic over the manifest's figures, so it runs in ``domyn setup`` with no
engine installed and no network, and is tested against made-up machines.

The numbers are the model card's (Apple M4 Pro, Metal, flash attention, one slot), read
as a straight line: the KV cache is the same per token at any context, the compute
buffers grow with it. They are estimates, kept in ``model.json`` so a measurement
changes a file and not the code.
"""

from dataclasses import dataclass

from domyn.agents.llm.engines.manifest import GIB, Model, ModelFile

CONTEXT_STEPS = (256 * 1024, 128 * 1024, 64 * 1024, 32 * 1024, 16 * 1024)
"""Contexts tried, largest first. A step below the model's ``min_context`` is never used."""

HEADROOM_FLOOR = 2 * GIB
HEADROOM_SHARE = 0.15


@dataclass(frozen=True)
class FitPlan:
    file: ModelFile
    context: int
    kv_type: str
    """``f16`` or ``q8_0``: how the server stores the KV cache."""
    need_bytes: int
    """Weights, KV cache and compute buffers; the headroom is left on top of it."""
    budget_bytes: int

    @property
    def cache_flags(self) -> tuple[str, ...]:
        return ("-ctk", "q8_0", "-ctv", "q8_0") if self.kv_type == "q8_0" else ()


def headroom(budget_bytes: int) -> int:
    """What is left alone for the operating system and the other programs."""
    return max(HEADROOM_FLOOR, int(budget_bytes * HEADROOM_SHARE))


def kv_type_for(model: Model, context: int) -> str:
    return "q8_0" if context > model.memory.q8_kv_above_context else "f16"


def need_bytes(model: Model, file: ModelFile, context: int) -> int:
    memory = model.memory
    kv = memory.kv_bytes_per_token_f16 * context
    if kv_type_for(model, context) == "q8_0":
        kv //= 2
    buffers = max(memory.buffer_floor_bytes, memory.buffer_bytes_per_token * context)
    return file.weights_bytes + kv + buffers


def fit(
    model: Model,
    budget_bytes: int,
    *,
    quant: str | None = None,
    max_context: int | None = None,
) -> FitPlan | None:
    """The best way to run ``model`` in ``budget_bytes``, or ``None`` when no way fits.

    Files come best first (``quant`` names one, bypassing the automatic ladder); for each,
    the largest context that fits with the headroom left over. The first file with any
    context at least ``min_context`` wins, so a smaller quant is only reached when the
    better one cannot hold even the smallest context.
    """
    if quant is not None:
        chosen = model.file_for(quant)
        files: tuple[ModelFile, ...] = (chosen,) if chosen is not None else ()
    else:
        files = model.ladder()
    ceiling = min(model.max_context, max_context or model.max_context)
    for file in files:
        for context in CONTEXT_STEPS:
            if context > ceiling or context < model.min_context:
                continue
            need = need_bytes(model, file, context)
            if need + headroom(budget_bytes) <= budget_bytes:
                return FitPlan(file, context, kv_type_for(model, context), need, budget_bytes)
    return None


def smallest_requirement(model: Model, quant: str | None = None) -> int:
    """The budget the smallest way to run ``model`` needs, headroom included.

    What "this machine is too small" says in numbers: ``fit`` returns ``None`` below it.
    """
    chosen = model.file_for(quant) if quant else None
    files = (chosen,) if chosen is not None else model.ladder()
    needs = [need_bytes(model, file, model.min_context) for file in files]
    smallest = min(needs)
    # headroom() depends on the budget, so find the budget it is satisfied at.
    budget = smallest + HEADROOM_FLOOR
    while budget - headroom(budget) < smallest:
        budget = int(budget * 1.02) + 1
    return budget
