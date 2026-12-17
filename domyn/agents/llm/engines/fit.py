"""Which quant and how much context fit in the memory a machine has.

Pure arithmetic over the manifest's figures, so it runs in ``domyn setup`` with no
engine installed and no network, and is tested against made-up machines.

The numbers are the model card's (Apple M4 Pro, Metal, flash attention, one slot), read
as a straight line: the KV cache, always stored as f16, is the same per token at any
context, the compute buffers grow with it. They are estimates, kept in ``model.json`` so
a measurement changes a file and not the code.
"""

from dataclasses import dataclass

from domyn.agents.llm.engines.manifest import GIB, Model, ModelFile

CONTEXT_STEPS = (256 * 1024, 128 * 1024, 64 * 1024)
"""Contexts tried, largest first. A smaller one can still be typed in setup."""

HEADROOM_FLOOR = 2 * GIB
HEADROOM_SHARE = 0.15


@dataclass(frozen=True)
class FitPlan:
    file: ModelFile
    context: int
    need_bytes: int
    """Weights, KV cache and compute buffers; the headroom is left on top of it."""
    budget_bytes: int

    cache_flags = ("-ctk", "f16", "-ctv", "f16")
    """The KV cache is always f16, written out so a change of llama.cpp's default changes nothing."""


def headroom(budget_bytes: int) -> int:
    """What is left alone for the operating system and the other programs."""
    return max(HEADROOM_FLOOR, int(budget_bytes * HEADROOM_SHARE))


def _files(model: Model, quant: str | None) -> tuple[ModelFile, ...]:
    """Every file, least quantized first, or only the one ``quant`` names."""
    if quant is None:
        return model.files
    chosen = model.file_for(quant)
    return (chosen,) if chosen is not None else ()


def need_bytes(model: Model, file: ModelFile, context: int) -> int:
    memory = model.memory
    kv = memory.kv_bytes_per_token * context
    buffers = max(memory.buffer_floor_bytes, memory.buffer_bytes_per_token * context)
    return file.size + kv + buffers


def fit(
    model: Model,
    budget_bytes: int,
    *,
    quant: str | None = None,
) -> FitPlan | None:
    """The best way to run ``model`` in ``budget_bytes``, or ``None`` when no way fits.

    Files come least quantized first (``quant`` names one); for each, the largest of
    ``CONTEXT_STEPS`` that fits with the headroom left over. A more quantized file is only
    reached when the previous one fits at none of them.
    """
    files = _files(model, quant)
    for file in files:
        for context in CONTEXT_STEPS:
            if context > model.max_context or context < model.min_context:
                continue
            need = need_bytes(model, file, context)
            if need + headroom(budget_bytes) <= budget_bytes:
                return FitPlan(file, context, need, budget_bytes)
    return None


def smallest_requirement(model: Model, quant: str | None = None) -> int:
    """The budget the smallest way to run ``model`` needs, headroom included.

    What "this machine is too small" says in numbers: ``fit`` returns ``None`` below it.
    """
    smallest = min(need_bytes(model, file, min(CONTEXT_STEPS)) for file in _files(model, quant))
    # headroom() depends on the budget, so find the budget it is satisfied at.
    budget = smallest + HEADROOM_FLOOR
    while budget - headroom(budget) < smallest:
        budget = int(budget * 1.02) + 1
    return budget
