"""A model whose kind is named by a ``type`` tag that belongs to its class.

Resources, skill sources, instruction sources and skill selectors are declared in a
configuration as ``{type: <tag>, ...}`` and built as the class registered under the
tag. The tag is a class attribute, not a field: it says which class an instance is,
so it cannot disagree with it, and a class registers under it when it is defined.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, SerializerFunctionWrapHandler, model_serializer, model_validator


class TaggedModel(BaseModel):
    """A base for a family of types resolved by tag.

    The family's base declares ``_registry: ClassVar[dict[str, type[...]]] = {}``;
    each concrete class sets ``type: ClassVar[str] = "<tag>"`` and is registered
    under it in the nearest registry above it. A class that sets no tag of its own
    (an intermediate base, or a subclass that only changes behaviour) registers
    nothing, so it never replaces its parent under the parent's tag.
    """

    type: ClassVar[str]
    """The tag a configuration names the class by."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        tag = cls.__dict__.get("type")
        if not isinstance(tag, str) or not tag:
            return
        for klass in cls.__mro__:
            registry = klass.__dict__.get("_registry")
            if isinstance(registry, dict):
                registry[tag] = cls
                return
        raise TypeError(f"{cls.__name__} sets type {tag!r} but no base above it has a _registry")

    @model_validator(mode="before")
    @classmethod
    def _take_type(cls, data: Any) -> Any:
        """A configuration's mapping names its type; the class already is one. The
        key is taken out, so a model with ``extra="forbid"`` still refuses every other
        key it does not have, and a mapping naming another class is refused."""
        if not isinstance(data, dict) or "type" not in data:
            return data
        own = getattr(cls, "type", None)
        if own is not None and data["type"] != own:
            raise ValueError(f"type {data['type']!r} is not {cls.__name__}'s ({own!r})")
        return {key: value for key, value in data.items() if key != "type"}

    @model_serializer(mode="wrap")
    def _with_type(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Dumped with its ``type``, so what ``model_dump`` writes loads back."""
        dumped = handler(self)
        tag = getattr(self, "type", None)
        return {"type": tag, **dumped} if isinstance(tag, str) else dumped
