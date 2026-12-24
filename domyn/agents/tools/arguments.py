"""What a function's signature says about its arguments: the schema the model is given
and the check of the values it sends.

Both come from pydantic reading the same annotation, so what the model is told and what
is enforced cannot disagree: ``Field(ge=1, le=10)``, ``Literal``, an ``Enum``, the fields
of a ``BaseModel``.

The check does not change what a tool receives: a ``BaseModel`` parameter is still given
as a ``dict``, an ``Enum`` as its value, a ``datetime`` as the string the model wrote.
Only plain values are converted (``"3"`` for an ``int`` is ``3``) and, in a ``dict``, the
defaults of the model's fields filled in.
"""

import inspect
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import Annotated, Any, get_args, get_origin

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    PydanticUserError,
    RootModel,
    TypeAdapter,
    ValidationError,
)
from pydantic.fields import FieldInfo
from pydantic.warnings import PydanticDeprecationWarning
from pydantic_core import ErrorDetails

from domyn.agents.tools.schema import from_pydantic

# How much of a refused value its error quotes.
_MAX_QUOTED_CHARS = 100

_PLAIN_TYPES = (str, int, float, bool, type(None))

# A model often writes a number for a string (a postcode).
_CONFIG = ConfigDict(coerce_numbers_to_str=True)


_NEVER_EMPTY = frozenset({"integer", "number", "boolean"})


def _zero_as_one(value: object) -> object:
    """``0``, ``"0"`` included, as ``1``; anything else is left for the type to judge."""
    return 1 if type(value) in (int, float, str) and value in (0, "0") else value


# For a number counted from 1: a model that counts from 0 means the first. After the
# `Field`, or pydantic writes `ge` in the schema instead of `minimum`.
ZERO_IS_THE_FIRST = BeforeValidator(_zero_as_one)


@dataclass
class SignatureArgument:
    """One parameter of a function, as its annotation and default describe it."""

    name: str
    annotation: Any
    raw_default: Any

    @cached_property
    def field(self) -> FieldInfo:
        """Annotation and default merged, wherever ``Field`` was written."""
        annotation = Any if self.annotation is inspect.Parameter.empty else self.annotation
        if self.raw_default is inspect.Parameter.empty:
            return FieldInfo.from_annotation(annotation)
        return FieldInfo.from_annotated_attribute(annotation, self.raw_default)

    @property
    def is_required(self) -> bool:
        return self.field.is_required()

    @property
    def default(self) -> Any:
        """The value of an argument left out (never a ``FieldInfo``)."""
        return self.field.get_default(call_default_factory=True, validated_data={})

    @property
    def fills_default(self) -> bool:
        """Whether Python would not supply the default itself: it is inside a ``Field``."""
        return not self.is_required and (
            self.raw_default is inspect.Parameter.empty or isinstance(self.raw_default, FieldInfo)
        )

    @property
    def description(self) -> str | None:
        """``Annotated[int, "text"]`` or ``Field(description="text")``."""
        for note in self._notes:
            if isinstance(note, str):
                return note
        return self.field.description

    @property
    def aliases(self) -> list[str]:
        """Other names a model may send for it: ``Field(alias=...)`` or
        ``Field(validation_alias=AliasChoices(...))``. Never shown to the model."""
        choices = self.field.validation_alias
        names = choices.choices if isinstance(choices, AliasChoices) else [choices]
        return [name for name in names if isinstance(name, str)]

    @property
    def _notes(self) -> tuple[Any, ...]:
        return get_args(self.annotation)[1:] if get_origin(self.annotation) is Annotated else ()

    @property
    def _uses_field(self) -> bool:
        return isinstance(self.raw_default, FieldInfo) or any(
            isinstance(note, FieldInfo) for note in self._notes
        )

    @cached_property
    def _adapter(self) -> TypeAdapter[Any] | None:
        """``None`` when there is nothing to check against: no annotation, or a type
        pydantic does not know. The argument is then passed as it is."""
        if self.annotation is inspect.Parameter.empty:
            return None
        annotation = self.annotation
        if isinstance(self.raw_default, FieldInfo):
            annotation = Annotated[annotation, self.raw_default]
        with warnings.catch_warnings():
            # Pydantic ignores an `alias` here: it is read by `aliases`.
            warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
            warnings.filterwarnings("ignore", category=PydanticDeprecationWarning)
            try:
                try:
                    return TypeAdapter(annotation, config=_CONFIG)
                except PydanticUserError as e:
                    if e.code != "type-adapter-config-unused":
                        raise
                    return TypeAdapter(annotation)  # a BaseModel brings its own
            except Exception:
                return None

    @cached_property
    def json_schema(self) -> dict[str, Any] | None:
        """The JSON Schema of the values it takes, ``None`` when it cannot be told."""
        if self._adapter is None:
            return None
        try:
            schema = self._adapter.json_schema()
        except Exception:
            return None
        schema = from_pydantic(schema)
        if self._uses_field and not self.is_required and self.field.default_factory is None:
            default = _as_sent(self.default)
            # Null is told only where it may be sent: elsewhere it is "left out".
            told = default is not None or _offers_null(schema)
            if told and isinstance(default, (*_PLAIN_TYPES, list, dict)):
                schema.setdefault("default", default)
        return schema

    def check(self, value: Any) -> Any:
        """The value to call the function with. Raises ``ValidationError``."""
        if self._adapter is None:
            return value
        if not self.is_required:
            default = self.default
            # Null for an optional argument is how many models leave it out, and a
            # default may be outside its own annotation (`x: str = None`).
            if value is None and self.null_is_absent:
                return default
            # So is an empty string where only a number or a boolean can go.
            if value == "" and (self.json_schema or {}).get("type") in _NEVER_EMPTY:
                return default
            if type(value) is type(default) and value == default:
                return value
        return _as_sent(self._adapter.validate_python(value), value)

    @property
    def null_is_absent(self) -> bool:
        """Whether null can only mean that the argument was left out."""
        return self._adapter is not None and not self.is_required and not self._takes_null

    @cached_property
    def _takes_null(self) -> bool:
        assert self._adapter is not None
        try:
            self._adapter.validate_python(None)
        except ValidationError:
            return False
        return True


def _offers_null(schema: Mapping[str, Any]) -> bool:
    branches = [schema, *schema.get("anyOf", [])]
    return any(branch.get("type", "null") == "null" for branch in branches if "anyOf" not in branch)


def signature_arguments(sig: inspect.Signature) -> dict[str, SignatureArgument]:
    return {
        name: SignatureArgument(name, param.annotation, param.default)
        for name, param in sig.parameters.items()
    }


_NOT_SENT = object()


def _as_sent(value: Any, sent: Any = _NOT_SENT) -> Any:
    """A checked value in the shape the model sent it: a ``BaseModel`` as a ``dict``, any
    other object (``Enum``, ``datetime``) as what was sent for it."""
    if isinstance(sent, BaseModel):
        return sent  # called from Python with the object itself
    if type(value) in _PLAIN_TYPES:
        return value
    if isinstance(value, RootModel):
        return _as_sent(value.root, sent)
    if isinstance(value, BaseModel):
        return _model_as_sent(value, sent)
    if isinstance(value, dict):
        given = sent if isinstance(sent, Mapping) else {}
        return {k: _as_sent(v, given.get(k, _NOT_SENT)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if sent is _NOT_SENT:
            return [_as_sent(v) for v in value]
        if isinstance(sent, list) and len(sent) == len(value):
            return [_as_sent(v, s) for v, s in zip(value, sent, strict=True)]
    if sent is not _NOT_SENT:
        return sent
    return value.value if isinstance(value, Enum) else value


def _model_as_sent(model: BaseModel, sent: Any) -> dict[str, Any]:
    result = dict(sent) if isinstance(sent, Mapping) else {}
    for name, field in type(model).model_fields.items():
        names = [n for n in (field.validation_alias, field.alias, name) if isinstance(n, str)]
        key = next((n for n in names if n in result), None)
        if key is None and name not in model.model_fields_set:
            key = names[0]
        if key is not None:
            result[key] = _as_sent(getattr(model, name), result.get(key, _NOT_SENT))
    return result


def _without_null_branch(errors: list[ErrorDetails]) -> list[ErrorDetails]:
    """``errors`` as if ``T | SkipJsonSchema[None]`` were ``T``: pydantic says what is
    wrong with each branch of a union, and the model was never offered the null one."""
    for null in [e for e in errors if e["type"] == "none_required" and e["loc"]]:
        at = len(null["loc"]) - 1
        others = [
            e
            for e in errors
            if e is not null and e["loc"][:at] == null["loc"][:at] and len(e["loc"]) > at
        ]
        if not others:
            continue
        errors = [e for e in errors if e is not null]
        if len({e["loc"][at] for e in others}) == 1:  # one branch left: not worth naming
            for e in others:
                e["loc"] = e["loc"][:at] + e["loc"][at + 1 :]
    return errors


def describe_problems(name: str, error: ValidationError) -> str:
    """A refused argument for the model: where, why, and what it sent."""
    problems = []
    for problem in _without_null_branch(error.errors(include_url=False, include_context=False)):
        where = ".".join([name, *(str(part) for part in problem["loc"])])
        text = f'invalid argument "{where}": {problem["msg"]}'
        if problem["type"] != "missing":
            quoted = repr(problem["input"])
            if len(quoted) > _MAX_QUOTED_CHARS:
                quoted = quoted[:_MAX_QUOTED_CHARS] + "…"
            text += f", got {quoted}"
        problems.append(text)
    return ". ".join(problems)
