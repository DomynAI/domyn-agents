"""A tag is a class attribute: the class registers under it, a mapping naming it
loads, and a dump writes it back."""

from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from domyn.agents.audio import Transcriber
from domyn.agents.core.tagged import TaggedModel
from domyn.agents.instructions.sources import InstructionsSource, LocalDirInstructionsSource
from domyn.agents.skills.runtime import SkillsRuntime
from domyn.agents.skills.selectors import AllSkillsSelector, SkillSelector
from domyn.agents.skills.sources import InMemorySkillSource, LocalDirSkillSource, SkillSource


class Family(TaggedModel):
    _registry: ClassVar[dict[str, type["Family"]]] = {}


class One(Family):
    type: ClassVar[str] = "one"
    value: int = 0


class TestRegistration:
    def test_a_class_registers_under_its_tag_in_the_nearest_registry(self) -> None:
        assert Family._registry == {"one": One}

    def test_a_subclass_with_no_tag_of_its_own_replaces_nothing(self) -> None:
        class Tweaked(One):
            pass

        assert Tweaked.type == "one"
        assert Family._registry == {"one": One}

    def test_a_tag_with_no_registry_above_it_is_refused(self) -> None:
        with pytest.raises(TypeError, match="no base above it has a _registry"):

            class Orphan(TaggedModel):
                type: ClassVar[str] = "orphan"

    @pytest.mark.parametrize(
        ("base", "tags"),
        [
            (SkillSource, {"memory", "local_dir", "resource", "remote"}),
            (InstructionsSource, {"memory", "local_dir", "resource"}),
            (SkillSelector, {"index", "all", "explicit", "llm", "decision"}),
            (Transcriber, {"local", "openai"}),
        ],
    )
    def test_the_built_in_types_are_registered(self, base: Any, tags: set[str]) -> None:
        assert tags <= set(base._registry)
        assert "type" not in base.model_fields


class TestTheMapping:
    def test_one_naming_the_class_loads(self) -> None:
        assert One.model_validate({"type": "one", "value": 3}) == One(value=3)

    def test_one_naming_another_class_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="type 'two' is not One's"):
            One.model_validate({"type": "two"})

    def test_a_dump_names_the_type_and_loads_back(self) -> None:
        dumped = One(value=3).model_dump()
        assert dumped == {"type": "one", "value": 3}
        assert One.model_validate(dumped) == One(value=3)


class TestTheRuntimes:
    def test_a_source_mapping_is_built_as_its_class(self, tmp_path: Any) -> None:
        runtime = SkillsRuntime(
            source={"type": "local_dir", "paths": [str(tmp_path)]}, selector={"type": "all"}
        )
        assert isinstance(runtime.source, LocalDirSkillSource)
        assert isinstance(runtime.selector, AllSkillsSelector)

    def test_a_source_dumps_with_its_type(self) -> None:
        assert InMemorySkillSource(skills={"a": "b"}).model_dump()["type"] == "memory"
        assert LocalDirInstructionsSource(paths=[]).model_dump()["type"] == "local_dir"
