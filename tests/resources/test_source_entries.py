"""A skills or instructions ``source`` written as a list of entries, or as the one
mapping written before: both load the same source, and the list is what is written."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from domyn.agents.agents import Agent
from domyn.agents.instructions.sources import (
    LocalDirInstructionsSource,
    ResourceInstructionsSource,
)
from domyn.agents.loader import ConfigurationV1
from domyn.agents.resources import ResourceError
from domyn.agents.resources.source_entries import (
    combine_sources,
    combined_source,
    listed_sources,
    source_entries,
    written_source,
)
from domyn.agents.skills import SkillQuery
from domyn.agents.skills.sources import ResourceSkillSource

_LLM = {
    "name": "p",
    "type": "vllm",
    "model_name": "m",
    "url": "http://localhost:8000/v1/chat/completions",
}


class TestTheEntries:
    def test_a_resource_mapping_is_one_entry_per_resource(self) -> None:
        source = {
            "type": "resource",
            "resource": [{"id": "autodiscovery", "path": "skills"}, "skills"],
        }
        assert source_entries(source) == [
            {"type": "resource", "id": "autodiscovery", "path": "skills"},
            {"type": "resource", "id": "skills"},
        ]

    def test_a_bare_id_is_one_entry(self) -> None:
        assert source_entries({"type": "resource", "resource": "team"}) == [
            {"type": "resource", "id": "team"}
        ]

    def test_a_local_dir_mapping_is_one_entry_per_path(self) -> None:
        source = {"type": "local_dir", "paths": ["a", "b"]}
        assert source_entries(source) == [
            {"type": "local_dir", "path": "a"},
            {"type": "local_dir", "path": "b"},
        ]

    def test_any_other_mapping_is_one_entry_as_it_is(self) -> None:
        source = {"type": "memory", "skills": {"a": "body"}}
        assert source_entries(source) == [source]

    def test_a_list_is_its_entries_the_old_form_inside_it_expanded(self) -> None:
        listed = [
            {"type": "resource", "id": "a"},
            {"type": "resource", "resource": ["b", "c"]},
        ]
        assert [e["id"] for e in source_entries(listed)] == ["a", "b", "c"]

    def test_a_path_on_a_resource_mapping_is_left_for_its_class_to_refuse(self) -> None:
        source = {"type": "resource", "resource": "team", "path": "skills"}
        assert source_entries(source) == [source]


class TestCombining:
    @pytest.mark.parametrize(
        "source",
        [
            {"type": "resource", "resource": [{"id": "autodiscovery", "path": "skills"}, "skills"]},
            {"type": "resource", "resource": "team"},
            {"type": "resource", "resource": [{"id": "project", "walk": True}]},
            {"type": "local_dir", "paths": ["a", "b"]},
            {"type": "memory", "soul": "s"},
        ],
    )
    def test_written_and_read_back_it_is_the_same_source(self, source: dict[str, Any]) -> None:
        listed = written_source(source)
        assert isinstance(listed, list)
        assert source_entries(combined_source(listed)) == source_entries(source)

    def test_a_mapping_is_returned_as_it_is(self) -> None:
        source = {"type": "resource", "resource": "team"}
        assert combined_source(source) is source

    def test_an_empty_list_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no entry"):
            combined_source([])

    def test_an_entry_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ValueError, match="each entry of 'source'"):
            combined_source(["team"])

    def test_entries_of_two_types_are_refused(self) -> None:
        with pytest.raises(ValueError, match="resource, local_dir"):
            combined_source([{"type": "resource", "id": "a"}, {"type": "local_dir", "path": "b"}])

    def test_two_entries_of_a_type_that_takes_one_are_refused(self) -> None:
        with pytest.raises(ValueError, match="one at most"):
            combined_source([{"type": "memory", "soul": "a"}, {"type": "memory", "soul": "b"}])

    def test_a_local_dir_entry_with_a_key_it_does_not_take_is_refused(self) -> None:
        with pytest.raises(ValueError, match="type, path"):
            combined_source([{"type": "local_dir", "paths": ["a"], "extra": 1}])

    def test_walk_on_a_local_dir_entry_is_refused_pointing_to_resources(self) -> None:
        with pytest.raises(ValueError, match="resource entry"):
            combined_source([{"type": "local_dir", "path": "a", "walk": True}])


class TestAConfiguration:
    def test_every_agents_sources_are_listed_and_combined_back(self) -> None:
        raw = {
            "agents": [
                {
                    "name": "A",
                    "skills": {"source": {"type": "resource", "resource": "team"}},
                    "standing_instructions": {"source": {"type": "memory", "soul": "s"}},
                }
            ]
        }
        listed = listed_sources(raw)
        assert listed["agents"][0]["skills"]["source"] == [{"type": "resource", "id": "team"}]
        assert listed["agents"][0]["standing_instructions"]["source"] == [
            {"type": "memory", "soul": "s"}
        ]
        # A copy: the configuration given is left as it was.
        assert raw["agents"][0]["skills"]["source"] == {"type": "resource", "resource": "team"}
        assert combine_sources(listed) == raw

    def test_a_list_that_cannot_be_combined_is_left_for_the_loader(self) -> None:
        mixed = [{"type": "resource", "id": "a"}, {"type": "local_dir", "path": "b"}]
        raw = {"agents": [{"name": "A", "skills": {"source": mixed}}]}
        assert combine_sources(raw)["agents"][0]["skills"]["source"] == mixed


def _config(tmp_path: Path, **agent: Any) -> dict[str, Any]:
    folder = tmp_path / "team"
    (folder / "skills" / "review").mkdir(parents=True, exist_ok=True)
    (folder / "skills" / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: d\n---\nbody\n", encoding="utf-8"
    )
    (folder / "deeper").mkdir(exist_ok=True)
    (folder / "SOUL.md").write_text("soul\n", encoding="utf-8")
    (folder / "deeper" / "AGENTS.md").write_text("deeper\n", encoding="utf-8")
    return {
        "version": "1.0",
        "entrypoint": "A",
        "llm_providers": [_LLM],
        "resources": [{"id": "team", "type": "local_dir", "paths": [str(folder)]}],
        "agents": [
            {"name": "A", "description": "d", "instruction": "i", "llm_provider": "p", **agent}
        ],
    }


def _agent(raw: dict[str, Any]) -> Agent:
    (agent,) = [a for a in ConfigurationV1.from_dict(raw).agents if isinstance(a, Agent)]
    return agent


class TestLoading:
    def test_both_forms_load_the_same_skills(self, tmp_path: Path) -> None:
        old = _agent(
            _config(
                tmp_path,
                skills={
                    "source": {"type": "resource", "resource": [{"id": "team", "path": "skills"}]}
                },
            )
        )
        new = _agent(
            _config(
                tmp_path,
                skills={"source": [{"type": "resource", "id": "team", "path": "skills"}]},
            )
        )
        for agent in (old, new):
            assert agent.skills is not None
            assert isinstance(agent.skills.source, ResourceSkillSource)
            assert agent.skills.source.bound
            index = asyncio.run(agent.skills.source.index(SkillQuery(task="")))
            assert [s.name for s in index.skills] == ["review"]

    def test_a_walked_entry_walks(self, tmp_path: Path) -> None:
        agent = _agent(
            _config(
                tmp_path,
                standing_instructions={
                    "source": [{"type": "resource", "id": "team", "walk": True}]
                },
            )
        )
        assert agent.standing_instructions is not None
        source = agent.standing_instructions.source
        assert isinstance(source, ResourceInstructionsSource)
        loaded = asyncio.run(source.load())
        assert [p.text for p in loaded.parts] == ["soul", "deeper"]

    def test_a_local_dir_list_loads_its_paths_flat(self, tmp_path: Path) -> None:
        raw = _config(tmp_path)
        team = tmp_path / "team"
        agent = _agent(
            {
                **raw,
                "agents": [
                    {
                        **raw["agents"][0],
                        "standing_instructions": {
                            "source": [{"type": "local_dir", "path": str(team)}]
                        },
                    }
                ],
            }
        )
        assert agent.standing_instructions is not None
        source = agent.standing_instructions.source
        assert isinstance(source, LocalDirInstructionsSource)
        assert source.paths == [team] and source.walked_paths() == []
        loaded = asyncio.run(source.load())
        assert [p.text for p in loaded.parts] == ["soul"]

    def test_the_old_local_dir_mapping_walks_its_autodiscovery_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """As ``domyn setup`` wrote it before resources: ``.domyn`` and ``.agents`` are
        walked because of how they are written, with no ``walk`` key."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".domyn" / "sub").mkdir(parents=True)
        (tmp_path / ".domyn" / "AGENTS.md").write_text("top\n", encoding="utf-8")
        (tmp_path / ".domyn" / "sub" / "AGENTS.md").write_text("nested\n", encoding="utf-8")
        agent = _agent(
            _config(
                tmp_path,
                standing_instructions={
                    "source": {"type": "local_dir", "paths": [".domyn", ".agents"]}
                },
            )
        )
        assert agent.standing_instructions is not None
        loaded = asyncio.run(agent.standing_instructions.source.load())
        assert [p.text for p in loaded.agent] == ["top", "nested"]

    def test_a_memory_entry_loads(self, tmp_path: Path) -> None:
        agent = _agent(
            _config(tmp_path, standing_instructions={"source": [{"type": "memory", "soul": "s"}]})
        )
        assert agent.standing_instructions is not None
        assert asyncio.run(agent.standing_instructions.source.load()).text

    def test_two_types_in_one_list_refuse_the_configuration(self, tmp_path: Path) -> None:
        raw = _config(
            tmp_path,
            skills={
                "source": [
                    {"type": "resource", "id": "team"},
                    {"type": "local_dir", "path": str(tmp_path)},
                ]
            },
        )
        with pytest.raises(ResourceError, match="all of one type"):
            ConfigurationV1.from_dict(raw)

    def test_an_entry_naming_an_undeclared_resource_is_refused(self, tmp_path: Path) -> None:
        raw = _config(tmp_path, skills={"source": [{"type": "resource", "id": "nope"}]})
        with pytest.raises(ResourceError, match="nope"):
            ConfigurationV1.from_dict(raw)
