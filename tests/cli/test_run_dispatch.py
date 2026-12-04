"""Tests for `resolve_agent_from_file` against the saved default config path.

The default config is a real ConfigurationV1 file, loaded through the same
`resolve_agent_from_file` a `.yaml` file handed to `domyn run` explicitly
would use — `allow_setup=True` is what makes the default-config call
different. These tests cover what that adds on top of a plain
`load_application_from_file` call: running the wizard when nothing usable
exists yet, and threading skill directories through as extra workspace roots
rather than freezing them into the YAML.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from domyn.agents.interfaces.cli import Theme
from domyn.agents.interfaces.cli import config as cfg
from domyn.agents.interfaces.cli import select as select_mod

from domyn.agents.cli.commands.run.command import resolve_agent_from_file  # isort: skip


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg, "GLOBAL_DIR", tmp_path / "home" / ".domyn")
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture(autouse=True)
def force_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(select_mod, "_interactive", lambda theme: False)


@pytest.fixture
def theme() -> Theme:
    return Theme.build(allow_animation=False)


@pytest.mark.asyncio
class TestNoConfigYet:
    async def test_the_wizard_runs_and_the_agent_loads(self, theme: Theme) -> None:
        with (
            patch(
                "builtins.input",
                side_effect=[
                    "openai",
                    "",
                    "",
                    "gpt-4o-mini",
                    "",
                    "",
                    "",
                    "",
                ],
            ),
            patch("domyn.agents.cli.commands.run.command.console", MagicMock()),
        ):
            resolved = await resolve_agent_from_file(cfg.config_path(), theme, allow_setup=True)

        assert resolved is not None
        agent, raw = resolved
        assert agent.name == "Assistant"
        assert raw["entrypoint"] == "Assistant"

    async def test_aborting_the_wizard_returns_none(self, theme: Theme) -> None:
        with (
            patch("builtins.input", side_effect=EOFError),
            patch("domyn.agents.cli.commands.run.command.console", MagicMock()),
        ):
            resolved = await resolve_agent_from_file(cfg.config_path(), theme, allow_setup=True)

        assert resolved is None


@pytest.mark.asyncio
class TestAnExistingConfig:
    async def test_a_usable_config_loads_without_prompting(self, theme: Theme) -> None:
        with (
            patch(
                "builtins.input",
                side_effect=[
                    "openai",
                    "",
                    "",
                    "gpt-4o-mini",
                    "",
                    "",
                    "",
                    "",
                ],
            ),
            patch("domyn.agents.cli.commands.run.command.console", MagicMock()),
        ):
            await resolve_agent_from_file(cfg.config_path(), theme, allow_setup=True)

        with (
            patch("builtins.input", side_effect=AssertionError("should not prompt")),
            patch("domyn.agents.cli.commands.run.command.console", MagicMock()),
        ):
            resolved = await resolve_agent_from_file(cfg.config_path(), theme, allow_setup=True)

        assert resolved is not None
        agent, _ = resolved
        assert agent.name == "Assistant"

    async def test_an_incomplete_config_re_runs_the_wizard(self, theme: Theme) -> None:
        cfg.config_path().parent.mkdir(parents=True, exist_ok=True)
        cfg.config_path().write_text(
            yaml.safe_dump(
                {
                    "version": "1.0",
                    "entrypoint": "Assistant",
                    "llm_providers": [{"name": "default_provider", "type": "openai"}],
                    "agents": [
                        {
                            "name": "Assistant",
                            "description": "d",
                            "instruction": "i",
                            "llm_provider": "default_provider",
                            "planner_strategy": "tool_use_thought",
                        }
                    ],
                    "planner_strategies": [
                        {"name": "tool_use_thought", "type": "tool_use_thought"}
                    ],
                }
            ),
            encoding="utf-8",
        )

        with (
            patch(
                "builtins.input",
                side_effect=[
                    "openai",
                    "",
                    "",
                    "gpt-4o-mini",
                    "",
                    "",
                    "",
                    "",
                ],
            ),
            patch("domyn.agents.cli.commands.run.command.console", MagicMock()),
        ):
            resolved = await resolve_agent_from_file(cfg.config_path(), theme, allow_setup=True)

        assert resolved is not None
        agent, raw = resolved
        assert raw["llm_providers"][0]["model_name"] == "gpt-4o-mini"
        assert agent.llm_provider.model_name == "gpt-4o-mini"


@pytest.mark.asyncio
class TestAnOldShapedFile:
    """Old CliConfig-shaped files (`provider:`/`agent:` keys, no `entrypoint:`)
    are no longer migrated — they're simply not a ConfigurationV1 file, so
    `is_configuration_v1_usable` reports them unusable and the wizard runs,
    the same as any other incomplete or missing config."""

    async def test_it_is_treated_as_unusable_and_the_wizard_runs(self, theme: Theme) -> None:
        cfg.config_path().parent.mkdir(parents=True, exist_ok=True)
        cfg.config_path().write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "provider": {"type": "openai", "model_name": "legacy-model"},
                    "agent": {"name": "LegacyAgent", "description": "d", "instruction": "i"},
                }
            ),
            encoding="utf-8",
        )

        with (
            patch(
                "builtins.input",
                side_effect=[
                    "openai",
                    "",
                    "",
                    "gpt-4o-mini",
                    "",
                    "",
                    "",
                    "",
                ],
            ),
            patch("domyn.agents.cli.commands.run.command.console", MagicMock()),
        ):
            resolved = await resolve_agent_from_file(cfg.config_path(), theme, allow_setup=True)

        assert resolved is not None
        agent, raw = resolved
        assert agent.name == "Assistant"
        assert raw["entrypoint"] == "Assistant"


@pytest.mark.asyncio
class TestAnExplicitlyNamedFile:
    """`allow_setup=False` is the only thing that distinguishes an explicit
    `domyn run some.yaml` from the default-config path: an agent's `skills:`
    directories must apply exactly the same way, and an unusable file must be reported
    rather than turned into a wizard prompt."""

    def _write(self, path: Path, extra: dict) -> None:
        path.write_text(
            yaml.safe_dump(
                {
                    "version": "1.0",
                    "entrypoint": "Assistant",
                    "llm_providers": [
                        {
                            "name": "default_provider",
                            "type": "openai",
                            "model_name": "gpt-4o-mini",
                        }
                    ],
                    "planner_strategies": [
                        {"name": "tool_use_thought", "type": "tool_use_thought"}
                    ],
                    "agents": [
                        {
                            "name": "Assistant",
                            "description": "d",
                            "instruction": "i",
                            "llm_provider": "default_provider",
                            "planner_strategy": "tool_use_thought",
                            "tool_bundles": [{"use": "fs", "workspace": "work"}],
                        }
                    ],
                    "tool_bundles": [{"name": "fs", "bundles": ["files"]}],
                    "resources": [{"id": "work", "type": "local_dir", "paths": ["."]}],
                    **extra,
                }
            ),
            encoding="utf-8",
        )

    async def test_an_agents_skill_dirs_reach_the_workspace(
        self, tmp_path: Path, theme: Theme
    ) -> None:
        config_file = tmp_path / "agent.yaml"
        workspace_dir = tmp_path / "workspace"
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        self._write(
            config_file,
            {
                "tool_bundles": [{"name": "fs", "bundles": ["files"]}],
                "resources": [
                    {"id": "work", "type": "local_dir", "paths": [str(workspace_dir)]},
                    {"id": "mine", "type": "local_dir", "paths": [str(skills_dir)]},
                ],
                # Replaces the whole default `agents` list written by `_write`.
                "agents": [
                    {
                        "name": "Assistant",
                        "description": "d",
                        "instruction": "i",
                        "llm_provider": "default_provider",
                        "planner_strategy": "tool_use_thought",
                        "tool_bundles": [{"use": "fs", "workspace": "work"}],
                        "skills": {
                            "source": {"type": "resource", "resource": "mine", "path": "."},
                        },
                    }
                ],
            },
        )

        resolved = await resolve_agent_from_file(config_file, theme, allow_setup=False)

        assert resolved is not None
        agent, _ = resolved
        assert skills_dir.resolve() in agent.builtin_tools[0].workspace.extra_roots
        assert agent.skills is not None
        from domyn.agents.skills.sources import local_source_paths

        assert local_source_paths(agent.skills.source) == [skills_dir]

    async def test_planner_strategy_compactor_reaches_the_planner(
        self, tmp_path: Path, theme: Theme
    ) -> None:
        config_file = tmp_path / "agent.yaml"
        self._write(
            config_file,
            {
                "planner_strategies": [
                    {
                        "name": "tool_use_thought",
                        "type": "tool_use_thought",
                        "compactor": {"strategy": "prune_only"},
                    }
                ],
            },
        )

        resolved = await resolve_agent_from_file(config_file, theme, allow_setup=False)

        assert resolved is not None
        agent, _ = resolved
        assert agent.planner.compactor.strategy_name == "prune_only"

    async def test_an_incomplete_file_is_reported_without_prompting(
        self, tmp_path: Path, theme: Theme
    ) -> None:
        """No wizard for a file the user named explicitly — it's a mistake to
        report, not something to interactively build."""
        config_file = tmp_path / "agent.yaml"
        config_file.write_text(
            yaml.safe_dump(
                {
                    "version": "1.0",
                    "entrypoint": "Assistant",
                    "llm_providers": [{"name": "default_provider", "type": "openai"}],
                    "agents": [
                        {
                            "name": "Assistant",
                            "description": "d",
                            "instruction": "i",
                            "llm_provider": "default_provider",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        with patch("builtins.input", side_effect=AssertionError("should not prompt")):
            resolved = await resolve_agent_from_file(config_file, theme, allow_setup=False)

        assert resolved is None

    async def test_a_missing_file_is_reported_without_prompting(
        self, tmp_path: Path, theme: Theme
    ) -> None:
        with patch("builtins.input", side_effect=AssertionError("should not prompt")):
            resolved = await resolve_agent_from_file(
                tmp_path / "missing.yaml", theme, allow_setup=False
            )

        assert resolved is None


@pytest.mark.asyncio
class TestTheSkillsFlagReachesTheFileTools:
    """`domyn run --skills <path>`: the file tools can open the skills' files, at startup
    and after a config reload.

    The tools close over the workspace they are built with, so the folders have to be
    given to the loader (`extra_workspace_roots`); added to the agent afterwards, the
    skills loaded and `read_file` refused their files. Checked by calling `read_file`,
    not by reading `workspace.extra_roots`: that field is what the first attempt
    changed, while the tools kept the workspace they were built with.
    """

    @staticmethod
    def _config(path: Path, workspace: Path, skills: list[Path] | None = None) -> Path:
        agent: dict = {
            "name": "Assistant",
            "description": "d",
            "instruction": "i",
            "llm_provider": "default_provider",
            "planner_strategy": "tool_use_thought",
            "tool_bundles": ["fs"],
        }
        if skills is not None:
            agent["skills"] = {"source": {"type": "local_dir", "paths": [str(p) for p in skills]}}
        path.write_text(
            yaml.safe_dump(
                {
                    "version": "1.0",
                    "entrypoint": "Assistant",
                    "llm_providers": [
                        {
                            "name": "default_provider",
                            "type": "openai",
                            "model_name": "gpt-4o-mini",
                        }
                    ],
                    "planner_strategies": [
                        {"name": "tool_use_thought", "type": "tool_use_thought"}
                    ],
                    "agents": [agent],
                    "tool_bundles": [
                        {"name": "fs", "bundles": ["files"], "workspace": str(workspace)}
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _skill(root: Path) -> Path:
        """A skills folder outside the workspace, holding one skill; returns its file."""
        skill = root / "demo"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\n---\nbody of demo\n", encoding="utf-8"
        )
        return skill / "SKILL.md"

    @staticmethod
    async def _read(agent: object, path: Path) -> object:
        read = agent.get_tool_by_name("read_file")  # type: ignore[attr-defined]
        assert read is not None
        return await read.execute(path=str(path))

    async def test_at_startup(self, tmp_path: Path, theme: Theme) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        extra = tmp_path / "extra"
        skill_file = self._skill(extra)
        config = self._config(tmp_path / "agent.yaml", workspace)

        resolved = await resolve_agent_from_file(
            config, theme, allow_setup=False, extra_skills=(extra,)
        )

        assert resolved is not None
        result = await self._read(resolved[0], skill_file)
        assert result.success is True, result.error  # type: ignore[attr-defined]
        assert "body of demo" in str(result.data)  # type: ignore[attr-defined]

    async def test_without_the_flag_the_file_is_refused(self, tmp_path: Path, theme: Theme) -> None:
        """Pins the difference, so the wiring cannot quietly stop being applied."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        skill_file = self._skill(tmp_path / "extra")
        config = self._config(tmp_path / "agent.yaml", workspace)

        resolved = await resolve_agent_from_file(config, theme, allow_setup=False)

        assert resolved is not None
        result = await self._read(resolved[0], skill_file)
        assert result.success is False  # type: ignore[attr-defined]

    async def test_after_a_config_reload(self, tmp_path: Path) -> None:
        """`load_session_agent` is what the REPL rebuilds the agent with when the config
        changes: the folders have to survive it, in the tools and in the skills."""
        from domyn.agents.cli.commands.run.command import SessionOptions, load_session_agent

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        extra = tmp_path / "extra"
        skill_file = self._skill(extra)
        config = self._config(tmp_path / "agent.yaml", workspace)

        agent, _ = await load_session_agent(config, SessionOptions(extra_skills=(extra,)))

        result = await self._read(agent, skill_file)
        assert result.success is True, result.error  # type: ignore[attr-defined]
        # A config with no skills gets a runtime built from the folders.
        assert agent.skills is not None
        assert agent.skills.source.paths == [extra]  # type: ignore[attr-defined]

    async def test_with_a_config_that_lists_skills_too(self, tmp_path: Path) -> None:
        """Both reachable, the `--skills` folders listed first."""
        from domyn.agents.cli.commands.run.command import SessionOptions, load_session_agent

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        extra = tmp_path / "extra"
        extra_file = self._skill(extra)
        configured = tmp_path / "configured"
        configured_file = self._skill(configured)
        config = self._config(tmp_path / "agent.yaml", workspace, skills=[configured])

        agent, _ = await load_session_agent(config, SessionOptions(extra_skills=(extra,)))

        for skill_file in (extra_file, configured_file):
            result = await self._read(agent, skill_file)
            assert result.success is True, result.error  # type: ignore[attr-defined]
        assert agent.skills is not None
        assert agent.skills.source.paths == [extra, configured]  # type: ignore[attr-defined]

    @staticmethod
    def _in_memory_config(path: Path, workspace: Path) -> Path:
        """`_config` with a root whose skill source is not a local directory."""
        config = TestTheSkillsFlagReachesTheFileTools._config(path, workspace)
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        raw["agents"][0]["skills"] = {
            "source": {
                "type": "memory",
                "skills": {"inline": "---\nname: inline\ndescription: d\n---\nbody\n"},
            }
        }
        config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return config

    async def test_not_with_another_kind_of_skill_source(
        self, tmp_path: Path, theme: Theme
    ) -> None:
        """Such a root does not load the folders as skills, so the file tools must not
        reach them either: the flag would otherwise only widen what they can open."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        extra = tmp_path / "extra"
        skill_file = self._skill(extra)
        config = self._in_memory_config(tmp_path / "agent.yaml", workspace)

        resolved = await resolve_agent_from_file(
            config, theme, allow_setup=False, extra_skills=(extra,)
        )

        assert resolved is not None
        result = await self._read(resolved[0], skill_file)
        assert result.success is False  # type: ignore[attr-defined]

    async def test_not_after_a_reload_to_another_kind_of_skill_source(self, tmp_path: Path) -> None:
        """The reload says nothing about the flag, so it must not widen anything either."""
        from domyn.agents.cli.commands.run.command import SessionOptions, load_session_agent

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        extra = tmp_path / "extra"
        skill_file = self._skill(extra)
        config = self._in_memory_config(tmp_path / "agent.yaml", workspace)

        agent, _ = await load_session_agent(config, SessionOptions(extra_skills=(extra,)))

        result = await self._read(agent, skill_file)
        assert result.success is False  # type: ignore[attr-defined]
        assert agent.skills is not None
        assert agent.skills.source.type == "memory"
