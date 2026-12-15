"""The installed built-in skills are read-only to the agent's tools; the user's are not.

Setup replaces the built-ins on every run, so the agent has no reason to change them, and
a change outlives the session: under the Docker backend a command in the container could
rewrite one of their scripts, to be run on this machine later.
"""

from pathlib import Path
from typing import Any

import pytest

from domyn.agents.interfaces.cli import config as cli_config
from domyn.agents.interfaces.cli.config import (
    CLI_BUILTIN_SKILLS_RESOURCE,
    with_builtin_skills_read_only,
)
from domyn.agents.loader import load_application_from_config_new
from domyn.agents.tools.builtin.backends.docker.mounts import build_mounts
from domyn.agents.tools.builtin.backends.docker.state import StateFolder


def _config(ws: Path, resources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": "1.0",
        "entrypoint": "A",
        "llm_providers": [
            {
                "name": "p",
                "type": "vllm",
                "model_name": "m",
                "url": "http://localhost:1/v1/chat/completions",
            }
        ],
        "resources": [{"id": "workspace", "type": "local_dir", "paths": [str(ws)]}, *resources],
        "tool_bundles": [{"name": "cli_tools", "bundles": ["files", "shell"]}],
        "agents": [
            {
                "name": "A",
                "description": "d",
                "instruction": "i",
                "llm_provider": "p",
                "tool_bundles": [{"use": "cli_tools", "workspace": "workspace"}],
            }
        ],
    }


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws, install, mine = tmp_path / "ws", tmp_path / "builtin", tmp_path / "mine"
    for folder in (ws, install, mine):
        folder.mkdir()
    return ws, install, mine


class TestTheConfig:
    def test_the_builtin_resource_is_marked_read_only(self, folders: Any) -> None:
        ws, install, mine = folders
        config = _config(
            ws,
            [
                {"id": CLI_BUILTIN_SKILLS_RESOURCE, "type": "local_dir", "paths": [str(install)]},
                {"id": "skills", "type": "local_dir", "paths": [str(mine)]},
            ],
        )
        with_builtin_skills_read_only(config, [install, mine])
        by_id = {entry["id"]: entry for entry in config["resources"]}
        assert by_id[CLI_BUILTIN_SKILLS_RESOURCE]["read_only"] is True
        assert "read_only" not in by_id["skills"]

    def test_a_config_written_before_resources_gets_one(
        self, folders: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws, install, mine = folders
        monkeypatch.setattr(cli_config, "skills_install_dir", lambda: install)
        config = _config(ws, [])
        with_builtin_skills_read_only(config, [mine, install])
        (added,) = [e for e in config["resources"] if e["id"] == CLI_BUILTIN_SKILLS_RESOURCE]
        assert added == {
            "id": CLI_BUILTIN_SKILLS_RESOURCE,
            "type": "local_dir",
            "paths": [str(install.absolute())],
            "read_only": True,
        }

    def test_nothing_is_added_without_the_install_folder(
        self, folders: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws, install, mine = folders
        monkeypatch.setattr(cli_config, "skills_install_dir", lambda: install)
        config = _config(ws, [])
        del config["resources"]
        with_builtin_skills_read_only(config, [mine])
        assert "resources" not in config


class TestTheTools:
    @pytest.mark.asyncio
    async def test_the_builtins_are_read_only_and_the_users_skills_are_not(
        self, folders: Any, tmp_path: Path
    ) -> None:
        ws, install, mine = folders
        config = _config(
            ws,
            [
                {"id": CLI_BUILTIN_SKILLS_RESOURCE, "type": "local_dir", "paths": [str(install)]},
                {"id": "skills", "type": "local_dir", "paths": [str(mine)]},
            ],
        )
        roots = [install, mine]
        agent = await load_application_from_config_new(
            with_builtin_skills_read_only(config, roots),
            mcp_init=False,
            extra_workspace_roots=[str(one) for one in roots],
        )
        (built,) = agent.builtin_tools
        workspace = built.workspace
        assert workspace is not None
        assert workspace.is_read_only(install.resolve() / "charts" / "SKILL.md")
        assert not workspace.is_read_only(mine.resolve() / "mine" / "SKILL.md")

        # And the Docker backend mounts them so: a command in the container cannot
        # rewrite a built-in's script, and can edit the user's own skill.
        specs = build_mounts(workspace, StateFolder.resolve(workspace.root, tmp_path / "s"), "c1")
        assert f"type=bind,source={install.resolve()},target={install.resolve()},readonly" in specs
        assert f"type=bind,source={mine.resolve()},target={mine.resolve()}" in specs
