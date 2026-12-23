"""A backend the process does not have is not only refused: its code is never loaded.

Each case is a process of its own, since `DOMYN_ALLOWED_BACKENDS` is read once, when the
process first imports the backends, and the test process has imported them all.
"""

import os
import subprocess
import sys
import textwrap

import pytest

LOCAL = "domyn.agents.tools.builtin.backends.local"
AUTO = "domyn.agents.tools.builtin.backends.auto"
DOCKER = "domyn.agents.tools.builtin.backends.docker"
BACKEND_MODULES = (LOCAL, AUTO, DOCKER)


def _run(code: str, allowed: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("DOMYN_")}
    if allowed is not None:
        env["DOMYN_ALLOWED_BACKENDS"] = allowed
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _ok(code: str, allowed: str | None) -> str:
    done = _run(code, allowed)
    assert done.returncode == 0, done.stderr
    return done.stdout


# Load a configuration and build tools on a backend of its own, as code embedding
# domyn does, then look at what was imported.
_HOST = f"""
    import sys
    MODULES = {BACKEND_MODULES!r}
    from domyn.agents.loader import ConfigurationV1
    from domyn.agents.tools.builtin import BuiltinBundleConfig, CommandBackend, bundle
    from domyn.agents.tools.builtin.backends import CommandResult, is_docker_backend

    class OwnBackend(CommandBackend):
        async def run(self, command, *, timeout, conversation_id="", stdin=None):
            return CommandResult(exit_code=0, stdout="", stderr="")

    ConfigurationV1.from_dict({{
        "version": "1.0",
        "entrypoint": "A",
        "llm_providers": [{{"name": "p", "type": "vllm", "model_name": "m", "url": "http://x"}}],
        "agents": [{{"name": "A", "description": "a", "instruction": "i", "llm_provider": "p"}}],
    }})
    tools = bundle("shell", "browser", backend=OwnBackend())
    assert not is_docker_backend(tools.backend)
    print(",".join(m for m in MODULES if m in sys.modules))
"""


class TestNoneOfThem:
    def test_embedding_domyn_never_loads_them(self) -> None:
        assert _ok(_HOST, "[]").strip() == ""

    @pytest.mark.parametrize("module", BACKEND_MODULES)
    def test_importing_one_fails(self, module: str) -> None:
        done = _run(f"import {module}", "[]")
        assert done.returncode != 0
        assert "ImportError" in done.stderr
        assert "not available in this process" in done.stderr

    def test_through_the_package_names_too(self) -> None:
        done = _run("from domyn.agents.tools.builtin import LocalBackend", "[]")
        assert "not available in this process" in done.stderr

    def test_domyn_works_with_their_files_gone(self) -> None:
        """As if the files had been deleted from the install: nothing needs them."""
        hide = f"""
            import importlib.abc, sys

            class Gone(importlib.abc.MetaPathFinder):
                def find_spec(self, name, path=None, target=None):
                    if name.startswith({BACKEND_MODULES!r}):
                        raise ModuleNotFoundError(name)
                    return None

            sys.meta_path.insert(0, Gone())
        """
        assert _ok(textwrap.dedent(hide) + textwrap.dedent(_HOST), "[]").strip() == ""


class TestEachAlone:
    @pytest.mark.parametrize(
        ("allowed", "importable"),
        [
            ('["local"]', {LOCAL}),
            # `AutoBackend` is a `DockerBackend`: it comes with Docker.
            ('["docker"]', {AUTO, DOCKER}),
            ('["local", "docker"]', {LOCAL, AUTO, DOCKER}),
        ],
    )
    def test_only_what_is_allowed_imports(self, allowed: str, importable: set[str]) -> None:
        code = f"""
            import importlib
            for module in {BACKEND_MODULES!r}:
                try:
                    importlib.import_module(module)
                    print(module)
                except ImportError:
                    pass
        """
        assert set(_ok(code, allowed).split()) == importable

    def test_auto_does_not_load_docker_where_it_is_off(self) -> None:
        code = f"""
            import sys
            from domyn.agents.tools.builtin import Workspace, build_backend
            build_backend("auto", Workspace.at("."))
            print({AUTO!r} in sys.modules, {DOCKER!r} in sys.modules)
        """
        assert _ok(code, '["local"]').strip() == "False False"

    def test_auto_does_not_load_this_machine_where_local_is_off(self) -> None:
        code = f"""
            import sys
            from domyn.agents.tools.builtin import Workspace, build_backend
            build_backend("auto", Workspace.at("."))
            print({LOCAL!r} in sys.modules)
        """
        assert _ok(code, '["docker"]').strip() == "False"


class TestAWrongValue:
    @pytest.mark.parametrize("value", ["", "local", "*", '["lcoal"]', '["auto"]'])
    def test_stops_the_process_at_the_first_backend(self, value: str) -> None:
        code = """
            from domyn.agents.tools.builtin import Workspace, build_backend
            build_backend("auto", Workspace.at("."))
        """
        done = _run(code, value)
        assert done.returncode != 0
        assert "backends" in done.stderr

    def test_unset_is_every_backend(self) -> None:
        code = "import domyn.agents.tools.builtin.backends.local, domyn.agents.tools.builtin.backends.auto"
        _ok(code, None)


class TestTheCli:
    def test_reads_the_settings_only_after_its_dotenv(self) -> None:
        """`cli()` imports the command app, then loads `.env`: a DOMYN_* variable kept
        there is seen only if nothing before that point has read the settings."""
        code = """
            import sys
            import domyn.agents.cli.main
            import domyn.agents.cli.cli
            print("domyn.agents.settings" in sys.modules)
        """
        assert _ok(code, None).strip() == "False"

    def test_runs_where_docker_is_off(self) -> None:
        """As in our container, where a `domyn` the agent starts has `local` only."""
        code = f"""
            import sys
            import domyn.agents.cli.commands.run.command
            print({DOCKER!r} in sys.modules)
        """
        assert _ok(code, '["local"]').strip() == "False"


def test_an_unknown_name_is_an_attribute_error() -> None:
    from domyn.agents.tools import builtin

    with pytest.raises(AttributeError):
        builtin.NoSuchBackend  # noqa: B018
