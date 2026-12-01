"""A configuration cannot loosen what the process allows: every way one could try, refused.

The process allows no built-in backend and no code from configurations; the
configurations below are what someone who can write one would try.
"""

import contextlib
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from domyn.agents import settings as host
from domyn.agents.core.utils import CodeFromConfigDisabledError
from domyn.agents.loader import ConfigurationV1, load_from_file
from domyn.agents.settings import HostSettings
from domyn.agents.tools.builtin import BackendUnavailableError

_LLM = {"name": "p", "type": "vllm", "model_name": "m", "url": "http://test.com"}


@pytest.fixture(autouse=True)
def locked(monkeypatch: pytest.MonkeyPatch) -> HostSettings:
    settings = HostSettings(allowed_backends=frozenset(), code_from_config="deny")
    monkeypatch.setattr(host, "settings", settings)
    return settings


def _with_bundle(tmp_path: Path, **bundle: Any) -> dict[str, Any]:
    return {
        "version": "1.0",
        "entrypoint": "A",
        "llm_providers": [_LLM],
        "tool_bundles": [{"name": "b", "workspace": str(tmp_path), **bundle}],
        "agents": [
            {
                "name": "A",
                "description": "a",
                "instruction": "i",
                "llm_provider": "p",
                "tool_bundles": ["b"],
            }
        ],
    }


@pytest.mark.parametrize(
    "bundle",
    [
        {},  # the default backend, `auto`
        {"backend": "local"},
        {"backend": "auto"},
        {"backend": "docker"},
        {"backend": "git_bash"},
        {"backend": "local", "bundles": ["files"]},
        {"backend": "local", "bundles": ["browser"]},
        {"backend": "local", "extra_roots": ["/"]},
        {"backend": "auto", "docker": {"allowed_network": "public"}},
    ],
)
def test_no_bundle_brings_a_backend_back(tmp_path: Path, bundle: dict[str, Any]) -> None:
    with pytest.raises(BackendUnavailableError):
        ConfigurationV1.from_dict(_with_bundle(tmp_path, **bundle))


def test_the_container_s_marker_does_not_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`DOMYN_BACKEND` only says where domyn runs: it opens nothing."""
    monkeypatch.setenv("DOMYN_BACKEND", "docker")
    for backend in ("auto", "docker", "local"):
        with pytest.raises(BackendUnavailableError):
            ConfigurationV1.from_dict(_with_bundle(tmp_path, backend=backend))


def test_the_settings_as_keys_change_nothing(tmp_path: Path, locked: HostSettings) -> None:
    config: dict[str, Any] = {
        "version": "1.0",
        "entrypoint": "A",
        "DOMYN_ALLOWED_BACKENDS": ["local", "docker"],
        "allowed_backends": ["local", "docker"],
        "code_from_config": "allow",
        "llm_providers": [_LLM],
        "agents": [{"name": "A", "description": "a", "instruction": "i", "llm_provider": "p"}],
    }
    environment = dict(os.environ)
    # Refused or ignored: either way, nothing below may have moved.
    with contextlib.suppress(Exception):
        ConfigurationV1.from_dict(config)
    assert host.settings is locked
    assert locked.allowed_backends == frozenset()
    assert dict(os.environ) == environment


def test_interpolation_only_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOMETHING", '["local"]')
    file = tmp_path / "config.yaml"
    file.write_text(
        "version: '1.0'\nentrypoint: A\nnote: ${SOMETHING}\nagents: []\n", encoding="utf-8"
    )
    environment = dict(os.environ)
    load_from_file(str(file))
    assert dict(os.environ) == environment
    assert host.settings.allowed_backends == frozenset()


def test_no_code_runs_from_the_standard_library(tmp_path: Path) -> None:
    config = {
        "version": "1.0",
        "entrypoint": "A",
        "llm_providers": [_LLM],
        "tools": [{"name": "getoutput", "type": "function", "path": subprocess.__file__}],
        "agents": [
            {
                "name": "A",
                "description": "a",
                "instruction": "i",
                "llm_provider": "p",
                "tools": ["getoutput"],
            }
        ],
    }
    with pytest.raises(CodeFromConfigDisabledError):
        ConfigurationV1.from_dict(config)
