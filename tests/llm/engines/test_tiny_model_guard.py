"""The net under the real-engine tests: they must never pull the real, 4 GB model."""

from pathlib import Path

import pytest

from domyn.agents.llm.engines.manifest import load_model

from .tiny_model import MAX_DOWNLOAD_BYTES, TINY_FILE, guarded, tiny_model


def test_a_file_the_size_of_the_real_model_is_refused_before_anything_is_fetched() -> None:
    fetched: list[str] = []
    download = guarded(lambda url, destination, **kwargs: fetched.append(url))
    real_file = load_model().files[0]

    with pytest.raises(AssertionError, match="tiny model, not the real one"):
        download("https://huggingface.co/x", Path("m.gguf"), size=real_file.size, sha256="0")

    assert fetched == []


def test_the_tiny_model_and_a_llama_cpp_build_pass_with_their_arguments() -> None:
    seen: list[tuple[str, Path, dict[str, object]]] = []

    def real(url: str, destination: Path, **kwargs: object) -> Path:
        seen.append((url, destination, kwargs))
        return destination

    download = guarded(real)

    download("u1", Path("a"), size=TINY_FILE.size, sha256="x", on_progress=None)
    download("u2", Path("b"), size=30 * 1024 * 1024, sha256="y")

    assert [s[0] for s in seen] == ["u1", "u2"]
    assert seen[0][2] == {"size": TINY_FILE.size, "sha256": "x", "on_progress": None}


def test_the_real_model_is_far_over_the_limit_and_the_tiny_one_far_under() -> None:
    assert min(f.size for f in load_model().files) > 10 * MAX_DOWNLOAD_BYTES
    assert all(f.size < MAX_DOWNLOAD_BYTES for f in tiny_model().files)
