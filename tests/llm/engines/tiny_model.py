"""The tiny model the real-engine tests run, and the switch that turns those tests on.

Not a test module: the subprocess helpers (``engine_worker.py``, ``cli_launcher.py``) import
it too, so the manifest they run against is the one the tests do.
"""

import dataclasses
import os

import pytest

from domyn.agents.llm.engines.manifest import Model, ModelFile, load_model

real_only = pytest.mark.skipif(
    os.environ.get("DOMYN_REAL_ENGINE_TEST") != "1",
    reason="downloads llama.cpp and a model: set DOMYN_REAL_ENGINE_TEST=1 (see test_real_engine.py)",
)

TINY_FILE = ModelFile(
    name="tinyllamas/stories260K.gguf",
    quant="tiny",
    size=1185376,
    sha256="270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d",
)
"""A llama-architecture model of 260K parameters and a context of 512 tokens. Pinned by
repository revision, size and checksum like the real one, so a changed or removed file
fails the test instead of running something else."""

TINY_CACHE_FLAGS: tuple[str, ...] = ()
"""What the tiny model is started with in place of ``FitPlan.cache_flags``: nothing, so the
default f16 cache. Its attention heads are 8 values wide and llama.cpp's q8_0 cache needs a
multiple of 32, so with the q8_0 flags its server refuses to start. Domyn Edge's heads are
wide enough; every process that starts the tiny model sets this for itself."""

TINY_CONTEXT = 512
"""What the engine tests run with: the model's own context."""

TINY_SESSION_CONTEXT = 2048
"""What a session needs: an agent's own prompt does not fit in 512 tokens. llama.cpp accepts
a context past the one a model was trained for (with a warning), and for a model whose
answers nobody reads that is enough."""


def tiny_model() -> Model:
    return dataclasses.replace(
        load_model(),
        repo="ggml-org/models-moved",
        revision="499bc8821c6b12b4e53c5bffcb21ec206f212d81",
        min_context=256,
        max_context=4096,
        files=(TINY_FILE,),
    )


MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
"""The most a real-engine test may download in one file. The pinned llama.cpp builds are about
30 MB and the tiny model 1.2 MB; the real Domyn Edge is 4 GB, which CI must never pull."""


def guarded(real):  # type: ignore[no-untyped-def]
    """``real`` (the engine's ``download``) that refuses a file over ``MAX_DOWNLOAD_BYTES``.

    The real-engine tests patch the manifest to the tiny model; this is the net under that:
    a test or helper that forgot to, or a code path that reads the real manifest, fails here
    with the file named instead of quietly downloading four gigabytes on a CI runner.
    """

    def download(url, destination, *, size, **kwargs):  # type: ignore[no-untyped-def]
        if size > MAX_DOWNLOAD_BYTES:
            raise AssertionError(
                f"a real-engine test asked for {size:,} bytes from {url}: it must run the "
                "tiny model, not the real one"
            )
        return real(url, destination, size=size, **kwargs)

    return download
