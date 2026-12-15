"""What the local engine knows about the model and about llama.cpp, from two JSON files.

``model.json`` describes Domyn Edge: where its GGUF files are, their checksums, what
they cost in memory, the sampling its model card recommends. ``llama_cpp.json`` pins
the llama.cpp build the server is downloaded from and the checksum of each asset
(``scripts/update_llama_cpp.py`` writes it). Both are read, never fetched: a pinned
file is what makes a download checkable.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

_HERE = Path(__file__).parent
GIB = 1024**3
MIB = 1024**2


@dataclass(frozen=True)
class ModelFile:
    name: str
    quant: str
    size: int
    sha256: str
    weights_bytes: int
    auto: bool
    """Whether the engine may choose it by itself. ``bf16`` is the lossless reference,
    twice the size, and only used when asked for."""
    evaluated: bool
    """Whether the model's authors published accuracy figures for this quant."""


@dataclass(frozen=True)
class MemoryModel:
    kv_bytes_per_token_f16: int
    buffer_floor_bytes: int
    buffer_bytes_per_token: int
    q8_kv_above_context: int
    """Past this many tokens the KV cache is stored as q8_0, which halves it."""


@dataclass(frozen=True)
class Model:
    id: str
    repo: str
    revision: str
    min_llama_build: int
    max_context: int
    min_context: int
    sampling: dict[str, float]
    memory: MemoryModel
    files: tuple[ModelFile, ...]

    def file_url(self, file: ModelFile) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{file.name}"

    def ladder(self) -> tuple[ModelFile, ...]:
        """The files the engine may pick on its own, best first (the order of the file)."""
        return tuple(file for file in self.files if file.auto)

    def file_for(self, quant: str | None) -> ModelFile | None:
        return next((f for f in self.files if f.quant == quant), None)


@dataclass(frozen=True)
class EngineAsset:
    key: str
    name: str
    size: int
    sha256: str
    url: str


@dataclass(frozen=True)
class LlamaCpp:
    build: int
    min_build: int
    assets: dict[str, EngineAsset]


def _read(name: str) -> dict[str, Any]:
    data = json.loads((_HERE / name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{name} is not an object")
    return data


@cache
def load_model() -> Model:
    raw = _read("model.json")
    memory = raw["memory"]
    return Model(
        id=raw["id"],
        repo=raw["repo"],
        revision=raw["revision"],
        min_llama_build=int(raw["min_llama_build"]),
        max_context=int(raw["max_context"]),
        min_context=int(raw["min_context"]),
        sampling={key: float(value) for key, value in raw["sampling"].items()},
        memory=MemoryModel(
            kv_bytes_per_token_f16=int(memory["kv_bytes_per_token_f16"]),
            buffer_floor_bytes=int(memory["buffer_floor_mib"]) * MIB,
            buffer_bytes_per_token=int(memory["buffer_bytes_per_token"]),
            q8_kv_above_context=int(memory["q8_kv_above_context"]),
        ),
        files=tuple(
            ModelFile(
                name=entry["name"],
                quant=entry["quant"],
                size=int(entry["size"]),
                sha256=entry["sha256"],
                weights_bytes=int(float(entry["weights_gib"]) * GIB),
                auto=bool(entry["auto"]),
                evaluated=bool(entry["evaluated"]),
            )
            for entry in raw["files"]
        ),
    )


@cache
def load_llama_cpp() -> LlamaCpp:
    raw = _read("llama_cpp.json")
    template = str(raw["url"])
    return LlamaCpp(
        build=int(raw["build"]),
        min_build=int(raw["min_build"]),
        assets={
            key: EngineAsset(
                key=key,
                name=entry["name"],
                size=int(entry["size"]),
                sha256=entry["sha256"],
                url=template.format(name=entry["name"]),
            )
            for key, entry in raw["assets"].items()
        },
    )
