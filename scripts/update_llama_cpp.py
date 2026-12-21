#!/usr/bin/env python3
"""Pin a llama.cpp release for ``domyn engine``: its build and the sha256 of each asset.

Writes ``domyn/agents/llm/engines/llama_cpp.json``, which the local engine reads to
download the server for this machine and refuses an archive whose checksum differs.

    python scripts/update_llama_cpp.py            # the newest release
    python scripts/update_llama_cpp.py b13304     # a given one

The checksums come from the GitHub release itself (``digest`` of each asset, which
GitHub computes at upload), so a bump needs no download. Test the new build on every
platform in the table before merging: the file only records what the release holds.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "domyn/agents/llm/engines/llama_cpp.json"
REPOSITORY = "ggml-org/llama.cpp"

# What the engine calls a machine -> the release asset that runs on it. Metal is in the
# macOS build; Linux and Windows have a CPU build and a Vulkan one (NVIDIA, AMD and Intel
# GPUs with one asset); Windows on ARM also has an OpenCL build for the Snapdragon Adreno
# GPU, which is what the engine picks there. CUDA is a follow-up, see plans/edge/local-provider-plan.md.
ASSETS = {
    "macos-arm64-metal": "macos-arm64.tar.gz",
    "linux-x64-cpu": "ubuntu-x64.tar.gz",
    "linux-x64-vulkan": "ubuntu-vulkan-x64.tar.gz",
    "linux-arm64-cpu": "ubuntu-arm64.tar.gz",
    "linux-arm64-vulkan": "ubuntu-vulkan-arm64.tar.gz",
    "windows-x64-cpu": "win-cpu-x64.zip",
    "windows-x64-vulkan": "win-vulkan-x64.zip",
    "windows-arm64-cpu": "win-cpu-arm64.zip",
    "windows-arm64-vulkan": "win-vulkan-arm64.zip",
    "windows-arm64-opencl": "win-opencl-adreno-arm64.zip",
}


def gh(path: str) -> dict:
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main(tag: str | None) -> None:
    release = gh(f"repos/{REPOSITORY}/releases/{'tags/' + tag if tag else 'latest'}")
    tag = release["tag_name"]
    build = int(re.fullmatch(r"b(\d+)", tag).group(1))  # type: ignore[union-attr]
    held = {asset["name"]: asset for asset in release["assets"]}
    assets = {}
    for key, suffix in ASSETS.items():
        name = f"llama-{tag}-bin-{suffix}"
        asset = held.get(name)
        if asset is None:
            sys.exit(f"{tag} has no asset {name}")
        digest = str(asset.get("digest", ""))
        if not digest.startswith("sha256:"):
            sys.exit(f"{name} has no sha256 digest")
        assets[key] = {
            "name": name,
            "size": asset["size"],
            "sha256": digest.removeprefix("sha256:"),
        }
    previous = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    document = {
        "build": build,
        "min_build": previous.get("min_build", 12568),
        "url": f"https://github.com/{REPOSITORY}/releases/download/{tag}/{{name}}",
        "assets": assets,
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"pinned llama.cpp {tag} in {OUTPUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
