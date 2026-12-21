"""What this machine is and how much memory a model can use on it.

Two answers, because the engine is not installed when the first one is needed:

* ``detect()``: the platform, the architecture, which llama.cpp build suits it and a
  *coarse* memory budget from the operating system alone. It is what ``domyn setup``
  and the first check of ``domyn run`` use, before anything is downloaded.
* ``budget_from_devices()``: the *precise* budget, read from the output of
  ``llama-server --list-devices``, which says what llama.cpp itself will see (Metal,
  Vulkan, CUDA, CPU). Used once the engine is there.
"""

import ctypes
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from domyn.agents.llm.engines.manifest import MIB

COARSE_SHARE = 0.70
"""The share of the memory taken as usable before the engine can say. Apple Silicon lets
the GPU wire about 70-78% of the RAM (28 GiB of 36 on an M3 Max); on other machines it
leaves room for the system. Deliberately on the low side: a refusal here is corrected by
the precise check, a model that does not fit is not."""

PLATFORM: str = sys.platform
"""``sys.platform`` as a plain string, so a type checker running on one system does not
treat the branches for the others as dead code."""

VARIANT_ENV = "DOMYN_LOCAL_ENGINE_VARIANT"
"""``cpu``, ``vulkan``, ``metal`` or ``opencl``: overrides the detected build for a machine
whose GPU the heuristics below do not see. ``opencl`` is pinned for Windows on ARM only
(the Snapdragon Adreno build), where it is the default."""


@dataclass(frozen=True)
class Hardware:
    system: str
    """``macos``, ``linux`` or ``windows``."""
    machine: str
    """``arm64`` or ``x64``."""
    musl: bool
    total_bytes: int
    variant: str
    """``metal``, ``vulkan``, ``opencl`` or ``cpu``: which llama.cpp build suits the machine."""

    @property
    def asset_key(self) -> str:
        return f"{self.system}-{self.machine}-{self.variant}"

    @property
    def coarse_budget(self) -> int:
        return int(self.total_bytes * COARSE_SHARE)

    @property
    def uses_gpu(self) -> bool:
        return self.variant != "cpu"


def is_musl() -> bool:
    return PLATFORM.startswith("linux") and bool(glob.glob("/lib/ld-musl-*"))


def _system() -> str | None:
    if PLATFORM == "darwin":
        return "macos"
    if PLATFORM.startswith("linux"):
        return "linux"
    if PLATFORM == "win32":
        return "windows"
    return None


def _machine() -> str | None:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "arm64"
    if machine in ("x86_64", "amd64"):
        return "x64"
    return None


def total_memory() -> int:
    """Physical memory in bytes, 0 when it cannot be read."""
    try:
        if PLATFORM == "darwin":
            # The absolute path: `sysctl` is in /usr/sbin, which a minimal PATH lacks.
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return int(out.stdout.strip())
        if PLATFORM == "win32":
            return _windows_memory()
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def _windows_memory() -> int:  # pragma: no cover - Windows only
    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
    return int(status.ullTotalPhys)


def _has_vulkan() -> bool:
    """Whether a GPU a Vulkan build can use is probably there.

    A heuristic, and the one thing the engine cannot check before it exists: an NVIDIA
    driver (``nvidia-smi``), a Vulkan loader's driver files on Linux, or ``vulkaninfo``.
    A wrong yes costs a server that starts on the CPU anyway (llama.cpp loads its GPU
    backend as a plugin and goes on without it); a wrong no costs speed.
    """
    if shutil.which("nvidia-smi") or shutil.which("vulkaninfo"):
        return True
    if PLATFORM.startswith("linux"):
        return any(
            glob.glob(pattern)
            for pattern in ("/usr/share/vulkan/icd.d/*.json", "/etc/vulkan/icd.d/*.json")
        )
    if PLATFORM == "win32":
        system_root = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
        return (system_root / "System32" / "vulkan-1.dll").is_file()
    return False


def detect_variant(system: str, machine: str | None = None) -> str:
    """The build to use: the override, Metal on a Mac, OpenCL on Windows on ARM, else Vulkan if
    a GPU seems there, else the CPU.

    Windows on ARM (Snapdragon X) takes the OpenCL build for its Adreno GPU, never Vulkan: that
    driver read a prompt at ~2.7 tokens/s. Measured on a Snapdragon X Elite (q4_k_m, 6000 token
    prompt, 512 generated): OpenCL 136 tokens/s reading and 66 end to end, the CPU build 103
    and 49. Where the GPU is not there (a virtual machine) llama.cpp loads no GPU backend and
    runs on the CPU anyway, as for Vulkan; ``DOMYN_LOCAL_ENGINE_VARIANT=cpu`` picks that build.
    """
    override = os.environ.get(VARIANT_ENV, "").strip().lower()
    if override in ("cpu", "vulkan", "metal", "opencl"):
        return override
    if system == "macos":
        return "metal"
    if system == "windows" and machine == "arm64":
        return "opencl"
    return "vulkan" if _has_vulkan() else "cpu"


class UnsupportedPlatformError(Exception):
    """No llama.cpp build is pinned for this machine."""


def detect() -> Hardware:
    """This machine, or ``UnsupportedPlatformError`` saying why it cannot run Domyn Edge here."""
    system, machine = _system(), _machine()
    if system is None or machine is None:
        raise UnsupportedPlatformError(f"{sys.platform}/{platform.machine()} is not supported")
    if system == "macos" and machine != "arm64":
        raise UnsupportedPlatformError(
            "Intel Macs are not supported: llama.cpp publishes no build for them"
        )
    musl = is_musl()
    if musl:
        raise UnsupportedPlatformError(
            "this Linux uses musl (Alpine), and llama.cpp's builds need glibc"
        )
    return Hardware(
        system=system,
        machine=machine,
        musl=musl,
        total_bytes=total_memory(),
        variant=detect_variant(system, machine),
    )


_DEVICE = re.compile(r"^\s*(\S+):\s+(.+?)\s+\((\d+) MiB, (\d+) MiB free\)\s*$")
_HOST_DEVICES = ("cpu", "blas")


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    total_bytes: int
    free_bytes: int

    @property
    def is_host(self) -> bool:
        return self.id.lower().startswith(_HOST_DEVICES)


def parse_devices(output: str) -> tuple[Device, ...]:
    """The devices ``llama-server --list-devices`` lists, in order.

    ``  MTL0: Apple M3 Max (28753 MiB, 28753 MiB free)``. ``BLAS: Accelerate (0 MiB, ...)``
    is a math library, not a place to put a model, and has no memory of its own.
    """
    devices = []
    for line in output.splitlines():
        found = _DEVICE.match(line)
        if found:
            devices.append(
                Device(
                    id=found.group(1),
                    name=found.group(2),
                    total_bytes=int(found.group(3)) * MIB,
                    free_bytes=int(found.group(4)) * MIB,
                )
            )
    return tuple(devices)


def budget_from_devices(devices: tuple[Device, ...]) -> int | None:
    """The memory one model can use: the most free memory on one GPU, else the CPU's.

    One GPU, not the sum: the server does not split a model this size across devices
    by default. ``None`` when the output named no device with memory.
    """
    gpus = [d.free_bytes for d in devices if not d.is_host and d.total_bytes > 0]
    if gpus:
        return max(gpus)
    hosts = [d.free_bytes for d in devices if d.is_host and d.total_bytes > 0]
    return max(hosts) if hosts else None
