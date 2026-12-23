"""Reading the machine, and what llama.cpp says it can use."""

import pytest

from domyn.agents.llm.engines import hardware
from domyn.agents.llm.engines.hardware import (
    Hardware,
    UnsupportedPlatformError,
    budget_from_devices,
    detect,
    parse_devices,
)
from domyn.agents.llm.engines.manifest import GIB, MIB

# `llama-server --list-devices` of build 13304 on an M3 Max, recorded.
APPLE = """Available devices:
  MTL0: Apple M3 Max (28753 MiB, 28753 MiB free)
  BLAS: Accelerate (0 MiB, 0 MiB free)
"""
NVIDIA = """Available devices:
  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23100 MiB free)
  CUDA1: NVIDIA GeForce RTX 3060 (12288 MiB, 12000 MiB free)
  CPU: AMD Ryzen 9 (64000 MiB, 51000 MiB free)
"""
CPU_ONLY = """Available devices:
  CPU: Intel(R) Core(TM) i7 (16000 MiB, 9000 MiB free)
"""


class TestTheDevicesLlamaCppLists:
    def test_the_recorded_apple_output(self) -> None:
        devices = parse_devices(APPLE)
        assert [d.id for d in devices] == ["MTL0", "BLAS"]
        assert devices[0].name == "Apple M3 Max"
        assert devices[0].total_bytes == 28753 * MIB and devices[0].free_bytes == 28753 * MIB
        assert devices[1].is_host and not devices[0].is_host
        assert budget_from_devices(devices) == 28753 * MIB

    def test_the_gpu_with_the_most_free_memory_is_the_budget_not_the_sum(self) -> None:
        assert budget_from_devices(parse_devices(NVIDIA)) == 23100 * MIB

    def test_without_a_gpu_the_budget_is_the_free_memory_of_the_cpu(self) -> None:
        assert budget_from_devices(parse_devices(CPU_ONLY)) == 9000 * MIB

    @pytest.mark.parametrize("output", ["", "no devices here", "Available devices:\n"])
    def test_output_naming_no_device_gives_no_budget(self, output: str) -> None:
        assert budget_from_devices(parse_devices(output)) is None


class TestThisMachine:
    @pytest.fixture(autouse=True)
    def _fresh(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(hardware.VARIANT_ENV, raising=False)
        monkeypatch.setattr(hardware, "total_memory", lambda: 32 * GIB)
        monkeypatch.setattr(hardware, "is_musl", lambda: False)

    def _machine(self, monkeypatch: pytest.MonkeyPatch, platform: str, machine: str) -> None:
        monkeypatch.setattr(hardware, "PLATFORM", platform)
        monkeypatch.setattr(hardware.platform, "machine", lambda: machine)

    def test_apple_silicon_runs_metal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._machine(monkeypatch, "darwin", "arm64")
        found = detect()
        assert (found.system, found.machine, found.variant) == ("macos", "arm64", "metal")
        assert found.asset_key == "macos-arm64-metal"
        assert found.coarse_budget == int(32 * GIB * hardware.COARSE_SHARE)

    def test_an_intel_mac_is_refused_with_the_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._machine(monkeypatch, "darwin", "x86_64")
        with pytest.raises(UnsupportedPlatformError, match="Intel Macs"):
            detect()

    def test_alpine_is_refused_with_the_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._machine(monkeypatch, "linux", "x86_64")
        monkeypatch.setattr(hardware, "is_musl", lambda: True)
        with pytest.raises(UnsupportedPlatformError, match="musl"):
            detect()

    def test_an_unknown_machine_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._machine(monkeypatch, "linux", "riscv64")
        with pytest.raises(UnsupportedPlatformError):
            detect()

    @pytest.mark.parametrize(
        ("platform", "machine", "has_gpu", "key"),
        [
            ("linux", "x86_64", False, "linux-x64-cpu"),
            ("linux", "aarch64", True, "linux-arm64-vulkan"),
            ("win32", "AMD64", True, "windows-x64-vulkan"),
            # Windows on ARM takes the Adreno OpenCL build, never Vulkan, whatever the heuristics say
            ("win32", "ARM64", False, "windows-arm64-opencl"),
            ("win32", "ARM64", True, "windows-arm64-opencl"),
        ],
    )
    def test_linux_and_windows_take_vulkan_only_where_a_gpu_seems_to_be(
        self, monkeypatch: pytest.MonkeyPatch, platform: str, machine: str, has_gpu: bool, key: str
    ) -> None:
        self._machine(monkeypatch, platform, machine)
        monkeypatch.setattr(hardware, "_has_vulkan", lambda: has_gpu)
        assert detect().asset_key == key

    def test_the_variant_can_be_forced(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._machine(monkeypatch, "linux", "x86_64")
        monkeypatch.setattr(hardware, "_has_vulkan", lambda: True)
        monkeypatch.setenv(hardware.VARIANT_ENV, "cpu")
        assert detect().variant == "cpu"
        monkeypatch.setenv(hardware.VARIANT_ENV, "nonsense")
        assert detect().variant == "vulkan"

    def test_windows_on_arm_uses_the_gpu_and_can_be_sent_back_to_the_cpu(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._machine(monkeypatch, "win32", "ARM64")
        found = detect()
        assert found.variant == "opencl"
        assert found.uses_gpu
        monkeypatch.setenv(hardware.VARIANT_ENV, "cpu")
        assert detect().asset_key == "windows-arm64-cpu"

    def test_a_machine_whose_memory_cannot_be_read_has_no_budget(self) -> None:
        assert Hardware("linux", "x64", False, 0, "cpu").coarse_budget == 0


def test_the_real_memory_size_is_read_without_a_path_to_sysctl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimal PATH has no /usr/sbin, where macOS keeps `sysctl`: the absolute path is used."""
    monkeypatch.setenv("PATH", "/nonexistent")
    assert hardware.total_memory() > 0
