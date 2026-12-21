"""What the local engine knows about the model, and which setup fits which machine."""

import json

import pytest

from domyn.agents.llm.engines import fit as fitting
from domyn.agents.llm.engines.hardware import Hardware
from domyn.agents.llm.engines.manifest import GIB, MIB, load_llama_cpp, load_model

ASSET_KEYS = {
    "macos-arm64-metal",
    "linux-x64-cpu",
    "linux-x64-vulkan",
    "linux-arm64-cpu",
    "linux-arm64-vulkan",
    "windows-x64-cpu",
    "windows-x64-vulkan",
    "windows-arm64-cpu",
    "windows-arm64-vulkan",
    "windows-arm64-opencl",
}


class TestThePinnedFiles:
    def test_every_machine_the_engine_names_has_a_pinned_build(self) -> None:
        pinned = load_llama_cpp()
        assert set(pinned.assets) == ASSET_KEYS
        for system, machine, variant in (
            ("macos", "arm64", "metal"),
            ("linux", "x64", "cpu"),
            ("windows", "arm64", "vulkan"),
            ("windows", "arm64", "opencl"),
        ):
            hardware = Hardware(system, machine, False, 16 * GIB, variant)
            assert hardware.asset_key in pinned.assets

    def test_a_build_is_pinned_by_checksum_and_size_and_new_enough_for_the_model(self) -> None:
        pinned, model = load_llama_cpp(), load_model()
        assert pinned.build >= pinned.min_build >= model.min_llama_build
        for asset in pinned.assets.values():
            assert len(asset.sha256) == 64 and int(asset.sha256, 16) >= 0
            assert asset.size > 1_000_000
            assert asset.url.startswith("https://github.com/ggml-org/llama.cpp/releases/download/")
            assert asset.url.endswith(asset.name)
            assert f"b{pinned.build}" in asset.name

    def test_the_model_files_are_pinned_to_a_revision_and_a_checksum(self) -> None:
        model = load_model()
        assert len(model.revision) == 40
        for file in model.files:
            assert len(file.sha256) == 64
            url = model.file_url(file)
            assert (
                url == f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{file.name}"
            )

    def test_the_files_come_least_quantized_first(self) -> None:
        model = load_model()
        assert [file.quant for file in model.files] == ["bf16", "q8_0", "q4_k_m"]
        assert model.file_for("nope") is None

    def test_the_json_is_what_the_update_script_writes(self) -> None:
        from domyn.agents.llm.engines import manifest

        raw = json.loads((manifest._HERE / "llama_cpp.json").read_text())
        assert raw["url"].endswith("/{name}")
        assert set(raw["assets"]) == ASSET_KEYS


class TestWhatFits:
    model = load_model()

    @pytest.mark.parametrize(
        ("ram_gib", "expected"),
        [
            (8, None),
            (12, None),
            (16, ("q4_k_m", 65536)),
            (18, ("q4_k_m", 65536)),
            (20, ("q8_0", 65536)),
            (24, ("bf16", 65536)),
            (32, ("bf16", 65536)),
            (36, ("bf16", 131072)),
            (48, ("bf16", 131072)),
            (64, ("bf16", 262144)),
        ],
    )
    def test_bf16_is_tried_at_every_context_before_q8_0(
        self, ram_gib: int, expected: tuple[str, int] | None
    ) -> None:
        budget = int(ram_gib * 0.7 * GIB)  # Hardware.coarse_budget
        plan = fitting.fit(self.model, budget)
        assert (plan and (plan.file.quant, plan.context)) == expected
        if plan is not None:
            assert plan.need_bytes + fitting.headroom(budget) <= budget

    def test_the_cache_is_always_f16(self) -> None:
        for budget in (12 * GIB, 40 * GIB):
            plan = fitting.fit(self.model, budget)
            assert plan is not None
            assert plan.cache_flags == ("-ctk", "f16", "-ctv", "f16")

    def test_nothing_fits_below_the_smallest_requirement_and_something_does_at_it(self) -> None:
        needed = fitting.smallest_requirement(self.model)
        assert fitting.fit(self.model, needed) is not None
        assert fitting.fit(self.model, needed - 256 * MIB) is None
        assert fitting.fit(self.model, 3 * GIB) is None

    def test_the_smallest_requirement_of_a_named_quant_is_its_own(self) -> None:
        needed = fitting.smallest_requirement(self.model, "bf16")
        assert needed > fitting.smallest_requirement(self.model)
        assert fitting.fit(self.model, needed, quant="bf16") is not None
        assert fitting.fit(self.model, needed - 256 * MIB, quant="bf16") is None

    def test_headroom_is_a_floor_and_a_share(self) -> None:
        assert fitting.headroom(4 * GIB) == fitting.HEADROOM_FLOOR
        assert fitting.headroom(40 * GIB) == int(40 * GIB * fitting.HEADROOM_SHARE)

    def test_a_named_quant_is_the_only_one_tried(self) -> None:
        plan = fitting.fit(self.model, 40 * GIB, quant="q8_0")
        assert plan is not None and plan.file.quant == "q8_0"
        assert fitting.fit(self.model, 40 * GIB, quant="missing") is None
        assert fitting.fit(self.model, 10 * GIB, quant="bf16") is None

    def test_the_estimate_grows_with_the_context(self) -> None:
        file = self.model.file_for("q8_0")
        assert file is not None
        needs = [fitting.need_bytes(self.model, file, c) for c in (16384, 65536, 262144)]
        assert needs == sorted(needs)
        # The model card, q8_0 weights and an f16 cache: ~31 GiB at 256k.
        assert 30 * GIB < needs[2] < 33 * GIB
