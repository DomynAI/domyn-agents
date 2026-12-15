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
}


class TestThePinnedFiles:
    def test_every_machine_the_engine_names_has_a_pinned_build(self) -> None:
        pinned = load_llama_cpp()
        assert set(pinned.assets) == ASSET_KEYS
        for system, machine, variant in (
            ("macos", "arm64", "metal"),
            ("linux", "x64", "cpu"),
            ("windows", "arm64", "vulkan"),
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
            assert file.size > file.weights_bytes // 2
            url = model.file_url(file)
            assert (
                url == f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{file.name}"
            )

    def test_only_the_files_marked_automatic_are_chosen_without_being_asked(self) -> None:
        model = load_model()
        assert [file.quant for file in model.ladder()] == ["q8_0"]
        assert model.file_for("bf16") is not None and not model.file_for("bf16").auto
        assert model.file_for("nope") is None

    def test_the_json_is_what_the_update_script_writes(self) -> None:
        from domyn.agents.llm.engines import manifest

        raw = json.loads((manifest._HERE / "llama_cpp.json").read_text())
        assert raw["url"].endswith("/{name}")
        assert set(raw["assets"]) == ASSET_KEYS


class TestWhatFits:
    model = load_model()

    def test_a_big_machine_gets_the_whole_window_with_the_cache_halved(self) -> None:
        plan = fitting.fit(self.model, 27 * GIB)
        assert plan is not None
        assert (plan.file.quant, plan.context, plan.kv_type) == ("q8_0", 262144, "q8_0")
        assert plan.cache_flags == ("-ctk", "q8_0", "-ctv", "q8_0")
        assert plan.need_bytes + fitting.headroom(27 * GIB) <= 27 * GIB

    def test_a_smaller_machine_gets_a_smaller_window_not_a_refusal(self) -> None:
        plans = [
            fitting.fit(self.model, budget * MIB)
            for budget in (24 * 1024, 12 * 1024, 9 * 1024, 8300)
        ]
        assert all(plan is not None for plan in plans)
        contexts = [plan.context for plan in plans if plan is not None]
        assert contexts == sorted(contexts, reverse=True)
        assert contexts[0] > contexts[-1] >= self.model.min_context

    def test_the_cache_is_only_halved_above_the_threshold(self) -> None:
        plan = fitting.fit(self.model, 10 * GIB)
        assert plan is not None and plan.context <= 65536 and plan.kv_type == "f16"
        assert plan.cache_flags == ()

    def test_nothing_fits_below_the_smallest_requirement_and_something_does_at_it(self) -> None:
        needed = fitting.smallest_requirement(self.model)
        assert fitting.fit(self.model, needed) is not None
        assert fitting.fit(self.model, needed - 256 * MIB) is None
        assert fitting.fit(self.model, 3 * GIB) is None

    def test_headroom_is_a_floor_and_a_share(self) -> None:
        assert fitting.headroom(4 * GIB) == fitting.HEADROOM_FLOOR
        assert fitting.headroom(40 * GIB) == int(40 * GIB * fitting.HEADROOM_SHARE)

    def test_a_named_quant_bypasses_the_automatic_ladder(self) -> None:
        plan = fitting.fit(self.model, 40 * GIB, quant="bf16")
        assert plan is not None and plan.file.quant == "bf16"
        assert fitting.fit(self.model, 40 * GIB, quant="missing") is None
        assert fitting.fit(self.model, 9 * GIB, quant="bf16") is None

    def test_the_context_can_be_capped(self) -> None:
        plan = fitting.fit(self.model, 40 * GIB, max_context=32768)
        assert plan is not None and plan.context == 32768

    def test_the_estimate_grows_with_the_context(self) -> None:
        file = self.model.files[0]
        needs = [fitting.need_bytes(self.model, file, c) for c in (16384, 65536, 262144)]
        assert needs == sorted(needs)
        # The model card: ~11 GiB at 64k with an f16 cache.
        assert 10 * GIB < needs[1] < 12.5 * GIB
