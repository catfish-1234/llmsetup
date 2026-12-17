from dataclasses import replace

import pytest
from conftest import make_hardware

from llmsetup.catalog.catalog import Catalog
from llmsetup.planner.browser import cached_quants, preview_model, recommendations
from llmsetup.types import ModelSpec, Task, UseCaseProfile
from llmsetup.util.errors import PlanningError


def spec(model_id, params, **kwargs):
    values = {
        "id": model_id,
        "name": model_id,
        "publisher": "test",
        "params_b": params,
        "layers": 16,
        "hidden_size": 1024,
        "kv_heads": 4,
        "max_context": 16384,
        "tasks": ["chat"],
        "gguf_repo": f"test/{model_id}-GGUF",
        "recommended_quants": ["Q4_K_M", "Q8_0"],
    }
    values.update(kwargs)
    return ModelSpec(**values)


def catalog_of(*models):
    return Catalog(list(models), {"Q4_K_M": 4.85, "Q8_0": 8.5})


def hardware(**kwargs):
    return replace(make_hardware(**kwargs), runtime_availability={"llamacpp": True})


def test_preview_pins_model_while_recommendations_rank_for_the_task():
    small = spec("small", 2)
    large = spec("large", 10, tasks=["coding"])
    catalog = catalog_of(small, large)
    hw = hardware(vram_gb=8, ram_gb=32)
    profile = UseCaseProfile(tasks=[Task.CHAT], context_tokens=4096)

    suggested = recommendations(profile, hw, catalog, runtime="llamacpp")
    preview = preview_model(large, profile, hw, catalog, runtime="llamacpp")

    assert suggested[0].model.id == "small"
    assert preview.best.model.id == "large"
    assert preview.best.quant in large.recommended_quants
    assert preview.runtime == "llamacpp"
    assert preview.best.estimate.context_tokens == profile.context_tokens
    assert len({candidate.model.id for candidate in suggested}) == len(suggested)


def test_recommendations_can_plan_on_cpu_and_return_empty_when_nothing_fits():
    model = spec("cpu-fit", 2)
    cpu = hardware(vram_gb=0, ram_gb=16, vendor=None, cores=4)
    profile = UseCaseProfile(tasks=[Task.CHAT], context_tokens=2048)

    candidates = recommendations(profile, cpu, catalog_of(model), runtime="llamacpp")

    assert candidates
    assert candidates[0].gpu_fraction == 0
    assert recommendations(
        profile, hardware(vram_gb=0, ram_gb=1, vendor=None, cores=2),
        catalog_of(spec("too-large", 64)), runtime="llamacpp",
    ) == []


def test_preview_reports_unfit_model_instead_of_switching_to_another():
    large = spec("large", 64)
    smaller = spec("small", 2)
    catalog = catalog_of(large, smaller)
    profile = UseCaseProfile(tasks=[Task.CHAT], context_tokens=2048)

    with pytest.raises(PlanningError, match="does not fit"):
        preview_model(large, profile, hardware(vram_gb=0, ram_gb=2, vendor=None), catalog,
                      runtime="llamacpp")


def test_cached_quants_only_reports_existing_shared_store_entries(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMSETUP_MODEL_STORE", str(tmp_path / "store"))
    model = spec("cached", 2, gguf_revision="a" * 40)
    quant_dir = tmp_path / "store" / "test" / "cached" / "Q4_K_M" / ("a" * 40)
    quant_dir.mkdir(parents=True)
    (quant_dir / "weights.gguf").write_bytes(b"local")
    arbitrary = tmp_path / "elsewhere" / "weights-Q8_0.gguf"
    arbitrary.parent.mkdir()
    arbitrary.write_bytes(b"not in shared store")

    assert cached_quants(model) == ["Q4_K_M"]
    assert not (tmp_path / "store" / "test" / "cached" / "Q8_0").exists()
    assert not list((tmp_path / "store").rglob("*.tmp"))


def test_cached_quants_discovers_complete_nonrecommended_quants_safely(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv("LLMSETUP_MODEL_STORE", str(store))
    revision = "a" * 40
    model = spec("cached-extra", 2, gguf_revision=revision)
    model_dir = store / "test" / "cached-extra"

    extra = model_dir / "Q5_K_M" / revision
    extra.mkdir(parents=True)
    (extra / "weights.gguf").write_bytes(b"complete")

    incomplete = model_dir / "Q6_K" / revision
    incomplete.mkdir(parents=True)
    (incomplete / "part-00001-of-00002.gguf").write_bytes(b"one shard")

    wrong_revision = model_dir / "Q8_0" / ("b" * 40)
    wrong_revision.mkdir(parents=True)
    (wrong_revision / "weights.gguf").write_bytes(b"wrong revision")

    malformed = model_dir / "not-a-quant!" / revision
    malformed.mkdir(parents=True)
    (malformed / "weights.gguf").write_bytes(b"malformed")

    assert cached_quants(model) == ["Q5_K_M"]


def test_cached_quants_ignores_quant_symlinks_escaping_store(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv("LLMSETUP_MODEL_STORE", str(store))
    model = spec("cached-link", 2)
    model_dir = store / "test" / "cached-link"
    model_dir.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "weights.gguf").write_bytes(b"outside store")
    try:
        (model_dir / "Q3_K_M").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")

    assert cached_quants(model) == []
