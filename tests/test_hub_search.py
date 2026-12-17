from __future__ import annotations

import urllib.parse

import pytest

from llmsetup.catalog import hub
from llmsetup.catalog.catalog import Catalog
from llmsetup.types import ModelSpec
from llmsetup.util.errors import CatalogError
from llmsetup.util.fs import app_dir


def test_search_keywords_are_encoded_and_results_are_safe_and_ranked():
    requests = []

    def get_json(url):
        requests.append(url)
        return [
            {"id": "org/Qwen Model-GGUF", "downloads": 3, "likes": 4},
            {"id": "org/Qwen-Model-GGUF", "downloads": 9, "likes": 1},
            {"id": "org/Qwen-Model-GGUF", "downloads": 5},
            {"id": "../escape", "downloads": 999},
            None,
            {"id": "else/other", "downloads": 200},
        ]

    found = hub.search_gguf("qwen model", limit=2, get_json=get_json)
    assert found == [{"repo": "org/Qwen-Model-GGUF", "downloads": 9, "likes": 1}]
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(requests[0]).query)
    assert query["search"] == ["qwen"]
    assert query["filter"] == ["gguf"] and query["limit"] == ["100"]
    assert len(requests) == 1


def test_hub_single_keyword_and_whole_decimal_sizes():
    def results(_url):
        return [{"id": "org/Qwen-0.6B-GGUF"}, {"id": "org/Qwen-6B-GGUF"}]

    assert len(hub.search_gguf("qwen", get_json=results)) == 2
    for size in ("0.6B", "6B"):
        hits = hub.search_gguf(f"qwen {size}", get_json=results)
        assert [row["repo"] for row in hits] == [f"org/Qwen-{size}-GGUF"]


def test_search_handles_blank_empty_and_failed_response():
    def unexpected(_url):
        raise AssertionError("blank query must not issue a request")

    assert hub.search_gguf("  ", get_json=unexpected) == []
    assert hub.search_gguf("qwen", get_json=lambda _url: []) == []
    with pytest.raises(CatalogError, match="search failed"):
        hub.search_gguf("qwen", get_json=lambda _url: None)
    with pytest.raises(CatalogError, match="invalid model search"):
        hub.search_gguf("qwen", get_json=lambda _url: {})


def test_raw_repo_search_is_exact():
    result = hub.search_gguf(
        "org/Model-GGUF",
        get_json=lambda _url: [
            {"id": "org/Model-GGUF", "downloads": 12},
            {"id": "org/Model-GGUF-Other", "downloads": 100},
        ],
    )
    assert result == [{"repo": "org/Model-GGUF", "downloads": 12, "likes": 0}]


def test_size_query_does_not_match_a_different_model_size():
    result = hub.search_gguf(
        "qwen 8b",
        get_json=lambda _url: [
            {"id": "org/Qwen3-18B-GGUF", "downloads": 200},
            {"id": "org/Qwen3-8B-GGUF", "downloads": 10},
        ],
    )
    assert result == [{"repo": "org/Qwen3-8B-GGUF", "downloads": 10, "likes": 0}]


def test_exact_repo_url_search_returns_only_the_repo():
    result = hub.search_gguf(
        "https://huggingface.co/org/Model-GGUF/tree/main",
        get_json=lambda _url: [
            {"id": "org/Model-GGUF", "downloads": "12", "likes": None},
            {"id": "org/Model-GGUF-Other", "downloads": 100},
        ],
    )
    assert result == [{"repo": "org/Model-GGUF", "downloads": 12, "likes": 0}]


def test_preview_overlay_preserves_catalog_and_arch_provenance(catalog):
    entry = {
        "id": "new-model-gguf", "name": "New model", "publisher": "org",
        "params_b": 7, "gguf_repo": "org/New-Model-GGUF",
        "hf_repo": "unrelated/native-weights", "ollama_name": "unrelated:latest",
        "recommended_quants": ["Q4_K_M"], "arch_source": "estimated",
    }
    before = list(catalog.models)
    overlay, spec = hub.preview_entry(entry, catalog)
    assert catalog.models == before and catalog.get("new-model-gguf") is None
    assert overlay.get(spec.id) == spec
    assert overlay.arch_source(spec.id) == "estimated"
    assert spec.gguf_repo == "org/New-Model-GGUF"
    assert spec.hf_repo is None and spec.ollama_name is None


def test_preview_io_is_read_only_and_revision_bound(monkeypatch, catalog):
    revision = "a" * 40
    requested = []

    def fake_get_json(url):
        requested.append(url)
        if url.endswith("/api/models/org/ReadOnly-7B-GGUF"):
            return {
                "sha": revision,
                "siblings": [{"rfilename": "ReadOnly-7B-Q4_K_M.gguf"}],
                "cardData": {"base_model": None},
                "tags": [],
            }
        if url.endswith(f"/org/ReadOnly-7B-GGUF/resolve/{revision}/config.json"):
            return {"text_config": "hostile metadata"}
        return None

    monkeypatch.setattr(hub, "_get_json", fake_get_json)
    overlay, spec = hub.preview_repo("org/ReadOnly-7B-GGUF", catalog)
    assert not app_dir().exists()
    assert spec.gguf_repo == "org/ReadOnly-7B-GGUF"
    assert spec.gguf_revision == revision
    assert overlay.arch_source(spec.id) == "estimated"
    assert any(url.endswith(f"/resolve/{revision}/config.json") for url in requested)
    assert len(requested) == 2


def test_optional_base_can_be_gated_but_explicit_replay_must_read_its_pin(monkeypatch, catalog):
    repo = "org/Example-7B-GGUF"
    base_sha = "b" * 40

    def fetch(url):
        if url.endswith(f"/api/models/{repo}"):
            return {"sha": "a" * 40, "cardData": {"base_model": "gated/Original"},
                    "siblings": [{"rfilename": "Example-Q4_K_M.gguf"}]}
        return None

    monkeypatch.setattr(hub, "_get_json", fetch)
    monkeypatch.setattr(hub, "saved_revision", lambda r: base_sha if r == "gated/Original" else None)
    overlay, spec = hub.preview_repo(repo, catalog)
    assert spec.params_b == 7 and overlay.arch_source(spec.id) == "estimated"
    with pytest.raises(CatalogError, match="cannot read gated/Original"):
        hub.preview_repo(repo, catalog, base_revision=base_sha)


def test_preview_uses_base_pin_for_size_and_skips_invalid_layer_count(monkeypatch, catalog):
    base_sha = "b" * 40
    repo_sha = "a" * 40
    repo = "org/Conversion-GGUF"
    base = "owner/Base"
    responses = {
        f"/api/models/{repo}": {"sha": repo_sha, "cardData": {"base_model": base},
                                "siblings": [{"rfilename": "Conversion-Q4_K_M.gguf"}]},
        f"/{repo}/resolve/{repo_sha}/config.json": None,
        f"/{base}/resolve/{base_sha}/config.json": {"num_hidden_layers": float("inf"),
                                                     "hidden_size": 4096, "num_attention_heads": 32},
        f"/api/models/{base}/revision/{base_sha}": {"safetensors": {"total": 3_000_000_000}},
    }
    monkeypatch.setattr(hub, "saved_revision", lambda r: base_sha if r == base else None)
    monkeypatch.setattr(hub, "_get_json", lambda url: responses[url.removeprefix(hub.HF_ENDPOINT)])
    overlay, spec = hub.preview_repo(repo, catalog)
    assert spec.params_b == 3 and spec.gguf_revision == repo_sha
    assert overlay.arch_source(spec.id) == "estimated"
    assert not app_dir().exists()


def test_preview_rejects_same_slug_with_different_repo(catalog):
    collision = ModelSpec(id="new-model-gguf", name="Other", publisher="org", params_b=7,
                          gguf_repo="other/New-Model-GGUF", recommended_quants=["Q4_K_M"])
    catalog = Catalog([*catalog.models, collision], dict(catalog.quant_bpw), extras=catalog.extras)
    entry = {
        "id": "new-model-gguf", "name": "New", "publisher": "org", "params_b": 7,
        "gguf_repo": "org/New-Model-GGUF", "recommended_quants": ["Q4_K_M"],
        "arch_source": "estimated",
    }
    with pytest.raises(CatalogError, match="belongs to"):
        hub.preview_entry(entry, catalog)
