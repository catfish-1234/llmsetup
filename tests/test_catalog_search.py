"""Catalog search matches useful model metadata without guessing."""

from dataclasses import replace

from llmsetup.catalog.search import search_models, size_tokens
from llmsetup.types import ModelSpec


def models():
    qwen = ModelSpec(
        id="qwen3-8b", name="Qwen 3 8B", publisher="Alibaba", params_b=8.2,
        tasks=["chat", "coding"], supports_tools=True, supports_vision=True,
        ollama_name="qwen3:8b", hf_repo="Qwen/Qwen3-8B",
    )
    llama = ModelSpec(
        id="llama-3.2-3b", name="Llama 3.2 3B", publisher="Meta", params_b=3,
        tasks=["chat"], is_reasoning=True, gguf_repo="Meta/Llama-3.2-3B-GGUF",
    )
    large = replace(
        qwen, id="qwen3-18b", name="Qwen 3 18B", params_b=18,
        hf_repo="Qwen/Qwen3-18B", ollama_name="qwen3:18b", tasks=["chat"],
        supports_tools=False, supports_vision=False,
        notes="No tools, no vision, and no reasoning.",
    )
    larger = replace(
        qwen, id="qwen3-48b", name="Qwen 3 48B", params_b=48,
        hf_repo="Qwen/Qwen3-48B", ollama_name="qwen3:48b", tasks=["chat"],
        supports_tools=False, supports_vision=False,
        notes="No tools, no vision, and no reasoning.",
    )
    return [llama, qwen, large, larger]


def decimal_models():
    qwen = ModelSpec(
        id="qwen2.5-1.5b", name="Qwen 2.5 1.5B", publisher="Alibaba",
        params_b=1.5, tasks=["chat"], ollama_name="qwen2.5:1.5b",
    )
    tiny = ModelSpec(id="tiny-0.6b", name="Tiny 0.6B", publisher="test", params_b=0.6)
    six = ModelSpec(id="medium-6b", name="Medium 6B", publisher="test", params_b=6)
    moe = ModelSpec(
        id="qwen3-30b-a3b", name="Qwen 3 30B A3B", publisher="Alibaba",
        params_b=30, active_params_b=3, ollama_name="qwen3:30b-a3b",
    )
    return [qwen, tiny, six, moe]


def test_empty_query_preserves_input_order_and_identity():
    catalog = models()
    assert search_models(iter(catalog), "  ") == catalog
    assert search_models(catalog, "")[0] is catalog[0]


def test_compact_names_aliases_and_repositories_match():
    catalog = models()
    assert search_models(catalog, "qwen 3 8b") == [catalog[1]]
    assert search_models(catalog, "qwen3:8b") == [catalog[1]]
    assert search_models(catalog, "llama3.2:3b") == [catalog[0]]
    assert search_models(catalog, "Qwen/Qwen3-8B") == [catalog[1]]


def test_metadata_and_capability_terms_match():
    catalog = models()
    assert search_models(catalog, "Alibaba coding tools") == [catalog[1]]
    assert search_models(catalog, "reasoning") == [catalog[0]]
    assert search_models(catalog, "vision") == [catalog[1]]


def test_exact_ids_rank_first_and_equal_matches_keep_input_order():
    catalog = models()
    duplicate = replace(catalog[1], id="qwen3-8b-copy")
    ordered = [duplicate, catalog[1], catalog[0]]
    assert search_models(ordered, "qwen3-8b")[0] is catalog[1]
    assert search_models(ordered, "Alibaba") == [duplicate, catalog[1]]


def test_size_terms_match_exact_sizes_not_larger_models():
    catalog = models()
    assert search_models(catalog, "8b") == [catalog[1]]
    assert search_models(catalog, "qwen 3 8b") == [catalog[1]]
    assert search_models(catalog, "18b") == [catalog[2]]
    assert search_models(catalog, "48b") == [catalog[3]]


def test_decimal_sizes_match_exact_tokens_and_aliases():
    catalog = decimal_models()
    assert search_models(catalog, "qwen 1.5b") == [catalog[0]]
    assert search_models(catalog, "qwen2.5-1.5b") == [catalog[0]]
    assert search_models(catalog, "qwen2.5-15b") == []
    assert search_models(catalog, "qwen2.5:1.5b") == [catalog[0]]
    assert search_models(catalog, "0.6b") == [catalog[1]]
    assert search_models(catalog, "6b") == [catalog[2]]
    assert search_models(catalog, "5b") == []
    assert search_models(catalog, "qwen3:30b-a3b")[0] is catalog[3]


def test_size_tokens_preserve_decimals_and_reject_suffixes():
    assert size_tokens("Qwen2.5-0.6B qwen3:8b 18b") == ["0.6b", "8b", "18b"]
    assert size_tokens("18b").count("8b") == 0


def test_capabilities_are_not_inferred_from_freeform_notes():
    catalog = models()
    assert search_models(catalog, "tools") == [catalog[1]]
    assert search_models(catalog, "no tools") == []
    assert search_models(catalog, "vision") == [catalog[1]]
    assert search_models(catalog, "reasoning") == [catalog[0]]


def test_code_and_coding_are_mutual_search_terms():
    catalog = models()
    assert search_models(catalog, "code") == [catalog[1]]
    assert search_models(catalog, "coding") == [catalog[1]]


def test_unrelated_query_has_no_weak_guess():
    assert search_models(models(), "zzzzunrelated") == []
