"""Lightweight, deterministic search over catalog model metadata."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple

from llmsetup.types import ModelSpec

_SIZE_TOKEN = re.compile(r"(?<![\w.])\d+(?:\.\d+)?b(?!\w)", re.IGNORECASE)


def _normalize(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def size_tokens(text: str) -> List[str]:
    """Extract complete parameter-size tokens, without matching numeric suffixes."""
    return [match.casefold() for match in _SIZE_TOKEN.findall(text)]


def _capabilities(model: ModelSpec) -> Dict[str, bool]:
    return {
        "tools": model.supports_tools,
        "vision": model.supports_vision,
        "json": model.supports_json,
        "reasoning": model.is_reasoning,
        "embedding": model.is_embedding,
        "fim": model.supports_fim,
        "code completion": model.supports_fim,
        "draft": model.draft_capable,
        "mtp": model.mtp_heads,
        "moe": model.is_moe,
    }


def _aliases(model: ModelSpec) -> Tuple[str, ...]:
    return tuple(value for value in (
        model.id, model.name, model.ollama_name, model.gguf_repo,
        model.hf_repo, model.mlx_repo,
    ) if value)


def search_models(models: Iterable[ModelSpec], query: str) -> List[ModelSpec]:
    """Rank matching specs, preserving input order for equal-strength matches.

    Empty searches deliberately return the caller's order: callers can place
    recommendations first without the search layer overriding that choice.
    """
    if not query or not query.strip():
        return list(models)
    needle = _normalize(query)
    if not needle:
        return []
    literal = query.strip().casefold()
    words = [_normalize(word) for word in re.findall(r"[\w.]+", query) if not size_tokens(word)]
    sizes = set(size_tokens(query))
    ranked = []
    for model in models:
        aliases = _aliases(model)
        if literal == model.id.casefold():
            ranked.append((0, model))
            continue
        if any(literal == alias.casefold() for alias in aliases):
            ranked.append((1, model))
            continue
        if sizes:
            available = set(size_tokens(" ".join(aliases)))
            available.add(f"{model.params_b:g}b")
            if model.active_params_b is not None:
                available.add(f"{model.active_params_b:g}b")
            if not sizes.issubset(available):
                continue
        capabilities = _capabilities(model)
        if any(term in capabilities and not capabilities[term] for term in words):
            continue
        fields = [_normalize(alias) for alias in aliases]
        if needle in fields or (sizes and not words):
            ranked.append((2, model))
            continue
        fields.extend((_normalize(model.family), _normalize(model.publisher), *model.tasks))
        if model.license != "unknown":
            fields.append(_normalize(model.license))
        if "coding" in model.tasks:
            fields.append("code")
        fields.extend(term for term, enabled in capabilities.items() if enabled)
        if any(needle in field for field in fields):
            ranked.append((3, model))
        elif words and all(any(word in field for field in fields) for word in words):
            ranked.append((4, model))
    ranked.sort(key=lambda hit: hit[0])
    return [model for _, model in ranked]
