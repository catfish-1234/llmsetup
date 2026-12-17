"""Any Hugging Face GGUF repo, or a named variant of a catalog model, as a catalog entry.

The bundled catalog is curated: it is what llmsetup recommends. Some people want a model it does
not list: a fine-tune, a quantization from a publisher they trust, or a decensored ("abliterated")
derivative, which discovery deliberately never recommends to someone who did not ask for one.
These are the ways to ask:

    llmsetup setup --model hf:bartowski/SomeModel-GGUF
    llmsetup setup --model qwen3-8b --variant abliterated

Either way the result is an ordinary entry in your overlay catalog ($LLMSETUP_HOME/catalog.d),
planned, fitted and verified like every other model. A variant keeps its base model's
architecture, which a fine-tune or abliteration does not change, so its memory plan is as exact
as the base's, and it drops every pointer to the base's own weights (its Ollama tag, its
safetensors and MLX repos), so nothing can quietly serve the original under the variant's name.
A repo of unknown lineage takes its architecture from its own config.json or its base model's;
without either the plan is marked estimated, and the GGUF header corrects it once downloaded.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from llmsetup.catalog.catalog import Catalog, _record_extras, _to_spec
from llmsetup.catalog.discover import (
    _QUANT_RE,
    _get_json,
    _license_of,
    _likely_tools,
    _tasks_for,
    active_params_from_name,
    architecture_from_config,
    fetch_config,
    params_from_metadata,
    slug_for,
)
from llmsetup.catalog.search import size_tokens
from llmsetup.download import (
    HF_ENDPOINT,
    is_projector,
    saved_revision,
    validate_repo,
    validate_revision,
)
from llmsetup.types import ModelSpec
from llmsetup.util.errors import CatalogError, ProvisionError

GetJson = Callable[..., Optional[Any]]

#: Names a technique goes by. Abliteration is now mostly published as "heretic".
VARIANT_ALIASES: Dict[str, tuple] = {
    "abliterated": ("abliterated", "heretic"),
    "heretic": ("heretic", "abliterated"),
    "uncensored": ("uncensored", "abliterated", "heretic"),
}

#: Fields that point at a model's weights; a variant replaces them all with its own GGUF repo.
SOURCE_FIELDS = ("ollama_name", "hf_repo", "mlx_repo", "gguf_revision", "hf_revision", "mlx_revision")


def parse_hub_ref(value: str) -> Optional[str]:
    """``owner/repo`` from ``hf:owner/repo`` or a huggingface.co URL; None for anything else."""
    text = value.strip()
    match = re.match(r"^(?:hf:|(?:https?://)?(?:www\.)?huggingface\.co/)([\w.-]+/[\w.-]+)(?:/.*)?$", text)
    return match.group(1) if match else None


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _repo_files(repo: str, get_json: GetJson) -> Optional[Dict[str, Any]]:
    info = get_json(f"{HF_ENDPOINT}/api/models/{urllib.parse.quote(repo, safe='/')}")
    return info if isinstance(info, dict) else None


def _gguf_facts(info: Dict[str, Any]) -> Dict[str, Any]:
    """Quantizations published, and whether a vision projector ships beside them."""
    siblings = info.get("siblings")
    ggufs = [name for item in siblings if isinstance(item, dict)
             and isinstance(name := item.get("rfilename"), str)
             and name.lower().endswith(".gguf")] if isinstance(siblings, list) else []
    quants = sorted({m.group(1) for n in ggufs if not is_projector(n) for m in [_QUANT_RE.search(n)] if m})
    return {"quants": quants, "projector": any(is_projector(n) for n in ggufs), "has_gguf": bool(ggufs)}


def find_variants(spec: ModelSpec, keyword: str, *, get_json: GetJson = _get_json,
                  check: int = 5) -> List[Dict[str, Any]]:
    """GGUF repos of ``keyword`` derivatives of ``spec``, most downloaded first.

    A candidate must name the base model (so a different size of the same family is not taken
    for it), carry one of the keyword's names, and publish GGUF quantizations.
    """
    base = (spec.hf_repo or spec.gguf_repo or spec.id).split("/")[-1]
    base = re.sub(r"(?i)[-_.]gguf$", "", base)
    base_key = _norm(base)
    terms = VARIANT_ALIASES.get(keyword.lower(), (keyword.lower(),))

    seen: Dict[str, Dict[str, Any]] = {}
    for search in [base, *(f"{base}-{term}" for term in terms)]:
        query = urllib.parse.urlencode({"search": search, "filter": "gguf", "sort": "downloads",
                                        "direction": "-1", "limit": "100"})
        for item in get_json(f"{HF_ENDPOINT}/api/models?{query}") or []:
            repo = str(item.get("id") or item.get("modelId") or "")
            lowered = repo.lower()
            if not repo or repo in seen or base_key not in _norm(repo.split("/")[-1]):
                continue
            if not any(term in lowered for term in terms):
                continue
            seen[repo] = {"repo": repo, "downloads": int(item.get("downloads") or 0),
                          "likes": int(item.get("likes") or 0)}

    ranked = sorted(seen.values(), key=lambda c: (c["downloads"], c["likes"]), reverse=True)
    usable = []
    for candidate in ranked[:check]:
        info = _repo_files(candidate["repo"], get_json)
        facts = _gguf_facts(info) if info else None
        if facts and facts["quants"]:
            usable.append({**candidate, **facts})
    return usable


def variant_entry(spec: ModelSpec, keyword: str, candidate: Dict[str, Any]) -> Dict[str, Any]:
    """The catalog entry for one variant: the base's architecture, the variant's weights."""
    entry = {k: v for k, v in asdict(spec).items() if v is not None and k not in SOURCE_FIELDS}
    published = list(candidate["quants"])
    preferred = [q for q in spec.recommended_quants if q in published]
    entry.update({
        "id": f"{spec.id}-{_norm(keyword)}",
        "name": f"{spec.name} ({keyword})",
        "publisher": candidate["repo"].split("/")[0],
        "gguf_repo": candidate["repo"],
        "recommended_quants": preferred or published[:4],
        # A repo without a projector serves the language model only.
        "supports_vision": bool(spec.supports_vision and candidate.get("projector")),
        "notes": (f"{keyword} derivative of {spec.name} from {candidate['repo']}, chosen explicitly "
                  f"with --variant. Same architecture as {spec.id}; its behaviour and licence terms "
                  f"are the publisher's, so read the model card."),
    })
    return entry


def _count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def search_gguf(query: str, *, limit: int = 20,
                get_json: GetJson = _get_json) -> List[Dict[str, Any]]:
    """Search Hugging Face's GGUF-filtered model index; never fetch per-repo details."""
    text = query.strip()
    if not text:
        return []
    limit = max(1, min(int(limit), 100))
    # Bare names like "qwen" are keywords, even though the download API also
    # accepts them as legacy repository IDs.
    repo = parse_hub_ref(text)
    if repo or "/" in text:
        repo = validate_repo(repo or text)
    sizes = set(size_tokens(text))
    terms = [part for part in re.findall(r"[a-z0-9]+(?:\.\d+b?)?", text.casefold())
             if part not in sizes]
    fragment = next((part for part in terms if not part.isdigit()), text)
    params = {"filter": "gguf", "sort": "downloads", "direction": "-1",
              "limit": "100" if repo or sizes or len(terms) > 1 else str(limit),
              "search": repo or fragment}
    result = get_json(f"{HF_ENDPOINT}/api/models?{urllib.parse.urlencode(params)}")
    if result is None:
        raise CatalogError("Hugging Face model search failed",
                           hint="check your network connection and try again")
    if not isinstance(result, list):
        raise CatalogError("Hugging Face returned an invalid model search response")
    found: Dict[str, Dict[str, Any]] = {}
    for item in result:
        if not isinstance(item, dict):
            continue
        candidate = item.get("id") or item.get("modelId")
        if not isinstance(candidate, str):
            continue
        try:
            candidate = validate_repo(candidate)
        except ProvisionError:
            continue
        if "/" not in candidate or (repo and candidate.casefold() != repo.casefold()):
            continue
        if not repo and (any(term not in candidate.casefold() for term in terms)
                         or (sizes and not sizes.issubset(size_tokens(candidate.split("/")[-1])))):
            continue
        downloads = _count(item.get("downloads"))
        if candidate not in found or downloads > found[candidate]["downloads"]:
            found[candidate] = {"repo": candidate, "downloads": downloads,
                                "likes": _count(item.get("likes"))}
    return sorted(found.values(), key=lambda item: (item["downloads"], item["likes"]),
                  reverse=True)[:limit]


def preview_entry(entry: Dict[str, Any], catalog: Catalog) -> Tuple[Catalog, ModelSpec]:
    """Normalize a Hub preview entry without inheriting unrelated catalog weights."""
    if not isinstance(entry, dict):
        raise CatalogError("invalid Hugging Face preview entry")
    try:
        repo = validate_repo(entry.get("gguf_repo") or "")
    except ProvisionError as exc:
        raise CatalogError(f"invalid Hugging Face preview repo: {exc.message}") from None
    if not isinstance(entry.get("recommended_quants"), (list, tuple)) or not entry["recommended_quants"]:
        raise CatalogError(f"{repo} publishes no model GGUF files",
                           hint="look for a repo containing GGUF weight files, not only a projector")
    model_id = slug_for(repo)
    if entry.get("id") != model_id:
        raise CatalogError("Hugging Face preview id does not match its repository",
                           hint="select the repository again to refresh its preview")
    existing = catalog.get(model_id)
    if existing is not None and existing.gguf_repo != repo:
        raise CatalogError(
            f"cannot preview {repo}: catalog id {model_id!r} belongs to "
            f"{existing.gguf_repo or 'a different model'}",
            hint="choose a different catalog id or remove the conflicting catalog entry",
        )
    normalized = {key: value for key, value in entry.items() if key not in SOURCE_FIELDS}
    normalized["gguf_repo"] = repo
    if entry.get("gguf_revision") is not None:
        try:
            normalized["gguf_revision"] = validate_revision(entry["gguf_revision"])
        except ProvisionError as exc:
            raise CatalogError(f"{repo}.gguf_revision: {exc.message}") from None
    spec = _to_spec(normalized, Path("<Hugging Face preview>"))
    models = [model for model in catalog.models if model.id != model_id] + [spec]
    extras = {key: value for key, value in catalog.extras.items() if key != model_id}
    _record_extras(extras, model_id, entry)
    overlay = Catalog(models, catalog.quant_bpw, catalog.updated, catalog.sources, extras)
    return overlay, spec


def preview_repo(repo: str, catalog: Catalog, *, revision: Optional[str] = None,
                 base_revision: Optional[str] = None) -> Tuple[Catalog, ModelSpec]:
    """Resolve just the selected model and any needed base metadata, without writing pins."""
    repo = validate_repo(repo)
    if revision is None:
        revision = next((m.gguf_revision for m in catalog.models
                         if m.gguf_repo == repo and m.gguf_revision), None)
    pins: Dict[str, str] = {}
    metadata: Dict[str, Optional[Dict[str, Any]]] = {}

    def info_for(target: str) -> Optional[Dict[str, Any]]:
        if target not in metadata:
            pin = revision if target == repo else base_revision
            if pin is None:
                pin = saved_revision(target)
            url = f"{HF_ENDPOINT}/api/models/{urllib.parse.quote(target, safe='/')}"
            info = _get_json(f"{url}/revision/{validate_revision(pin)}" if pin is not None else url)
            if isinstance(info, dict):
                pins[target] = validate_revision(pin or info.get("sha"))
                metadata[target] = info
            elif target == repo or base_revision is not None:
                raise CatalogError(f"cannot read {target} from Hugging Face",
                                   hint="check the revision, your network and access to the model")
            else:
                metadata[target] = None
        return metadata[target]

    def config_for(target: str) -> Optional[Dict[str, Any]]:
        if not info_for(target):
            return None
        safe = urllib.parse.quote(target, safe="/")
        config = _get_json(f"{HF_ENDPOINT}/{safe}/resolve/{pins[target]}/config.json")
        return config if isinstance(config, dict) else None

    entry = _entry(repo, info_for, config_for)
    entry["gguf_revision"] = pins.pop(repo)
    if pins:
        entry["base_revision"] = next(iter(pins.values()))
    return preview_entry(entry, catalog)


def repo_entry(repo: str, *, get_json: GetJson = _get_json,
               config_for: Callable[[str], Optional[Dict[str, Any]]] = fetch_config) -> Dict[str, Any]:
    """The catalog entry for an arbitrary Hugging Face GGUF repo."""
    return _entry(validate_repo(repo), lambda name: _repo_files(name, get_json), config_for)


def _entry(repo: str, info_for: Callable[[str], Optional[Dict[str, Any]]],
           config_for: Callable[[str], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    info = info_for(repo)
    if info is None:
        raise CatalogError(f"could not read {repo} from Hugging Face",
                           hint="check the name, your network, and HF_TOKEN for a gated repo")
    facts = _gguf_facts(info)
    if not facts["quants"]:
        raise CatalogError(f"{repo} publishes no GGUF weights with a recognized precision",
                           hint="look for a repo containing e.g. Q4_K_M weight files, not only a projector")
    card = info.get("cardData")
    card = card if isinstance(card, dict) else {}
    bases = card.get("base_model")
    first = bases[0] if isinstance(bases, list) and bases else bases
    base: Optional[str] = None
    if isinstance(first, str) and first:
        try:
            base = validate_repo(first)
        except ProvisionError:
            base = None

    config = config_for(repo)
    arch = architecture_from_config(config) if isinstance(config, dict) else None
    if not arch and base:
        config = config_for(base)
        arch = architecture_from_config(config) if isinstance(config, dict) else None
    params = params_from_metadata(info, repo)
    if params is None and base:
        params = params_from_metadata(info_for(base) or {}, base)
    if params is None:
        raise CatalogError(f"cannot tell how large {repo} is",
                           hint=f"add it with `llmsetup catalog add <id> --gguf-repo {repo} --params <billions>`")
    raw_tags = info.get("tags")
    tags = [t for t in raw_tags if isinstance(t, str)] if isinstance(raw_tags, list) else []
    safe_info = {"tags": tags, "cardData": card}
    entry: Dict[str, Any] = {
        "id": slug_for(repo),
        "name": repo.split("/")[-1],
        "publisher": repo.split("/")[0],
        "params_b": round(float(params), 3),
        "license": _license_of(safe_info),
        "tasks": _tasks_for(repo, tags, bool(arch and arch.get("vision"))),
        "supports_tools": _likely_tools(repo, tags),
        "supports_vision": bool(arch and arch.get("vision") and facts["projector"]),
        "gguf_repo": repo,
        "recommended_quants": [q for q in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0") if q in facts["quants"]]
        or facts["quants"][:4],
        "arch_source": "measured" if arch else "estimated",
        "notes": (f"Added from {repo} with --model hf:{repo}."
                  + ("" if arch else " Architecture is estimated until the GGUF header is read on download.")),
    }
    active = active_params_from_name(repo)
    if active:
        entry["active_params_b"] = active
    if arch:
        entry.update({k: arch[k] for k in ("layers", "hidden_size", "kv_heads", "head_dim", "max_context")})
    return entry
