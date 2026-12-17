"""Bounded planner and local-cache helpers for the interactive model browser."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import List, Optional

from llmsetup.catalog.catalog import Catalog
from llmsetup.planner.plan import build_adaptive_plan
from llmsetup.runtimes.gguf_store import find_local
from llmsetup.types import Candidate, HardwareProfile, ModelSpec, Plan, UseCaseProfile
from llmsetup.util.errors import PlanningError
from llmsetup.util.fs import model_store, safe_subpath

_QUANT_DIR_RE = re.compile(r"(?:UD-)?(?:IQ|TQ|Q)\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4|FP8", re.I)


def recommendations(
    profile: UseCaseProfile,
    hardware: HardwareProfile,
    catalog: Catalog,
    runtime: Optional[str] = None,
) -> List[Candidate]:
    """Return ranked feasible auto-recommendations, once per catalog model."""
    try:
        plan = build_adaptive_plan(profile, hardware, catalog, runtime=runtime)
    except PlanningError:
        return []

    candidates = []
    seen = set()
    for candidate in plan.candidates:
        if candidate.model.id not in seen:
            candidates.append(candidate)
            seen.add(candidate.model.id)
    return candidates


def preview_model(
    spec: ModelSpec,
    profile: UseCaseProfile,
    hardware: HardwareProfile,
    catalog: Catalog,
    runtime: Optional[str] = None,
) -> Plan:
    """Plan this exact model using the same context/runtime fitting as setup."""
    # Arrow keys need only the highlighted fit. Computing all recovery candidates
    # for every move makes browsing large catalogs quadratic.
    return build_adaptive_plan(
        replace(profile, requested_model=spec.id), hardware, catalog.restrict_to(spec.id),
        runtime=runtime,
    )


def cached_quants(spec: ModelSpec) -> List[str]:
    """List recommended and other complete GGUF quants in the model's shared store."""
    try:
        model_dir = safe_subpath(model_store(), spec.publisher, spec.id)
        if model_dir.is_symlink() or not model_dir.is_dir():
            return []
        quants = {entry.name for entry in model_dir.iterdir()
                  if not entry.is_symlink() and entry.is_dir()
                  and (entry.name in spec.recommended_quants or _QUANT_DIR_RE.fullmatch(entry.name))}
    except (OSError, ValueError):
        return []

    ordered = [q for q in spec.recommended_quants if q in quants]
    ordered.extend(sorted(quants.difference(ordered)))
    found = []
    for quant in ordered:
        try:
            if find_local(spec, quant) is not None:
                found.append(quant)
        except (OSError, ValueError):
            continue
    return found
