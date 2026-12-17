"""Terminal layout. Sizes are display cells, not bytes or Unicode code points."""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, List, Tuple

from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.utils import get_cwidth

from llmsetup.types import GIB, Candidate
from llmsetup.ui.workbench import SETTINGS, Fit, Workbench
from llmsetup.version import __version__

if TYPE_CHECKING:
    from llmsetup.ui.terminal import Browser

STYLES = {
    "brand": "bold #67e8f9", "strong": "bold", "muted": "#8c9bb0",
    "good": "#5ed4a0", "warn": "#f5ba6a", "label": "#b4a2ff bold",
    "active": "bg:#63ded9 #101c2b bold", "selected": "bg:#233855 #e1f6ff bold",
    "rule": "#52637b", "caret": "reverse", "key": "bold #79cffc",
}

Row = Tuple[str, str]
MIN_WIDTH, MIN_HEIGHT = 42, 12


def _clean(text: str) -> str:
    # Model and publisher names can come from user overlays and remote metadata.
    return text if text.isprintable() else "".join(c if c.isprintable() else " " for c in text)


def _cell(text: str, width: int) -> str:
    text = _clean(text)
    if get_cwidth(text) > width:
        size = 0
        for i, char in enumerate(text):
            size += get_cwidth(char)
            if size >= width:
                text = text[:i] + "…"
                break
    return text + " " * max(0, width - get_cwidth(text))


def _wrap(text: str, width: int, style: str = "") -> List[Row]:
    return [(style, line) for line in textwrap.wrap(_clean(text), width, break_on_hyphens=False)]


def _placement(best: Candidate) -> str:
    if best.fits_on_gpu:
        return "GPU"
    return f"{best.gpu_fraction:.0%} GPU + CPU" if best.gpu_fraction else "CPU"


def _estimate(best: Candidate) -> str:
    rate = best.score_breakdown.get("est_tokens_per_s")
    speed = f"  ~{rate:.0f} tok/s" if rate else ""
    return f"~{best.estimate.total_gb:.1f} GiB  {_placement(best)}{speed}"


def _details(fit: Fit, work: Workbench, width: int, *, compact: bool) -> List[Row]:
    spec, best = fit.model, fit.candidate
    pin = work.pinned
    rows: List[Row] = ([("strong", f"{spec.name}  /  {spec.id}")] if compact else
                       [("strong", spec.name), ("muted", fit.repo or spec.id)])
    if best and fit.plan:
        context = best.estimate.context_tokens
        rows += [("good", _estimate(best)), ("", f"{fit.plan.runtime}  /  {best.quant}  /  {context:,} ctx")]
        if context < work.profile.context_tokens:
            rows.append(("warn", f"Context reduced from {work.profile.context_tokens:,} to fit"))
    else:
        rows += _wrap(fit.problem, width, "warn")
    if pin is not None and pin is not fit:
        comparison = _estimate(pin.candidate) if pin.candidate else "No fit"
        if compact:
            rows.insert(2, ("label", f"Pin: {pin.model.name}  /  {comparison}"))
        else:
            rows += [("label", "Compare with " + pin.model.name), ("", comparison)]
            if pin.candidate:
                rows.append(("muted", f"{pin.candidate.quant}  /  {pin.candidate.estimate.context_tokens:,} ctx"))
    rows += [("", ""), ("label", "MODEL"), ("", f"{spec.publisher}  /  {spec.params_b:g}B  /  {spec.license}")]
    flags = [name for name, enabled in (("tools", spec.supports_tools), ("vision", spec.supports_vision),
                                       ("JSON", spec.supports_json), ("reasoning", spec.is_reasoning),
                                       ("infill", spec.supports_fim)) if enabled]
    rows += _wrap("  ·  ".join(flags), width, "brand")
    rows += _wrap(", ".join(spec.tasks), width, "muted")
    if spec.tasks and work.profile.primary_task.value not in spec.tasks:
        rows += _wrap(f"Not listed for {work.profile.primary_task.value}. Check the model card.", width, "warn")
    if best:
        rows += [("", ""), ("label", "MEMORY ESTIMATE"),
                 ("", f"Weights  {best.estimate.weights / GIB:.1f} GiB    KV  {best.estimate.kv_cache / GIB:.1f} GiB")]
        if not fit.repo and work.quants(spec):
            rows += _wrap("Cached: " + ", ".join(work.quants(spec)), width, "good")
        for warning in best.warnings:
            rows += _wrap(warning, width, "warn")
    return rows


def _review(browser: Browser, work: Workbench, width: int) -> List[Row]:
    rows: List[Row] = []
    action, fit = browser.pending, browser.review
    if fit:
        rows = [("label", "REVIEW SETUP" if action else "NO COMPATIBLE PLAN"), ("strong", fit.model.name)]
        rows += _wrap(fit.repo or fit.model.id, width, "muted")
        if len(work.precisions(fit)) > 1:
            rows.append(("brand", f"←  Precision: {fit.quant or 'Auto'}  →"))
        if not action or not fit.candidate or not fit.plan:
            return rows + _wrap(fit.problem, width, "warn") + _wrap(
                "Go back and choose another model, or adjust the task and runtime in Settings.", width)
        best = fit.candidate
        rows += [("good", _estimate(best)),
                 ("", f"{fit.plan.runtime}  /  {best.quant}  /  {best.estimate.context_tokens:,} tokens"),
                 ("", f"License: {fit.model.license}   Register apps: {work.settings['Register apps']}")]
        if work.cached_only:
            source = "Only cached model weights will be used."
        elif not fit.repo and best.quant in work.quants(fit.model):
            source = "Main GGUF already cached. Other files may still need downloading."
        else:
            source = f"May download ~{best.estimate.weights / GIB:.1f} GiB of weights plus dependencies."
        rows += _wrap(source + " Setup may install an engine and start a server for verification.", width, "warn")
        if fit.repo:
            rows += _wrap("Saves this Hugging Face repo to your catalog. Check its publisher and license first.", width, "warn")
        if work.profile.needs_embeddings:
            rows += _wrap("RAG also requests a companion embedding model.", width, "warn")
        if best.estimate.context_tokens != work.profile.context_tokens:
            rows += _wrap(f"Context reduced from {work.profile.context_tokens:,} tokens to fit.", width, "warn")
        if fit.model.tasks and work.profile.primary_task.value not in fit.model.tasks:
            rows += _wrap(f"The catalog does not list this model for {work.profile.primary_task.value}.", width, "warn")
        for warning in best.warnings:
            rows += _wrap(warning, width, "warn")
        rows += _wrap(fit.plan.runtime_reason, width, "muted")
    elif action:
        rows = [("label", "REVIEW ACTION"), ("strong", action.title), *_wrap(action.detail, width)]
    if action:
        rows += [("", ""), ("label", "COMMAND"), *_wrap(action.command, width)]
        if action.chat_after_start:
            rows.append(("", "llmsetup chat"))
    return rows


def _help(width: int) -> List[Row]:
    rows: List[Row] = [("label", "KEYBOARD SHORTCUTS")]
    for text in (
        "Type to search by model, publisher, parameter size, task or capability. Try: qwen 8b, coding tools or vision.",
        "Up / Down   Move selection       PgUp / PgDn   Jump a page",
        "Ctrl+U   Clear search            Home / End    Move cursor",
        "Ctrl+P   Pin a model to compare against the next selection; press again on the pin to remove it.",
        "Tab / Shift+Tab   Switch sections. On Hugging Face, Enter sends the query; Enter on a result reads its metadata.",
        "Ctrl+T   Settings. Use Left / Right to change a value. Esc returns to the catalog.",
        "Ctrl+K   Search actions, including hardware, chat, start, logs, app connections and undo.",
        "Ctrl+R   Rescan this machine and the local catalog.",
        "Enter   Review a model. Ctrl+Y runs setup. P prints the command and exits without running it.",
        "Esc   Back or clear search       Ctrl+C   Quit",
    ):
        rows += _wrap(text, width)
    return rows


def _list_row(browser: Browser, work: Workbench, index: int, width: int) -> Row:
    selected = index == browser.index
    marker = "> " if selected else "  "
    tag = ""
    if browser.tab == "Models":
        model = browser.models[index]
        name = model.name
        if work.pinned and model.id == work.pinned.model.id:
            tag = "PIN"
        elif model.id in work.recommended:
            tag = "PICK"
        if work.cached_only or work.cached.get(model.id):
            tag = "LOCAL" if tag != "PIN" else tag
    elif browser.tab == "Settings":
        name = list(SETTINGS)[index]
        tag = "< " + work.settings[name] + " >"
    elif browser.tab == "Actions":
        action = browser.actions[index]
        name = action.title
        tag = "REVIEW" if action.confirm else ""
    else:
        hit = browser.hits[index]
        name, tag = hit["repo"], f"{hit['downloads']:,}"
    if tag:
        name = _cell(name, width - len(tag) - 4) + "  " + tag
    return ("selected" if selected else "", marker + name)


def _side(browser: Browser, work: Workbench, width: int, *, compact: bool) -> List[Row]:
    if browser.tab == "Models" and browser.models:
        return _details(work.fit(browser.models[browser.index]), work, width, compact=compact)
    if browser.tab == "Settings":
        key = list(SETTINGS)[browser.index]
        rows = [("label", key), ("strong", work.settings[key]), ("", "")]
        rows += _wrap(SETTINGS[key][1], width)
        if work.settings["Task"] == "rag" and key in ("Task", "Context"):
            rows += _wrap("RAG targets 32K by default. Choose 16K or more for document retrieval.", width, "warn")
        rows += [("", ""), ("good", f"{len(work.recommended)} ranked picks  /  {len(work.models)} listed"),
                 ("muted", f"Target: {work.profile.context_tokens:,} tokens")]
        return rows
    if browser.tab == "Actions" and browser.actions:
        action = browser.actions[browser.index]
        return [("label", action.title), *_wrap(action.detail, width), ("", ""),
                *_wrap(action.command, width, "brand")]
    if browser.tab == "Hugging Face":
        if browser.hits:
            hit = browser.hits[browser.index]
            return [*_wrap(hit["repo"], width, "strong"),
                    ("good", f"{hit['downloads']:,} downloads  /  {hit['likes']:,} likes"),
                    *_wrap("Enter checks the model's fit. No weights are downloaded during review.", width, "muted")]
        return _wrap("Online search is explicit. Only Enter sends this query to Hugging Face. Try a name or paste a repository URL.", width, "muted")
    return []


def _empty(browser: Browser, work: Workbench) -> str:
    if browser.tab == "Hugging Face":
        if work.cached_only:
            return "Cached GGUFs only. Change Library in Settings to look online."
        return "No GGUF matches. Try fewer words." if browser.submitted else "Press Enter to search GGUF repositories."
    if browser.tab == "Actions":
        return "No matching actions. Ctrl+U clears the filter."
    if not work.models:
        return "No models in this view. Try All models or change Task in Settings."
    return "No matches. Try fewer words or Ctrl+U to clear."


def render(browser: Browser, columns: int, height: int) -> FormattedText:
    if columns < MIN_WIDTH or height < MIN_HEIGHT:
        return FormattedText([("", f"Resize to {MIN_WIDTH}x{MIN_HEIGHT} or larger. Ctrl+C exits.")])
    width = columns - 4
    parts = FormattedText([])
    used = 0

    def line(*fragments: Row) -> None:
        nonlocal used
        used += 1
        parts.append(("", "  "))
        left = width
        for style, text in fragments:
            if left <= 0:
                break
            cell = _clean(text)
            if get_cwidth(cell) > left:
                cell = _cell(cell, left)
            parts.append((f"class:{style}" if style else "", cell))
            left -= get_cwidth(cell)
        parts.append(("", "\n"))

    work = browser.work
    title = f"llmsetup  {__version__}"
    line(("brand", title), ("muted", "   /   " + work.status if work else "   /   Local model setup"))
    if browser.busy or not work:
        line(("rule", "─" * width))
        line(("warn" if browser.message else "strong", browser.message or browser.busy or "Scan cancelled"))
        if browser.busy and not work and browser.tab == "Models":
            line(("brand", "Search  > "), ("", browser.query or "Start typing while detection runs…"))
        line(("muted", "Esc cancel  ·  Ctrl+C quit" if browser.busy else "Ctrl+R retry  ·  Ctrl+C quit"))
        return parts
    hw = work.hardware
    gpu = f"{hw.gpus[0].name} / {hw.vram_gb:.1f} GiB" if hw.gpus else "CPU only"
    engines = ", ".join(k for k, installed in hw.runtime_availability.items() if installed)
    if height >= 16:
        info = [gpu, f"{hw.ram_gb:.1f} GiB RAM", engines or "No engine detected"]
        if hw.disk_free_bytes:
            info.append(f"{hw.disk_free_bytes / GIB:.0f} GiB free")
        if hw.gpus and get_cwidth("  ·  ".join(info)) > width:
            info[0] = f"{hw.accelerator.value.upper()} / {hw.vram_gb:.1f} GiB"
        if get_cwidth("  ·  ".join(info)) > width and hw.disk_free_bytes:
            info.pop()
        line(("muted", "  ·  ".join(info)))
    if height >= 20:
        line()
    tabs = [("active" if tab == browser.tab else "muted",
             (f"[{tab}]" if tab == browser.tab else f" {tab} ") + " ") for tab in browser.tabs]
    if width < 50:
        tabs = [(style, name.replace("Hugging Face", "Hub")) for style, name in tabs]
    line(*tabs)
    line(("rule", "─" * width))
    modal = browser.help or browser.pending or browser.review
    if modal:
        content = _help(width) if browser.help else _review(browser, work, width)
        browser.page = max(1, height - used - 2)
        limit = max(0, len(content) - browser.page)
        browser.scroll = min(browser.scroll, limit)
        for row in content[browser.scroll:browser.scroll + browser.page]:
            line(row)
        hint = "Esc back" if browser.help or not browser.pending else "Ctrl+Y confirm   P print   Esc back"
        if limit:
            hint += "   ↑↓ scroll"
    else:
        if browser.tab == "Settings":
            line(("strong", "Tune this session"), ("muted", "    Changes apply immediately"))
        else:
            text, pos = browser.text, browser.cursor
            start = max(0, pos - width + 14)
            while get_cwidth(text[start:pos]) > width - 12:
                start += 1
            line(("brand", "Search  > "), ("", text[start:pos]), ("caret", text[pos:pos + 1] or " "),
                 ("", text[pos + 1:]) if text else ("muted", {
                     "Models": "Type a name, size or skill · qwen 8b, coding, tools…",
                     "Actions": "Type an action or app name…",
                     "Hugging Face": "Search GGUF repos or paste a Hub URL…",
                 }[browser.tab]))
        summary = f"{browser.index + 1 if browser.count else 0}/{browser.count}"
        if browser.tab == "Models":
            summary += f"   {work.settings['Library']}  ·  {work.settings['Task']}  ·  {work.profile.context_tokens:,} ctx  ·  {work.profile.priority.value}"
        elif browser.tab == "Hugging Face":
            summary += "   Hugging Face  /  downloads"
        else:
            summary += f"   {work.status}" if browser.tab == "Actions" else "   ← → change value"
        line(("label", summary))
        body = height - used - 2
        wide = width >= 86
        left = width // 2 if wide else width
        right = width - left - 5 if wide else width
        details = _side(browser, work, right, compact=not wide)
        below = 0 if wide or not details else min(
            body - 1, max(2, body // 3, min(body - browser.count, len(details) + 1)))
        browser.page = max(1, body - below)
        offset = max(0, min(browser.index - browser.page // 2, browser.count - browser.page))
        empty = _wrap(_empty(browser, work), left, "warn") if not browser.count else []
        for i in range(browser.page):
            style, value = _list_row(browser, work, offset + i, left) if offset + i < browser.count else (
                empty[i] if i < len(empty) else ("", ""))
            if wide:
                line((style, _cell(value, left)), ("rule", "  │  "), details[i] if i < len(details) else ("", ""))
            else:
                line((style, _cell(value, left)))
        if below:
            line(("rule", "─" * width))
            for row in details[:below - 1]:
                line(row)
        verb = {"Models": "review", "Hugging Face": "review" if browser.hits else "search",
                "Settings": "change", "Actions": "select"}[browser.tab]
        hint = f"↑↓ move   Enter {verb}   Tab switch   ? help   Esc back"
        if width >= 70:
            hint = f"↑↓ move   Enter {verb}   Tab switch   ^K actions   ? help   Esc back"
            if browser.tab == "Models":
                hint = f"↑↓ move   Enter {verb}   Tab switch   ^P pin   ^K actions   ? help   Esc"
        if width >= 85:
            hint = hint.replace("^K actions", "^T settings   ^K actions")
        if width < 55:
            hint = f"Enter {verb}  Tab switch  ? help  Esc"
    for _ in range(height - used - 2):
        line()
    line(("warn", browser.message) if browser.message else ("rule", "─" * width))
    line(("key", hint))
    parts.pop()
    return parts
