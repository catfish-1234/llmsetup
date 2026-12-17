"""Explore without side effects; hand only the reviewed model to the real setup path."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from threading import Event

import pytest
from conftest import make_hardware
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth

from llmsetup import cli
from llmsetup.catalog import hub
from llmsetup.catalog.catalog import Catalog
from llmsetup.ui.screen import render
from llmsetup.ui.terminal import Browser
from llmsetup.ui.workbench import Action, Workbench
from llmsetup.util.fs import app_dir, write_json


@pytest.fixture
def hardware():
    return replace(make_hardware(), runtime_availability={"llamacpp": True})


@pytest.fixture
def browser(catalog, hardware):
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        screen = Browser("", "chat", offline=False)
        screen.work = Workbench(hardware, catalog)
        screen._filter()
        yield screen, pipe


def visible(screen, width=110, height=30):
    return "".join(text for _, text in render(screen, width, height))


def test_catalog_search_is_read_only_and_pipes_do_not_open_the_screen(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("local search must not probe hardware or fetch the catalog")

    monkeypatch.setattr(cli, "detect_hardware", unexpected)
    monkeypatch.setattr("llmsetup.catalog.autoupdate.fetch_catalog", unexpected)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert cli.main([]) == 2
    assert "usage: llmsetup" in capsys.readouterr().out
    assert cli.main(["tui"]) == 1
    assert "interactive terminal" in capsys.readouterr().err
    assert cli.main(["search", "qwen", "3", "8b", "--json", "--limit", "1"]) == 0
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == ["qwen3-8b"]
    for args in (["zzz-no-such-model"], ["--cached-only"]):
        assert cli.main(["search", *args, "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == []
    assert not app_dir().exists()


def test_enter_reviews_without_installing_and_repeated_enter_or_paste_cannot_confirm(browser):
    screen, pipe = browser
    pipe.send_text("qwen 3 8b\r\ryes\x1b[200~y\r\x1b[201~\x03")
    assert screen.app.run() is None
    assert screen.review.model.id == "qwen3-8b"
    assert not app_dir().exists()


def test_keyboard_changes_task_and_quant_before_confirming_exact_model(browser, monkeypatch, hardware, capsys):
    screen, pipe = browser
    # Ctrl+T, right (chat -> coding), Ctrl+T, query, review, right, confirm.
    pipe.send_text("\x14\x1b[C\x14qwen3-8b\r\x1b[C\x19")
    action = screen.app.run()
    assert action.confirm
    args = cli.build_parser().parse_args(action.argv)
    assert args.model == "qwen3-8b" and args.tasks == ["coding"]
    assert args.quant == screen.review.model.recommended_quants[0]
    assert args.offline_only and args.no_register and args.yes
    assert not app_dir().exists()
    monkeypatch.setattr(cli, "detect_hardware", lambda **_: hardware)
    assert cli.main([*action.argv, "--dry-run", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["config"]["model_id"] == args.model
    assert result["config"]["quant"] == args.quant
    assert result["profile"]["context_tokens"] == screen.review.candidate.estimate.context_tokens
    assert not result["checks"]


def test_search_pin_back_and_resize_keep_the_same_selection(browser):
    screen, _ = browser
    screen._key("text", "qwen")
    screen._key("c-p", "")
    pin = screen.work.pinned.model
    screen._key("down", "")
    other = screen.models[screen.index]
    assert other != pin
    assert "Compare with " + pin.name in visible(screen, 140)
    assert "Pin: " + pin.name in visible(screen, 80, 24)
    screen._key("c-m", "")
    assert other.id in visible(screen)
    screen._key("escape", "")
    assert screen.models[screen.index] == other
    for width, height in ((44, 12), (80, 24), (115, 34)):
        rows = visible(screen, width, height).splitlines()
        assert len(rows) <= height and all(get_cwidth(line) <= width for line in rows)
        assert any(other.name in line for line in rows)
    screen._key("c-u", "")
    screen._key("text", "nonexistent-zzzz")
    screen._key("c-m", "")
    assert "No matches" in visible(screen) and screen.pending is None


def test_hub_needs_an_explicit_search_and_offline_mode_never_offers_it(browser, monkeypatch):
    screen, _ = browser
    sent = []
    monkeypatch.setattr("llmsetup.catalog.hub.search_gguf", lambda text: sent.append(text) or [
        {"repo": "org/Qwen-3B-GGUF", "downloads": 3, "likes": 1}])
    monkeypatch.setattr(screen, "_start", lambda _label, read, apply: apply(read()))
    screen._key("text", "qwen")
    screen._key("c-i", "")
    assert "Hugging Face" in visible(screen) and not sent
    screen._key("c-m", "")
    assert sent == ["qwen"] and "org/Qwen-3B-GGUF" in visible(screen)
    screen._key("text", " 8b")
    assert not screen.hits and "org/Qwen-3B-GGUF" not in visible(screen)
    assert sent == ["qwen"]
    offline = Browser("qwen", "chat", offline=True)
    offline.work = screen.work
    offline._key("c-i", "")
    assert offline.tab == "Settings"
    assert not app_dir().exists()


def test_unsupported_model_cannot_be_confirmed_and_untrusted_titles_are_inert(browser, hardware):
    screen, _ = browser
    original = screen.work.catalog.require("qwen3-8b")
    model = replace(original, name="Unsafe\x1b[2J\nTitle", supports_vision=False)
    screen.work = Workbench(hardware, Catalog([model], {}), "vision")
    screen._filter()
    screen._key("c-m", "")
    screen._key("text", "y")
    text = visible(screen)
    assert screen.pending is None and "NO COMPATIBLE PLAN" in text
    assert "\x1b" not in text and "\nTitle" not in text


def test_cached_mode_only_offers_retained_quants_and_keeps_setup_restricted(catalog, hardware, monkeypatch):
    spec = catalog.require("qwen3-8b")
    retained = spec.recommended_quants[-1]
    monkeypatch.setattr("llmsetup.ui.workbench.cached_quants", lambda item: [retained] if item.id == spec.id else [])
    work = Workbench(hardware, catalog)
    work.change("Library", -1)
    assert work.models == [spec]
    fit = work.fit(spec)
    assert fit.candidate.quant == retained
    args = cli.build_parser().parse_args(work.setup(fit).argv)
    assert args.cached_only and args.quant == retained and args.runtime == "llamacpp"


def test_confirmation_uses_the_previewed_revision_not_later_catalog_layers(hardware, catalog, monkeypatch, capsys):
    repo = "org/Reviewed-3B-GGUF"
    sha = "a" * 40
    base_sha = "c" * 40
    monkeypatch.setattr(cli, "detect_hardware", lambda **_: hardware)
    monkeypatch.setattr(hub, "saved_revision", lambda name: sha if name == repo else base_sha)

    def fetch(url):
        if url.endswith(f"/api/models/{repo}/revision/{sha}"):
            return {"sha": sha, "siblings": [{"rfilename": "reviewed-3b-Q4_K_M.gguf"}],
                    "cardData": {"base_model": "org/Original"}}
        if url.endswith(f"/{repo}/resolve/{sha}/config.json"):
            return None
        if url.endswith(f"/api/models/org/Original/revision/{base_sha}"):
            return {"sha": base_sha}
        if url.endswith(f"/org/Original/resolve/{base_sha}/config.json"):
            return {"num_hidden_layers": 24, "hidden_size": 2048, "num_attention_heads": 32}
        pytest.fail(f"unexpected metadata lookup: {url}")

    monkeypatch.setattr(hub, "_get_json", fetch)
    overlay, model = hub.preview_repo(repo, catalog)
    work = Workbench(hardware, catalog)
    review = work.fit(model, overlay)
    action = work.setup(review)
    assert not app_dir().exists()
    path = app_dir() / "override.json"
    write_json(path, {"models": [{"id": model.id, "gguf_revision": "b" * 40,
                                  "hf_repo": "other/repo", "recommended_quants": ["Q8_0"]}]})
    monkeypatch.setenv("LLMSETUP_CATALOG", str(path))
    assert cli._execute([*action.argv, "--dry-run", "--json"], review) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"]["gguf_revision"] == sha
    assert payload["model"]["hf_repo"] is None
    assert payload["config"]["quant"] == "Q4_K_M"
    assert (app_dir() / "catalog.d" / "hub.yaml").is_file()
    # Exported argv must neither follow HEAD nor inherit the later override.
    assert sha in action.command and base_sha in action.command
    monkeypatch.setattr(hub, "saved_revision", lambda _: "d" * 40)
    assert cli.main([*action.argv, "--dry-run", "--json"]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["model"] == payload["model"]


def test_exported_command_preserves_shell_metacharacters():
    import os
    import shlex

    model = "--model=O\u2019Reilly's & $HOME"
    action = Action("Set up", "", ["setup", model])
    if os.name == "nt":
        assert action.command == "llmsetup setup '--model=O\u2019\u2019Reilly''s & $HOME'"
    else:
        assert shlex.split(action.command) == ["llmsetup", "setup", model]


def test_pinned_commands_refuse_offline_lookups_and_mutable_refs(monkeypatch, capsys):
    monkeypatch.setattr(hub, "_get_json", lambda *_: pytest.fail("unexpected request"))
    for flags in (["--revision", "main"], ["--offline", "--revision", "a" * 40], ["--offline"]):
        assert cli.main(["setup", "--model=hf:org/Review-GGUF", *flags, "--yes"]) == 1
        assert "Traceback" not in capsys.readouterr().err
    assert not app_dir().exists()


def test_cancelling_a_slow_read_does_not_restore_stale_results(browser):
    screen, _ = browser
    release = Event()
    received = []

    async def cancel():
        screen._start("Looking up model", release.wait, received.append)
        worker = screen.job
        screen._back()
        assert not screen.busy and worker.daemon
        release.set()
        worker.join(timeout=2)
        await asyncio.sleep(0)
        assert not received

    asyncio.run(cancel())


def test_rag_settings_and_command_show_the_same_context(catalog, hardware):
    work = Workbench(hardware, catalog, "rag")
    work.change("Context", 1)
    selected = work.settings["Context"]
    fit = work.fit(catalog.require("qwen3-8b"))
    args = cli.build_parser().parse_args(work.setup(fit).argv)
    assert int(selected[:-1]) * 1024 == work.profile.context_tokens == args.context_tokens


def test_no_restart_into_a_shared_daemon(catalog, hardware, monkeypatch):
    record = {"command": ["ollama", "run", "model"], "model_id": "model", "shared_daemon": True}
    write_json(app_dir() / "last-setup.json", {"succeeded": True, "launch": record})
    monkeypatch.setattr("llmsetup.server.read_state", lambda: {"model": "prior-server"})
    monkeypatch.setattr("llmsetup.server.server_running", lambda _: True)
    work = Workbench(hardware, catalog)
    assert "prior-server" in work.status
    assert any(a.argv == ["stop"] and a.confirm for a in work.actions)
    assert not any(a.argv[0] == "restart" for a in work.actions)


def test_verified_setup_survives_dry_run_and_offers_start_and_chat(hardware, catalog, monkeypatch, capsys):
    launch = {"command": ["llama-server", "-m", "verified.gguf"], "model_id": "previous",
              "shared_daemon": False, "base_url": "http://127.0.0.1:8888", "runtime": "llamacpp"}
    write_json(app_dir() / "last-setup.json", {"succeeded": True, "launch": launch})
    monkeypatch.setattr(cli, "detect_hardware", lambda **_: hardware)
    assert cli.main(["setup", "--yes", "--model=qwen3-8b", "--offline", "--dry-run"]) == 0
    capsys.readouterr()
    assert cli.main(["start", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == launch
    work = Workbench(hardware, catalog)
    assert "previous" in work.status
    action = next(a for a in work.actions if a.chat_after_start)
    assert action.confirm and action.argv == ["start", "--detach"]
    assert any(a.confirm and a.argv == ["connect", "opencode"] for a in work.actions)
    assert "Qwen3 8B" in (app_dir() / "last-report.md").read_text(encoding="utf-8")
