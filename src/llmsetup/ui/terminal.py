"""Full-screen keyboard interface. Leave raw mode before running a normal CLI action."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress
from threading import Thread
from typing import Any, Callable, Dict, List, Optional

from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style

from llmsetup.catalog import hub
from llmsetup.catalog.catalog import load_catalog
from llmsetup.hardware import detect_hardware
from llmsetup.types import ModelSpec
from llmsetup.ui.screen import MIN_HEIGHT, MIN_WIDTH, STYLES, render
from llmsetup.ui.workbench import SETTINGS, TASKS, Action, Fit, Workbench
from llmsetup.util.errors import LlmsetupError
from llmsetup.util.log import write_console

MODELS, HUB, SETTINGS_TAB, ACTIONS = "Models", "Hugging Face", "Settings", "Actions"


class Browser:
    def __init__(self, query: str, task: str, offline: bool):
        if task not in TASKS:
            raise LlmsetupError(f"unknown task {task!r}", hint="choose from: " + ", ".join(TASKS))
        self.task = task
        self.tabs = [MODELS, SETTINGS_TAB, ACTIONS] if offline else [MODELS, HUB, SETTINGS_TAB, ACTIONS]
        self.tab = MODELS
        self.query = query[:256]
        self.action_query = ""
        self.cursor = len(self.query)
        self.position = dict.fromkeys(self.tabs, 0)
        self.page = 1
        self.models: List[ModelSpec] = []
        self.actions: List[Action] = []
        self.hits: List[Dict[str, Any]] = []
        self.submitted = ""
        self.review: Optional[Fit] = None
        self.pending: Optional[Action] = None
        self.help = False
        self.print_only = False
        self.message = ""
        self.scroll = 0
        self.busy = ""
        self.job: Optional[Thread] = None
        self.work: Optional[Workbench] = None
        self.settings: Optional[Dict[str, str]] = None
        self.app: Application[Optional[Action]] = Application(
            layout=Layout(Window(FormattedTextControl(self._screen, focusable=True, show_cursor=False),
                                 wrap_lines=False, always_hide_cursor=True)),
            full_screen=True, key_bindings=self._bindings(),
            style=Style.from_dict(STYLES if "NO_COLOR" not in os.environ else {"caret": "reverse"}),
            include_default_pygments_style=False,
        )
        self.app.ttimeoutlen = 0.08

    def _screen(self):
        size = self.app.output.get_size()
        return render(self, size.columns, size.rows)

    @property
    def text(self) -> str:
        return self.action_query if self.tab == ACTIONS else self.query

    @property
    def index(self) -> int:
        return self.position[self.tab]

    @property
    def count(self) -> int:
        return {MODELS: len(self.models), HUB: len(self.hits),
                SETTINGS_TAB: len(SETTINGS), ACTIONS: len(self.actions)}[self.tab]

    def refresh(self) -> None:
        if self.work:
            self.settings = self.work.settings
        # Never allow a cancelled rescan to restore a stale Start/Stop target.
        self.work = None

        def load() -> Workbench:
            return Workbench(detect_hardware(), load_catalog(), self.task, settings=self.settings)

        def ready(work: Workbench) -> None:
            self.work = work
            self._filter()

        self._start("Reading hardware, engines and local models", load, ready)

    def _start(self, label: str, read: Callable, apply: Callable) -> None:
        """Only explicit Hub requests and hardware scans leave the input loop."""
        loop = asyncio.get_running_loop()

        def finish(value: Any, error: str) -> None:
            if self.job is not worker:
                return
            self.busy = ""
            self.job = None
            self.message = error
            if not error:
                apply(value)
            self.app.invalidate()

        def request() -> None:
            try:
                value, error = read(), ""
            except (LlmsetupError, OSError) as exc:
                value, error = None, str(exc)
            # The user can leave the terminal before a slow network read ends.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(finish, value, error)

        self.message = ""
        self.busy = label
        # asyncio.run waits for its default executor at shutdown. These bounded,
        # read-only probes must not hold the shell hostage after Ctrl+C.
        worker = self.job = Thread(target=request, daemon=True)
        worker.start()

    def _filter(self) -> None:
        if self.work is None:
            return
        self.models = self.work.search(self.query)
        words = self.action_query.casefold().split()
        self.actions = [action for action in self.work.actions if all(
            word in (action.title + " " + action.command).casefold() for word in words)]
        for tab, rows in ((MODELS, self.models), (ACTIONS, self.actions)):
            self.position[tab] = min(self.position[tab], max(0, len(rows) - 1))

    def switch(self, tab: str) -> None:
        self.tab = tab
        self.cursor = len(self.text)
        self.message = ""

    def _edit(self, text: str, cursor: int) -> None:
        if self.tab == SETTINGS_TAB:
            return
        self.cursor = cursor
        if self.tab == ACTIONS:
            self.action_query = text
        else:
            self.query = text
            self.submitted = ""
            self.hits.clear()
            self.position[MODELS] = self.position[HUB] = 0
        self.position[self.tab] = 0
        self._filter()

    def _review(self, fit: Fit) -> None:
        self.review = fit
        self.scroll = 0
        self.pending = self.work.setup(fit) if self.work and fit.candidate else None

    def _hub(self, work: Workbench) -> None:
        if work.cached_only:
            self.message = "Switch Library to All models in Settings before searching online."
        elif not self.query.strip():
            self.message = "Enter a name first, for example: gemma 4b"
        elif self.submitted != self.query or not self.hits:
            def results(hits: List[Dict[str, Any]]) -> None:
                self.submitted = self.query
                self.hits = hits
                self.position[HUB] = 0

            query = self.query
            self._start("Searching Hugging Face for GGUF repositories", lambda: hub.search_gguf(query), results)
        else:
            repo = self.hits[self.index]["repo"]
            self._start(f"Reading {repo}", lambda: hub.preview_repo(repo, work.catalog),
                        lambda pair: self._review(work.fit(pair[1], pair[0])))

    def _select(self, work: Workbench) -> None:
        if self.tab == HUB:
            self._hub(work)
        elif self.tab == MODELS and self.models:
            self._review(work.fit(self.models[self.index]))
        elif self.tab == ACTIONS and self.actions:
            action = self.actions[self.index]
            if action.confirm:
                self.pending = action
                self.scroll = 0
            else:
                self.app.exit(result=action)
        elif self.tab == SETTINGS_TAB:
            self._change(work, 1)

    def _change(self, work: Workbench, step: int) -> None:
        work.change(list(SETTINGS)[self.index], step)
        self.position[MODELS] = 0
        self._filter()

    def _back(self) -> None:
        if self.job:
            self.job = None
            self.busy = ""
        elif self.help:
            self.help = False
        elif self.pending or self.review:
            self.pending = self.review = None
        elif self.tab != MODELS:
            self.switch(MODELS)
        elif self.query:
            self._edit("", 0)
        else:
            self.app.exit()
        self.scroll = 0

    def _key(self, key: str, data: str) -> None:
        self.message = ""
        size = self.app.output.get_size()
        if key in ("c-c", "c-d", "<sigint>"):
            self.app.exit()
        elif size.columns < MIN_WIDTH or size.rows < MIN_HEIGHT:
            return
        elif key == "escape":
            self._back()
        elif self.busy:
            # Let a fast typist get started even on a slow GPU/runtime scan.
            if self.work is None and self.tab == MODELS:
                self._input(key, data)
            return
        elif key == "c-r" and not (self.help or self.pending or self.review):
            self.refresh()
        elif self.work is None:
            self.message = "Ctrl+R to retry the scan or Esc to exit."
        elif key == "f1" or (key == "text" and data == "?"):
            self.help = not self.help
            self.scroll = 0
        elif self.help or self.pending or self.review:
            if key in ("up", "down", "pageup", "pagedown"):
                self.scroll = max(0, self.scroll + {"up": -1, "down": 1, "pageup": -self.page,
                                                     "pagedown": self.page}[key])
            elif not self.help and self.review and key in ("left", "right"):
                quants = self.work.precisions(self.review)
                if len(quants) > 1:
                    choices: List[Optional[str]] = [None, *quants]
                    index = choices.index(self.review.quant) + (1 if key == "right" else -1)
                    self._review(self.work.fit(self.review.model, self.review.overlay, choices[index % len(choices)]))
            elif not self.help and self.pending and (key == "c-y" or (key == "text" and data.lower() == "p")):
                # A Windows console can deliver a single-line paste as typed
                # characters. No printable key may start a modifying operation.
                self.print_only = key == "text"
                self.app.exit(result=self.pending)
            elif not self.help and key == "text" and data.lower() == "n":
                self._back()
        elif key in ("c-i", "s-tab"):
            index = self.tabs.index(self.tab) + (-1 if key == "s-tab" else 1)
            self.switch(self.tabs[index % len(self.tabs)])
        elif key in ("c-k", "c-t"):
            target = ACTIONS if key == "c-k" else SETTINGS_TAB
            self.switch(MODELS if self.tab == target else target)
        elif key == "c-p" and self.tab == MODELS and self.models:
            fit = self.work.fit(self.models[self.index])
            self.work.pinned = None if self.work.pinned is fit else fit
        elif key in ("up", "down", "pageup", "pagedown"):
            step = {"up": -1, "down": 1, "pageup": -self.page, "pagedown": self.page}[key]
            self.position[self.tab] = max(0, min(self.count - 1, self.index + step))
        elif key in ("c-m", "c-j"):
            self._select(self.work)
        elif self.tab == SETTINGS_TAB:
            if key in ("left", "right") or (key == "text" and data == " "):
                self._change(self.work, -1 if key == "left" else 1)
        else:
            self._input(key, data)

    def _input(self, key: str, data: str) -> None:
        text, pos = self.text, self.cursor
        if key in ("home", "c-a"):
            self.cursor = 0
        elif key in ("end", "c-e"):
            self.cursor = len(text)
        elif key in ("left", "right"):
            self.cursor = max(0, min(len(text), pos + (-1 if key == "left" else 1)))
        elif key == "c-u":
            self._edit("", 0)
        elif key == "c-h" and pos:
            self._edit(text[:pos - 1] + text[pos:], pos - 1)
        elif key == "delete":
            self._edit(text[:pos] + text[pos + 1:], pos)
        elif key in ("text", "<bracketed-paste>"):
            # A pasted line break must never accept a model or confirm a command.
            chars = "".join(c for c in data if c.isprintable())[:max(0, 256 - len(text))]
            if chars:
                self._edit(text[:pos] + chars + text[pos:], pos + len(chars))

    def _bindings(self) -> KeyBindings:
        bindings = KeyBindings()

        def handle(event: KeyPressEvent) -> None:
            key = event.key_sequence[-1].key
            self._key(key.value if isinstance(key, Keys) else "text", event.data)

        for key in (Keys.Any, Keys.BracketedPaste, Keys.Escape, Keys.F1, Keys.BackTab, Keys.SIGINT,
                    Keys.Up, Keys.Down, Keys.Left, Keys.Right, Keys.PageUp, Keys.PageDown,
                    Keys.Home, Keys.End, Keys.Delete, Keys.ControlH, Keys.ControlI, Keys.ControlJ,
                    Keys.ControlM, Keys.ControlU, Keys.ControlP, Keys.ControlT, Keys.ControlK,
                    Keys.ControlR, Keys.ControlC, Keys.ControlD, Keys.ControlA, Keys.ControlE, Keys.ControlY):
            bindings.add(key)(handle)
        return bindings


def run(query: str, task: str, execute: Callable[[List[str], Optional[Fit]], int], *, offline: bool) -> int:
    browser = Browser(query, task, offline)
    refresh = True
    while True:
        try:
            action = browser.app.run(pre_run=browser.refresh if refresh else None)
        except EOFError:
            return 0
        if action is None:
            return 0
        if browser.print_only:
            write_console(sys.stdout, action.command + "\n")
            if action.chat_after_start:
                write_console(sys.stdout, "llmsetup chat\n")
            return 0
        write_console(sys.stderr, f"\n  {action.command}\n\n")
        code = execute(action.argv, browser.review)
        if not code and action.chat_after_start:
            code = execute(["chat"], None)
        try:
            input("\nPress Enter to return to llmsetup, or Ctrl+C to exit. ")
        except (EOFError, KeyboardInterrupt):
            return code
        browser.pending = browser.review = None
        browser.scroll = 0
        refresh = action.confirm
        if not code and action.argv[0] in ("setup", "doctor", "start", "restart", "stop"):
            browser.action_query = ""
            browser.position[ACTIONS] = 0
            browser.switch(ACTIONS)
