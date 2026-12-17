"""Local browser state. Planning a selection never provisions or saves a model."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from llmsetup import server
from llmsetup.catalog.catalog import Catalog
from llmsetup.catalog.search import search_models
from llmsetup.interview.questions import TASK_OPTIONS, infer_flags
from llmsetup.interview.wizard import profile_from_answers
from llmsetup.launch import load_launch
from llmsetup.planner.browser import cached_quants, preview_model, recommendations
from llmsetup.types import Candidate, HardwareProfile, ModelSpec, Plan, Priority, UseCaseProfile
from llmsetup.util.errors import LlmsetupError, PlanningError
from llmsetup.util.fs import app_dir, read_json
from llmsetup.util.proc import format_command


@dataclass
class Action:
    title: str
    detail: str
    argv: List[str]
    confirm: bool = False
    chat_after_start: bool = False

    @property
    def command(self) -> str:
        if os.name != "nt":
            return format_command(["llmsetup", *self.argv])
        # The printed command is for PowerShell, not CreateProcess. In particular
        # list2cmdline leaves &, $ and a literal apostrophe unquoted.
        def quote(arg: str) -> str:
            if re.fullmatch(r"[\w./:=@-]+", arg):
                return arg
            return "'" + re.sub(r"['\u2018\u2019\u201a\u201b]", lambda m: m[0] * 2, arg) + "'"

        return " ".join(quote(arg) for arg in ["llmsetup", *self.argv])


@dataclass
class Fit:
    model: ModelSpec
    plan: Optional[Plan] = None
    problem: str = ""
    overlay: Optional[Catalog] = None
    quant: Optional[str] = None

    @property
    def repo(self) -> Optional[str]:
        return self.model.gguf_repo if self.overlay is not None else None

    @property
    def candidate(self) -> Optional[Candidate]:
        return self.plan.best if self.plan else None


TASKS = [option.value for option in TASK_OPTIONS]
# The first value in each row is the initial selection.
SETTINGS = {
    "Task": (TASKS, "Rank by what you need. Agent requires tools, vision requires images, and RAG adds an embedding model."),
    "Context": (["Auto", "4K", "8K", "16K", "32K", "64K", "128K"],
                "Longer conversations need more memory. Auto sizes the target for your task. The planner can shorten it to fit."),
    "Priority": (["balanced", "speed", "quality"], "Favor a faster reply or a more capable model when ranking candidates."),
    "Library": (["All models", "Recommended", "Cached GGUFs"],
                "Cached GGUFs uses only weights in llmsetup's shared store. An inference engine may still need installing."),
    "Runtime": (["Auto", "llamacpp", "ollama", "lmstudio", "mlx", "vllm"],
                "Auto prefers an installed engine. Recovery may switch engines if the preferred one fails."),
    "Register apps": (["Off", "On"], "Allow setup to register a verified model with detected apps. Off keeps those apps unchanged."),
}


class Workbench:
    def __init__(self, hardware: HardwareProfile, catalog: Catalog, task: str = "chat",
                 *, settings: Optional[Dict[str, str]] = None):
        self.hardware = hardware
        self.catalog = catalog
        self.settings = dict(settings) if settings else {
            key: task if key == "Task" else values[0] for key, (values, _) in SETTINGS.items()
        }
        self.cached: Dict[str, List[str]] = {}
        self.fits: Dict[str, Fit] = {}
        self.pinned: Optional[Fit] = None
        self.profile: UseCaseProfile
        self.refresh_models()
        self.status, self.actions = _actions()

    @property
    def cached_only(self) -> bool:
        return self.settings["Library"] == "Cached GGUFs"

    @property
    def runtime(self) -> Optional[str]:
        name = self.settings["Runtime"]
        return None if name == "Auto" else name

    def change(self, key: str, step: int) -> None:
        values = SETTINGS[key][0]
        if key == "Context" and self.settings["Task"] == "rag":
            values = [value for value in values if value not in ("4K", "8K")]
        self.settings[key] = values[(values.index(self.settings[key]) + step) % len(values)]
        if self.settings["Task"] == "rag" and self.settings["Context"] in ("4K", "8K"):
            self.settings["Context"] = "Auto"
        if key != "Register apps":
            self.refresh_models()

    def refresh_models(self) -> None:
        answers: Dict[str, Any] = {"tasks": [self.settings["Task"]], "priority": self.settings["Priority"]}
        context = self.settings["Context"]
        if context != "Auto":
            answers["context_tokens"] = int(context[:-1]) * 1024
        self.profile = profile_from_answers(infer_flags(answers))
        self.fits.clear()
        self.pinned = None
        ranked = recommendations(self.profile, self.hardware, self.catalog, self.runtime)
        self.recommended = {c.model.id for c in ranked}
        models = [c.model for c in ranked]
        if self.settings["Library"] != "Recommended":
            models.extend(m for m in self.catalog.chat_models() if m.id not in self.recommended)
        if self.cached_only:
            models = [m for m in models if self.quants(m)]
        self.models = models

    def search(self, query: str) -> List[ModelSpec]:
        return search_models(self.models, query)

    def quants(self, spec: ModelSpec) -> List[str]:
        if spec.id not in self.cached:
            self.cached[spec.id] = cached_quants(spec)
        return self.cached[spec.id]

    def fit(self, spec: ModelSpec, overlay: Optional[Catalog] = None,
            quant: Optional[str] = None) -> Fit:
        automatic = overlay is None and quant is None
        if automatic and spec.id in self.fits:
            return self.fits[spec.id]
        catalog = overlay or self.catalog
        fit = Fit(spec, overlay=overlay, quant=quant)
        runtime = self.runtime
        try:
            if self.cached_only:
                if runtime not in (None, "llamacpp", "ollama"):
                    raise PlanningError("Cached GGUFs require llama.cpp or Ollama. Change Runtime in Settings.")
                runtime = runtime or ("ollama" if self.hardware.runtime_availability.get("ollama") else "llamacpp")
            if quant or self.cached_only:
                spec = replace(spec, recommended_quants=[quant] if quant else self.quants(spec))
                catalog = Catalog([spec], catalog.quant_bpw, extras=catalog.extras)
            fit.plan = preview_model(spec, self.profile, self.hardware, catalog, runtime)
        except PlanningError as exc:
            fit.problem = str(exc)
        if automatic:
            self.fits[spec.id] = fit
        return fit

    def precisions(self, fit: Fit) -> List[str]:
        if not fit.model.gguf_repo or (fit.plan and fit.plan.runtime not in ("llamacpp", "ollama", "lmstudio")):
            return []
        return self.quants(fit.model) if self.cached_only else fit.model.recommended_quants

    def setup(self, fit: Fit) -> Action:
        if not fit.plan or not fit.candidate:
            raise PlanningError(fit.problem or "No plan available for this model.")
        model = f"hf:{fit.repo}" if fit.repo else fit.model.id
        argv = ["setup", f"--model={model}", "--task", self.profile.primary_task.value, "--yes"]
        if self.profile.priority != Priority.BALANCED:
            argv.extend(["--priority", self.profile.priority.value])
        if self.settings["Context"] != "Auto":
            argv.extend(["--context", str(self.profile.context_tokens)])
        if fit.repo:
            if not fit.model.gguf_revision:
                raise PlanningError("Hugging Face did not supply an immutable revision")
            argv.extend(["--revision", fit.model.gguf_revision])
            base = fit.overlay.extras.get(fit.model.id, {}).get("base_revision") if fit.overlay else None
            if base:
                argv.extend(["--base-revision", base])
        else:
            # Don't replace the catalog we just showed between review and setup.
            argv.append("--offline")
        if self.cached_only:
            argv.extend(["--cached-only", "--runtime", fit.plan.runtime, "--quant", fit.candidate.quant])
        else:
            if fit.quant:
                argv.extend(["--quant", fit.quant])
            if self.runtime:
                argv.extend(["--runtime", self.runtime])
        if self.settings["Register apps"] == "Off":
            argv.append("--no-register")
        return Action("Set up and verify", "", argv, confirm=True)


def _actions() -> Tuple[str, List[Action]]:
    """Show the launch record and live managed process, not a stale PID or a dry run."""
    from llmsetup.connect import HARNESSES, describe, supported

    home = app_dir()
    path = home / "last-setup.json"
    saved = read_json(path)
    launch: Dict[str, Any] = {}
    if isinstance(saved, dict) and saved.get("succeeded"):
        try:
            launch = load_launch(saved, path)
        except LlmsetupError:
            pass  # Doctor can refresh a legacy setup without a launch record.
    state = server.read_state()
    running = state if state and server.server_running(state) else None
    status = "No verified setup"
    actions = []
    if running:
        status = f"Running: {running.get('model') or 'managed server'}"
    elif launch:
        status = f"Verified: {launch.get('served_model') or launch.get('model_id')}"
    if launch and not running and not launch.get("shared_daemon"):
        actions.extend([
            Action("Start and chat", "Start the verified model in the background, then open chat. The server stays up when chat ends.",
                   ["start", "--detach"], True, chat_after_start=True),
            Action("Start server", "Run the last verified setup in the background.", ["start", "--detach"], True),
        ])
    if running or launch:
        actions.append(Action("Chat", "Talk to the running server or shared daemon. /exit returns here.", ["chat"]))
    if running:
        actions.extend([
            Action("Server status", "Test whether the managed server is answering.", ["status"]),
            Action("Stop server", "Stop the server llmsetup started in the background.", ["stop"], True),
        ])
        if launch and not launch.get("shared_daemon"):
            actions.append(Action("Restart server", "Stop the running server and start the last verified setup.", ["restart"], True))
    if (home / "last-report.md").is_file():
        actions.append(Action("Last report", "Read checks, tuning decisions and recovery history.", ["report"]))
    if server.log_path().is_file():
        actions.append(Action("Server log", "Show the last 50 lines of the managed server log.", ["logs"]))
    if saved:
        actions.append(Action("Repair last setup", "Re-test and repair the saved model. May install an engine, download weights and register apps.", ["doctor"], True))
    actions.extend([
        Action("Hardware details", "Inspect detected RAM, GPU, free disk and warnings.", ["detect"]),
        Action("Installed engines", "Show the installed versions and how to add missing engines.", ["runtimes"]),
        Action("Change history", "See which files and apps each run changed.", ["changes"]),
        Action("Preview undo", "See which changes can be safely reversed without touching them.", ["undo", "--dry-run"]),
        Action("Undo last change set", "Reverse the newest recorded run. Keep files edited since then.", ["undo"], True),
    ])
    if running or launch:
        for name in supported():
            writes = name in HARNESSES and name != "claude_code"
            actions.append(Action("Connect " + name.replace("_", "-"), describe(name), ["connect", name], writes))
    return status, actions
