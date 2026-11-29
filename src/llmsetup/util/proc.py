"""Subprocess helpers.

Everything that shells out goes through :func:`run`, which never raises on a
non-zero exit. Detection code is expected to probe for tools that may not exist,
so "the command failed" is normal control flow here, not an error.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Sequence

from llmsetup.util.errors import ProvisionError


def format_command(cmd: Sequence[str]) -> str:
    """Quote a rerun command for the current platform's command shell."""
    if os.name == "nt":
        return subprocess.list2cmdline(list(cmd))
    return " ".join(shlex.quote(part) for part in cmd)


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def output(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()

    def failure(self, cmd: Sequence[str]) -> str:
        reason = "command timed out" if self.timed_out else f"command exited with code {self.returncode}"
        return f"{reason}: {self.output[-2000:]}\nRerun: {format_command(cmd)}"


def which(name: str) -> Optional[str]:
    """Absolute path to an executable, or None."""
    return shutil.which(name)


def have(name: str) -> bool:
    return which(name) is not None


def run(
    cmd: Sequence[str],
    timeout: float = 30.0,
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
    stdin: Optional[str] = None,
) -> CommandResult:
    """Run a command to completion. Missing binaries return rc=127, not an exception."""
    merged = None
    if env:
        merged = {**os.environ, **env}
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            # Subprocess output is not locale text: tools like ollama emit
            # UTF-8 regardless of the Windows code page, and decoding as
            # cp1252 raises UnicodeDecodeError inside the reader thread.
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=cwd,
            env=merged,
            input=stdin,
        )
        return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            -1,
            _decode(exc.stdout),
            _decode(exc.stderr) or f"timed out after {timeout}s",
            timed_out=True,
        )
    except FileNotFoundError:
        return CommandResult(127, "", f"{cmd[0]}: not found")
    except PermissionError as exc:
        return CommandResult(126, "", str(exc))
    except OSError as exc:
        return CommandResult(126, "", str(exc))


def spawn(
    cmd: Sequence[str],
    log_path: Optional[str] = None,
    env: Optional[dict] = None,
    cwd: Optional[str] = None,
) -> subprocess.Popen:
    """Start a long-lived background process (an inference server).

    Output is redirected to ``log_path`` when given, because the repair layer
    reads server logs to diagnose failures that the HTTP API cannot surface.
    """
    merged = {**os.environ, **(env or {})}
    try:
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)) or ".", exist_ok=True)
            # Popen duplicates the descriptor; only the child needs it after launch.
            with open(log_path, "ab", buffering=0) as handle:
                return subprocess.Popen(list(cmd), stdout=handle, stderr=handle, env=merged, cwd=cwd)
        return subprocess.Popen(
            list(cmd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=merged, cwd=cwd
        )
    except OSError as exc:
        raise ProvisionError(f"could not start {cmd[0]}: {exc}",
                             hint=f"Rerun: {format_command(cmd)}") from None


_TERMINAL_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# "version: 4743 (d07c6213)", "client version is 0.32.1", "version 1.2"
_NAMED_VERSION = re.compile(r"\bversion\b[\s:=]*(?:is\s+)?v?\d", re.IGNORECASE)
_DOTTED_NUMBER = re.compile(r"\d+\.\d+")


def version_line(text: str) -> str:
    """The line of an engine's version output that names its version.

    The version is often not the first line: a CUDA build of llama.cpp lists
    its GPUs first ("compute capability 8.6"), `ollama --version` warns that no
    server is running before "client version is 0.32.1", and `lms version`
    draws a coloured banner and gives only a commit. Prefer a line where the
    word "version" is followed by a number, then a bare dotted number (vLLM
    prints just "0.6.3"), then a commit, then the first line.
    """
    lines = [_TERMINAL_ESCAPE.sub("", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    def find(test) -> Optional[str]:
        return next((line for line in lines if test(line)), None)

    line = (find(_NAMED_VERSION.search)
            or find(_DOTTED_NUMBER.search)
            or find(lambda row: "commit" in row.lower())
            or (lines[0] if lines else ""))
    return re.sub(r"^(?:warning|info)\s*:\s*", "", line, flags=re.IGNORECASE)


def _decode(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def parse_csv_table(text: str) -> List[List[str]]:
    """Parse `nvidia-smi --format=csv,noheader` style output."""
    rows = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        rows.append([cell.strip() for cell in line.split(",")])
    return rows
