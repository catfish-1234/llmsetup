"""Cline, Roo Code and Kilo Code keep their provider in VS Code's own storage, so
`llmsetup connect` prints what to enter on their settings screen."""

from __future__ import annotations

import pytest

from llmsetup.cli import main
from llmsetup.connect import Target, vscode_agent_steps
from llmsetup.runtimes.base import Endpoint
from llmsetup.types import RuntimeConfig


@pytest.fixture
def target(catalog):
    endpoint = Endpoint(base_url="http://127.0.0.1:8080", model="qwen3-coder", runtime="llama.cpp")
    config = RuntimeConfig(runtime="llama.cpp", model_id="qwen3-8b", quant="Q4_K_M", context_tokens=65536)
    return Target(endpoint=endpoint, spec=catalog.require("qwen3-8b"), config=config)


@pytest.mark.parametrize("name, label", [("cline", "Cline"), ("roo-code", "Roo Code"),
                                         ("kilo-code", "Kilo Code")])
def test_connect_prints_the_openai_compatible_provider_settings(capsys, name, label):
    assert main(["connect", name, "--base-url", "http://127.0.0.1:8080", "--model", "local"]) == 0
    out = capsys.readouterr().out
    assert label in out
    assert "API Provider:    OpenAI Compatible" in out
    assert "Base URL:        http://127.0.0.1:8080/v1" in out
    assert "Model ID:        local" in out


def test_the_server_key_is_given_when_there_is_one(target):
    target.endpoint.headers["Authorization"] = "Bearer s3cret"
    assert "API Key:         s3cret" in vscode_agent_steps("cline", target)["content"]


def test_a_small_context_gets_a_warning_and_a_large_one_does_not(target):
    content = vscode_agent_steps("roo_code", target)["content"]
    assert "Context window:  65536" in content and "--set context_tokens" not in content
    target.config.context_tokens = 8192
    assert "--set context_tokens=65536" in vscode_agent_steps("roo_code", target)["content"]


def test_they_are_listed_and_disconnect_says_there_is_nothing_to_remove(capsys):
    assert main(["connect", "--list"]) == 0
    out = capsys.readouterr().out
    for tool in ("cline", "roo_code", "kilo_code"):
        assert f"  {tool} " in out
    assert main(["disconnect", "kilo-code"]) == 1
    assert "only printed steps for kilo-code" in capsys.readouterr().err
