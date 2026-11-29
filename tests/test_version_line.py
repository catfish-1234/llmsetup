"""`llmsetup runtimes` shows each engine's version, taken from output that
often leads with banners, colour codes, warnings or GPU listings."""

from llmsetup.util.proc import version_line

LMS_VERSION = (
    "\x1b[38;5;166m   __   __  ___  ______          ___        _______   ____\x1b[0m\n"
    "\x1b[38;5;214m  / /  /  |/  / / __/ /___ _____/ (_)__    / ___/ /  /  _/\x1b[0m\n"
    "\x1b[38;5;226m / /__/ /|_/ / _\\ \\/ __/ // / _  / / _ \\  / /__/ /___/ /  \x1b[0m\n"
    "\x1b[38;5;46m/____/_/  /_/ /___/\\__/\\_,_/\\_,_/_/\\___/  \\___/____/___/  \x1b[0m\n"
    "\n"
    "lms is LM Studio's CLI utility for your models, server, and inference runtime.\n"
    "CLI commit: 71bd99c\n"
    "\n"
    "Docs: https://lmstudio.ai/docs/developer\n"
    "Join our Discord: https://discord.gg/lmstudio\n"
)

LLAMACPP_CUDA_VERSION = (
    "ggml_cuda_init: GGML_CUDA_FORCE_MMQ:    no\n"
    "ggml_cuda_init: GGML_CUDA_FORCE_CUBLAS: no\n"
    "ggml_cuda_init: found 1 CUDA devices:\n"
    "  Device 0: NVIDIA GeForce RTX 3090, compute capability 8.6, VMM: yes\n"
    "version: 4743 (d07c6213)\n"
    "built with cc (Ubuntu 13.3.0) 13.3.0 for x86_64-linux-gnu\n"
)


def test_lm_studio_banner_gives_way_to_its_commit():
    assert version_line(LMS_VERSION) == "CLI commit: 71bd99c"


def test_ollama_without_a_running_server_reports_the_client_version():
    output = ("Warning: could not connect to a running Ollama instance\n"
              "Warning: client version is 0.32.1\n")
    assert version_line(output) == "client version is 0.32.1"


def test_ollama_with_a_running_server():
    assert version_line("ollama version is 0.32.1\n") == "ollama version is 0.32.1"


def test_llama_cpp_version_line_beats_the_gpu_listing_before_it():
    assert version_line(LLAMACPP_CUDA_VERSION) == "version: 4743 (d07c6213)"


def test_llama_cpp_cpu_build():
    output = ("version: 0.7.0-dev (build 11669, commit 620d2225c)\n"
              "built with Clang 20.1.8 for Windows x86_64\n")
    assert version_line(output) == "version: 0.7.0-dev (build 11669, commit 620d2225c)"


def test_bare_version_number_after_log_lines():
    assert version_line("INFO starting up\n0.6.3\n") == "0.6.3"


def test_falls_back_to_the_first_line_and_handles_empty_output():
    assert version_line("\n  some engine  \nmore\n") == "some engine"
    assert version_line("") == ""
