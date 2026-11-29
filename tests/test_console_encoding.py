"""Output piped or redirected on Windows is cp1252, which has no check mark.

Python writes such characters to stderr as "\\u2713" escapes instead of failing,
so the console has to swap in plain stand-ins itself.
"""

import io

from llmsetup.util.log import Console, write_console


def _stream(encoding: str, errors: str) -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors=errors, newline="\n")


def _written(stream: io.TextIOWrapper) -> str:
    stream.flush()
    return stream.buffer.getvalue().decode(stream.encoding)


def test_cp1252_stderr_gets_plain_symbols_not_escapes():
    stream = _stream("cp1252", "backslashreplace")  # how Python opens stderr
    console = Console(stream=stream, color=False)
    console.ok("llama.cpp: installed")
    console.error("verification failed")
    console.info("Settings → Developer")
    out = _written(stream)
    assert "\\u" not in out
    assert out == ("  + llama.cpp: installed\n"
                   "  x verification failed\n"
                   "  Settings -> Developer\n")


def test_cp1252_strict_stream_does_not_raise():
    stream = _stream("cp1252", "strict")  # how Python opens a redirected stdout
    write_console(stream, "✓ done … café 中\n")
    assert _written(stream) == "+ done … café ?\n"


def test_utf8_stream_keeps_the_symbols():
    stream = _stream("utf-8", "strict")
    Console(stream=stream, color=False).ok("installed")
    assert _written(stream) == "  ✓ installed\n"


def test_stream_without_an_encoding_is_written_unchanged():
    stream = io.StringIO()
    Console(stream=stream, color=False).ok("installed")
    assert stream.getvalue() == "  ✓ installed\n"
