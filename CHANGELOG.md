# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Run `llmsetup` in a terminal to search and compare model fits, change setup preferences,
  review downloads and access server, chat and app actions. `llmsetup tui` also accepts an
  initial query and task. The web UI remains `llmsetup ui`.
- `llmsetup search` finds partial names, sizes, tasks and capabilities. Search retained GGUFs
  with `--cached-only` or Hugging Face explicitly with `--hub`. The line interview can also
  offer numbered matches instead of requiring an exact tag.

### Fixed

- Exploring another model with `setup --dry-run` keeps the last verified launch available.

- Downloaded GGUFs are checked against the pinned Hub revision's LFS SHA-256 when provided,
  including resumed transfers.
- Automatic chat recommendations skip discovered base checkpoints intended for pretraining.
  Explicit model selections remain available.

- Setup rejects incomplete split GGUFs and no longer mistakes a partial download of unknown
  total size for a finished model.
- Verification rejects malformed tool calls, JSON that fails the requested schema, and
  invalid embedding vectors instead of reporting those capabilities as working.
- `connect` preserves punctuation inside JSON strings. `disconnect` leaves unrelated local
  providers alone. `undo` protects replaced paths and reports individual failures without
  abandoning independent changes.

## [0.6.2] - 2026-11-28

### Added

- `llmsetup connect cline`, `connect roo-code` and `connect kilo-code` print what to enter on
  those agents' settings screens: the OpenAI Compatible provider, base URL, key, model ID and
  context window. They keep their provider in VS Code's own storage rather than a file, so there
  is nothing to write. Like `connect claude-code`, it warns when the verified context is under
  32K tokens, since their system prompt and tool descriptions go with every request.

### Fixed

- Output piped or redirected on Windows (`llmsetup report > report.txt`, a CI log) showed
  `✓` where a check mark belongs, because that code page has none and Python writes an
  escape instead. Such output now uses `+`, `x` and `->` for the symbols it cannot show, and
  keeps every character it can.
- `llmsetup runtimes` showed a line of LM Studio's ASCII-art banner, colour codes included, as
  its version, and Ollama's "could not connect to a running Ollama instance" warning as its
  version when the server was not running. It now picks the line that names the version
  (`client version is 0.32.1`, `CLI commit: 71bd99c`), and skips the GPU list a CUDA build of
  llama.cpp prints before its own.

## [0.6.1] - 2026-11-27

### Added

- A verified setup ends with a "Use it" section naming what to run next:
  `llmsetup start --detach` (left out for Ollama and LM Studio, which already
  serve it), `llmsetup connect claude-code` and the other tools, `llmsetup chat`
  and `llmsetup undo`. A failed or untested setup does not offer them.

### Fixed

- On Windows, the "Run it yourself" command at the end of `setup` was quoted for
  a POSIX shell (`'C:\...\llama-server.exe' ...`), which neither cmd.exe nor
  PowerShell accepts. It now uses the same platform quoting as
  `llmsetup start --print`. The Markdown report's `bash` block is unchanged.

### Changed

- On a terminal, the plan's explanations, warnings and notes (in `llmsetup plan`
  and `setup`) wrap to the window's width and continue under their first word,
  instead of breaking mid-word at the edge of an 80-column window. Commands,
  paths and config snippets are never wrapped, and piped or redirected output
  keeps every line whole as before.
- The README shows a real `llmsetup plan` ranking.
- PyPI's summary says what it does end to end, including the tools it connects to,
  and the classifiers name the operating systems it supports.
- The README opens with what llmsetup does end to end (setup, connect, undo) and
  the PyPI metadata carries keywords for the tools and model sources it supports.
- CI tools: ruff 0.17.6, types-PyYAML 6.0.12.20261122, and PyYAML 6.0.4 on
  Python 3.10 and later (3.9 keeps 6.0.3, since 6.0.4 needs 3.10).

## [0.6.0] - 2026-11-25

### Added

- `llmsetup connect qwen-code` adds the model to Qwen Code's
  `modelProviders.openai` list (`~/.qwen/settings.json`, or the project's with
  `--project`) beside your own, with its context window, and with `--default`
  selects it. A model of the same id that you listed yourself is left alone.
- `llmsetup connect goose` writes Goose's custom provider file
  (`custom_providers/llmsetup.json` under Goose's config folder, honouring
  `GOOSE_PATH_ROOT`) and prints how to start a session on it. A server key is
  read from `LLMSETUP_API_KEY`, never written into the file, and a provider
  file llmsetup did not write is never replaced. `undo` removes it.
- `llmsetup disconnect <tool>` takes llmsetup's entries back out of a tool's
  config and keeps everything else, including edits made since `connect`, which
  `undo` (restoring the file exactly) leaves alone. It removes only what connect
  marks as its own: the `llmsetup` provider, entries named `... (llmsetup)`,
  Aider's keys only while they hold llmsetup's placeholder key, Claude Code's
  `ANTHROPIC_*` variables only while they point at a local server, and Goose's
  provider file. It is journalled, so `undo` reverses a disconnect too.
- `llmsetup connect crush` prints the `crushrc` lines that add the model as a
  provider and make it Crush's large and small model.

## [0.5.0] - 2026-11-25

### Added

- `--model hf:owner/repo` sets up any GGUF repo on Hugging Face, and
  `--model <catalog id> --variant <name>` a derivative of a catalog model found
  there, such as an abliterated build (`abliterated`, `heretic` and
  `uncensored` find each other's spellings). Either becomes an ordinary entry
  in the overlay catalog (`catalog.d/hub.yaml`), planned, fitted and verified
  like any other model. A variant keeps its base's architecture, so the memory
  plan is exact, drops every pointer to the base's own weights (Ollama tag,
  safetensors and MLX repos) so nothing can serve the original under its name,
  and keeps vision only when it ships a projector. A repo of unknown lineage
  reads its architecture from its own or its base model's config.json, or is
  marked estimated until the GGUF header is read. Discovery still never
  recommends a decensored model; this is how you ask for one.
- `setup --set KEY=VALUE` overrides any runtime setting the tuner chose
  (context, GPU layers, KV cache type, flash attention, batch sizes, sampling
  defaults, host, port, ...), checked by name and type before anything slow
  runs; `llmsetup settings` lists them. `--engine-arg` passes flags straight to
  llama.cpp, vLLM or MLX, after llmsetup's own compatibility filter so they
  arrive as given. Overrides land after tuning and before verification, so the
  verified, saved and restarted setup is the one you asked for, and a `host`
  beyond loopback is called out.

- `llmsetup connect <tool>` writes the verified model into the tool's own
  config instead of leaving a snippet to paste: OpenCode (`opencode.json`, user
  or `--project`), Continue (`config.yaml`), Aider (`.aider.conf.yml`) and Zed
  (`settings.json`); Open WebUI and Cursor, which are set up in their own
  screens, get the exact steps. It merges an llmsetup entry and keeps everything
  else, replaces only what it added earlier, takes `--default` to make it the
  tool's default model, and `--dry-run` shows the result. A config with comments
  is left alone, with the snippet printed, unless `--rewrite`, since rewriting
  JSON or YAML loses them; Zed's OpenAI provider is never repointed away from a
  real remote service. Every write is backed up and journalled, so
  `llmsetup undo` restores the file exactly. `connect claude-code` points Claude
  Code at the server's Anthropic Messages API (every model alias it asks for is
  the local model) as a per-launch command, or in a project's
  `.claude/settings.local.json` with `--project`, never in the user-wide
  settings, and warns when the verified context is under the 32K its prompts
  need. `connect codex` prints the `config.toml` provider and profile, with the
  caveat that some local servers reject the tools recent Codex releases send.

- Everything llmsetup changes outside its own directory is journalled, and
  `llmsetup undo` reverses it: the newest run by default, `--run ID` one run,
  `--all` everything, `--dry-run` to preview. That covers the links it places in
  LM Studio's and Jan's model folders, Jan's `model.json`, the Ollama tags it
  creates, and the client configs `llmsetup connect` writes. A file is removed
  or restored only while it is still what llmsetup left there; one edited since
  is reported and kept, unless `--force`. `llmsetup changes` lists the journal by
  run (`--json` for scripts).

- `llmsetup chat` talks to the verified model in the terminal, so the end of
  a setup is a model you can use straight away rather than a URL to paste into
  another client. It finds the endpoint the way `start` and `status` do (the
  background server, else the last verified setup) and says what to run when
  nothing is answering. Replies stream token by token and are printed inert,
  so nothing a model writes can drive the terminal. `/reset`, `/exit`, Ctrl-D,
  and Ctrl-C to stop one reply; `-m` asks a single question (`-m -` from
  stdin, `--json` for scripts); `--system`, `--max-tokens`, `--temperature`;
  `--thinking` shows a reasoning model's separately streamed thinking; and
  `--base-url`/`--model`/`--api-key` reach any other OpenAI-compatible server.

- `llmsetup export` (and the end of setup) writes an OpenCode snippet beside the
  Continue, Aider, Zed and Cursor ones: a `provider` block for
  `@ai-sdk/openai-compatible` pointing at the local endpoint, keyed by the model
  name the server serves, with the context length the setup verified. OpenCode
  is also offered as a client in the interview.

### Fixed

- Registering a model could delete a file already at the destination: when
  LM Studio's or Jan's folder held a different file of the same name, such as
  your own download, it was unlinked to make room. It is now renamed aside in
  the same folder (`<name>.llmsetup-backup`) and journalled, and `llmsetup undo`
  puts it back.
- `llmsetup restart` could fail with "port is already in use" right after
  stopping the old server: `stop` said "stopped" as soon as the recorded process
  was gone, while its port could still accept connections for a moment, and the
  new start's port check then refused. `stop` now waits, for up to ten seconds,
  until nothing answers on the server's port, and says so if something still
  does.
- `python scripts/release.py` without `--yes` crashed with an `EOFError`
  traceback on Windows when stdin was redirected from `NUL`, instead of saying
  to rerun with `--yes`. Windows reports the `NUL` device as a terminal, so the
  terminal check passed and the prompt then had nothing to read.
- `mypy src` reported six errors on a Windows machine, for POSIX-only calls
  (`os.killpg`, `os.getpgid`, `signal.SIGKILL`, `os.sysconf`) that only run
  elsewhere. Those branches now test `sys.platform`, which mypy narrows on, so
  the type check is clean on Windows, Linux and macOS alike. Behaviour is
  unchanged.

## [0.4.0] - 2026-11-19

### Added

- `llmsetup logs` prints the end of the background server's log (`-n` lines,
  default 50; `--json` for scripts), and `--follow` keeps printing new output
  until the server stops or you press Ctrl-C. The log is read from the end,
  so a large one stays fast, and terminal escape sequences in it are shown
  inert: a model server can echo request text into its log, and none of it
  can move the cursor, retitle the terminal or clear the screen.

- `llmsetup restart` stops the background server, if one is running, and
  starts the verified setup again in the background (`--wait`, `--setup` as
  for `start`). `llmsetup status` now shows how long the server has been up,
  and `--json` includes `uptime_s`.

### Fixed

- `llmsetup start --detach` while the server it started earlier is still
  running now says so, with its pid and how to stop it, instead of the generic
  "port is already in use" message from the port check.

### Changed

- CI now tests Python 3.15 as well, and the package lists it as supported.
- Every request llmsetup makes (model downloads, runtime installs, catalog
  updates) now identifies itself with the real version; two of them still
  said 0.1. The version is defined once, in `llmsetup.version`.
- Releasing is one command: `python scripts/release.py` checks that `main` is
  clean, pushed and green, tags the version and pushes it (`--dry-run` shows
  the plan, `--backfill` tags older untagged versions first). The release
  workflow now checks the tag against `pyproject.toml` before building and
  creates the GitHub release with the version's CHANGELOG section, marking only
  the newest version as latest.

## [0.3.0] - 2026-11-18

### Added

- `llmsetup start --detach` runs the verified setup in the background: its own
  session, so closing the terminal does not stop it, output in `server.log`
  under the data directory, and a wait (`--wait`, default 180 seconds) until
  the endpoint answers. A server that exits while loading is reported with the
  end of its log.
- `llmsetup status` reports whether the background server is alive and
  answering, with its endpoint, start time and log (`--json` for scripts; exit
  code 3 when nothing is running).
- `llmsetup stop` ends the background server, gracefully and then forcibly
  after 15 seconds. It only signals a process whose command line still names
  the recorded executable, so a process ID the system has since reused for
  another program is treated as a stale record, never as a target.

### Changed

- CI tools: pytest 9.2.0 on Python 3.10 and later (3.9 keeps 8.4.2), ruff
  0.17.4, types-PyYAML 6.0.12.20261103.

## [0.2.0] - 2026-11-17

### Added

- `llmsetup start` runs the last verified setup again in the foreground, with
  the exact command setup tested: nothing is re-planned or re-tuned, so what
  starts is what passed. `--print` prints the command instead, and `--json`
  prints the launch record. Ollama and LM Studio setups show the endpoint
  instead, since their shared daemons serve the model on demand. The command
  checks that the runtime is still installed and the port is free before it
  starts. Only a run whose checks passed records a launch command; an older
  saved setup or a failed one points to `llmsetup doctor`.

### Security

- The Hugging Face token no longer follows a redirect to another host.
  urllib copies ordinary headers onto every redirect, so `HF_TOKEN` was
  replayed to the CDN a download redirects to, and to any host an
  `HF_ENDPOINT` mirror redirected to. The token is now an unredirected
  header, restored only for redirects to the same scheme, host and port (a
  renamed repo), and an HTTPS to HTTP redirect is refused.
- The local UI refuses requests a browser marks as cross-site. The Host
  allowlist already stopped DNS rebinding, but any web page could still POST
  to `http://127.0.0.1:<port>` with a loopback Host header. `Origin` and
  `Sec-Fetch-Site` are now checked, and plan requests must be
  `application/json`, so a form cannot submit one without a CORS preflight.
- Catalog values written into generated files are validated and escaped. An
  `ollama_name` or model name containing a line break could add directives
  such as `SYSTEM` or `ADAPTER` to the Ollama Modelfile, and catalogs are
  user-extensible and auto-updated. `ollama_name`, text fields and quant names
  are checked at the catalog boundary, Modelfile values are quoted so they
  cannot close early, and a missing `FROM` source is an error rather than
  `FROM None`.

### Fixed

- Continue and Aider snippets quote their YAML values, so a model name or
  Ollama tag containing `: ` or ` #` no longer produces broken YAML.
- Hardware detection in the local UI runs once even when the page fetches
  several endpoints at the same time.

## [0.1.1] - 2026-11-08

### Added

- Published to PyPI. `python -m pip install llmsetup` now works, and tagged
  releases publish through GitHub Actions with trusted publishing.

### Changed

- Context now follows how the model will be used instead of a fixed 8K. Coding
  and agent setups aim for 32K and keep a 16K floor, retrieval keeps a 16K
  floor, chat keeps a small default. An explicit `--context` is still
  respected. The planner only goes below the floor when nothing larger fits,
  and then says so plainly, along with the context, KV cache type, model and
  offload it chose. Ollama's docs recommend at least 64K for agent tools, so
  the floor is a minimum, not the goal.
- New asymmetric KV cache option for llama.cpp (keys q8_0, values q4_0). Public
  perplexity measurements show keys are the sensitive half and values are not,
  so this saves about 40% of the cache where symmetric q4_0 breaks the model.
  For coding, agent and retrieval profiles the planner skips symmetric caches
  below q8_0 and shortens context instead.

### Fixed

- The streaming check read only `reasoning_content` and `thinking`, but
  Ollama's OpenAI endpoint streams thinking under `reasoning`, so a working
  reasoning model counted zero chunks and failed. It now counts all three, the
  probe budget includes the model's thinking budget, and a real failure reports
  which stream fields were seen.

- The hardware budget is sized from the card's total VRAM with a 10% safety
  margin instead of the momentarily free VRAM. Free VRAM is usage by other
  apps, not capacity, and sizing from it downgraded the model choice whenever
  something else happened to be running. A busy GPU now produces a warning
  suggesting GPU-heavy apps be closed for best speed.
- MiniCPM5-2B is now cataloged as a reasoning model, which it is: its
  thinking block consumed the small probe budget and the old empty-response
  verdict sent recovery across both engines for nothing. The stability and
  completion probes no longer trust the catalog card over the observed
  response shape, and the stability failure detail includes the truncated raw
  server response so the next misbehaving model can be diagnosed without a
  rerun.
- The MiniCPM5-2B-DSpark entry was removed: its GGUF repo publishes a single
  unquantized file, so the planner picked it, provisioning failed, and the
  pipeline silently switched models mid-run. Auto-discovery now skips any
  model whose GGUF repo publishes none of the recommended quantizations and
  trims entries to the quants actually published, and the pipeline does not
  retry a model whose provisioning already failed in the same run.
- Subprocess reads are decoded as UTF-8 with replacement instead of the
  platform default, ending the cp1252 UnicodeDecodeError crashes during model
  creation on Windows.
- The tuner no longer prints two contradictory batch/ubatch lines when it
  grows the batch into leftover headroom.

- Verification no longer fails a working reasoning model: a small probe budget
  that the thinking block consumes is reported as such instead of an empty
  response, and the completion probe retries with room for the thinking budget
  before failing. This had sent recovery through every installed runtime and a
  CPU fallback on real hardware.
- The stability probe now handles servers that report a thinking-truncated
  reply with no reasoning field, no usage, and a plain stop finish reason: it
  retries once with room for the thinking budget, and failures report the
  response shape instead of a bare empty-response verdict.
- Streaming verification counts thinking deltas, so reasoning models that
  stream their thinking before visible text no longer fail the streaming
  check.
- Windows machines with an NVIDIA GPU now get the Vulkan llama.cpp build
  instead of the CPU build, and the planner keeps the GPU when the managed
  runtime can use it instead of replanning against RAM with CPU-only
  estimates. Recovery installs the GPU build before a llama.cpp attempt on
  machines that previously fell back to slow CPU inference.
- Recovery stops switching engines when the same model-level failure follows
  the same model onto a second engine, instead of trying every remaining
  engine and CPU path.
- The CPU fallback keeps the model already fetched when it fits in RAM rather
  than downloading a larger model for a slower engine.
- The report names the real trigger for runtime and CPU fallbacks, and runtime
  choices made by automatic recovery are labelled as recovery, not as an
  explicit user request.
- A plan with zero GPU layers reads as CPU-only instead of partial offload.

### Added

- Catalog validation on load, with errors identifying the file, model, and bad
  field. ([#17])
- Offline integration tests covering CLI setup, verification, saved reports,
  cleanup, failure handling, and dry runs. ([#17])
- A mypy gate for the library, with fixes for existing type errors. ([#17])
- A `python -m llmsetup` entry point and complete developer installation tooling.
  ([#5])

### Changed

- Setup scans hardware and installed runtimes before asking about goals, with no
  hardware or disk-size questions. Uncertain probes use conservative defaults
  and record their assumptions.
- Planning shortens an oversized context automatically. Setup retries provisioning
  and server failures, tries compatible installed engines and cached weights,
  and can install a
  pinned, checksum-verified user-local llama.cpp CPU fallback. Manual instructions
  appear after automatic recovery is exhausted.

- Renamed the project from `llmfit` to `llmsetup`, including the distribution,
  Python module, CLI, environment variables, and generated names. The version
  remains 0.1.0 and the GitHub repository URL is unchanged. See the
  [migration notes](docs/POSITIONING.md#migrating-an-existing-installation).

- Model downloads use pinned Hugging Face commit revisions, persisted first-use
  resolutions, and optional explicit catalog pins. Shards and vision projectors
  share a revision; vLLM pins its tokenizer, MLX serves a local snapshot, and
  Ollama imports the pinned GGUF. ([#17])
- Python version markers retain compatible coverage and setuptools requirements
  on Python 3.9 while using newer versions on Python 3.10 and later. ([#17])
- Onboarding now includes practical installation, planning, dry-run, and profile
  examples, alongside contributor, security, reproducibility, and naming guidance.
  Package artifacts include modern license metadata and notices. ([#5], [#9], [#17])
- CI uses full Action SHA pins, restricted permissions, safer workflow inputs,
  Python 3.9–3.14 tests, a coverage floor, dependency audits, and installed-wheel
  checks. Actions and build/security tools have also been updated.
  ([#7], [#10], [#11], [#12], [#14], [#15])

### Fixed

- Corrupt managed GGUF weights are quarantined and fetched again; invalid resume
  responses restart cleanly, and incomplete split models fetch missing shards.
- Dead server processes fail promptly with log details and cleanup. Model swaps
  keep reduced context, unclassified blocking failures remain failures, and app
  registration waits for successful verification.

- Quantization repairs fetch matching weights on the first relaunch; repairs
  that only change settings reuse existing weights. ([#8])
- CLI profiles reject malformed values with actionable errors. JSON output and
  answers-file planning avoid interactive prompts, and `--offline` skips automatic
  catalog refreshes. ([#6])
- Truncated downloads and mismatched resumed ranges cannot enter the completed
  model store; retries preserve valid partial data. ([#3])
- Verification errors block success, check names are validated before requests,
  and model listing requires a matching served model and forwards authentication.
  ([#2])
- Ollama configuration repairs never took effect: the Modelfile was rewritten on
  disk but the already-loaded model kept the old settings. llmsetup now re-creates
  the model when the repaired Modelfile differs, so values like num_ctx and
  temperature actually apply.
- GGUF models split across several files (name-00001-of-00002.gguf and its
  siblings) could not be imported; the importer now globs all shards of a split
  model.
- A llama.cpp binary that fails because a system library is missing (for example
  libgomp.so.1) got only generic advice. Install and startup failures now name the
  missing library and the distro package that provides it, with a generic hint when
  the distribution is unknown. Nothing is installed automatically.
- GPU detection on WSL found no NVIDIA card because nvidia-smi lives in
  /usr/lib/wsl/lib, outside the usual PATH. Detection now probes that location on
  WSL and scopes the driver library path to the discovery subprocess, leaving PATH
  and the environment unchanged.

### Security

- Resolve symlink boundaries for missing destination files and quote generated
  shell commands so catalog values remain literal arguments. ([#4])

## [0.1.0] - 2026-08-29

### Added

- An interview-driven setup assistant for local open-weight LLMs, recommending
  models and runtime settings from hardware, tasks, and capability requirements.
- Runtime adapters for Ollama, llama.cpp, LM Studio, vLLM, MLX, and TabbyAPI.
- Provisioning that downloads model weights and starts inference servers.
- Capability smoke-test verification with bounded, journaled automatic repair.
- Model registration and configuration exports for local LLM applications.
- A YAML model catalog with user extensions and field-level overrides.
- A `doctor` command to re-test and repair an existing setup.
- A local browser UI served over loopback.

[Unreleased]: https://github.com/catfish-1234/llmsetup/compare/9937189e39c46810d35a4b531ddf7964ce5dff35...HEAD
[0.1.0]: https://github.com/catfish-1234/llmsetup/pull/1
[#2]: https://github.com/catfish-1234/llmsetup/pull/2
[#3]: https://github.com/catfish-1234/llmsetup/pull/3
[#4]: https://github.com/catfish-1234/llmsetup/pull/4
[#5]: https://github.com/catfish-1234/llmsetup/pull/5
[#6]: https://github.com/catfish-1234/llmsetup/pull/6
[#7]: https://github.com/catfish-1234/llmsetup/pull/7
[#8]: https://github.com/catfish-1234/llmsetup/pull/8
[#9]: https://github.com/catfish-1234/llmsetup/pull/9
[#10]: https://github.com/catfish-1234/llmsetup/pull/10
[#11]: https://github.com/catfish-1234/llmsetup/pull/11
[#12]: https://github.com/catfish-1234/llmsetup/pull/12
[#14]: https://github.com/catfish-1234/llmsetup/pull/14
[#15]: https://github.com/catfish-1234/llmsetup/pull/15
[#17]: https://github.com/catfish-1234/llmsetup/pull/17
