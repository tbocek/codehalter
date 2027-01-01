# Codehalter

An [ACP](https://agentclientprotocol.com)-compatible AI coding agent that connects [Zed](https://zed.dev), and any other Agent Client Protocol editor, to any OpenAI-compatible LLM server. **Devcontainer-first and local-LLM-first**: it runs inside a devcontainer (**Alpine, Arch, Debian, Fedora, or Ubuntu**) against [llama.cpp](https://github.com/ggml-org/llama.cpp), Ollama or vLLM on the host. Your real `.git` is available in there, but the agent is **instructed never to commit, push, or rewrite history on its own**, only when you ask. It targets small to medium repositories.

- **Small and auditable**: about 21k lines of Go without tests, comments and blank lines, two small dependencies, one static binary.
- **One protocol, two front ends**: ACP over stdio for Zed, JetBrains and VS Code, or `codehalter --cli` in a terminal.
- **Sized to the request**: a question is answered, a small change is made and tested at once, work of several parts is planned first.
- **Spec-driven development**: [`/spec`](#the-spec-loop) implements a directory of specification documents item by item, unattended, with a test for each item.
- **Prefix cache first**: every request starts with the bytes of the one before it, so a local server reads only what is new.

Contents: [Install](#install) · [Configuration](#configuration) · [Features](#features) · [The spec loop](#the-spec-loop) · [Standalone CLI](#standalone-cli) · [Zed setup](#zed-setup) · [Devcontainer](#sandboxing-with-a-devcontainer) · [How it works](#how-it-works) · [Glossary](#glossary) · [Other harnesses](#compared-to-other-harnesses)

## Prerequisites

- An OpenAI-compatible LLM server (e.g. [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://ollama.com), [vLLM](https://github.com/vllm-project/vllm))
- Firefox, if you want `web_search`, `web_read` and `screenshot` to work
- Go 1.26+, only to build from source

## Install

**Linux & macOS** (Intel and Apple Silicon). The script downloads the binary for your platform from the [latest release](https://github.com/tbocek/codehalter/releases/latest) and installs it to `/usr/local/bin`, or `~/.local/bin` when that isn't writable:

```sh
curl -fsSL https://raw.githubusercontent.com/tbocek/codehalter/main/install.sh | bash
```

**Windows**: run `wsl --install` once, open your WSL distro, and run the same command inside it. Native Windows isn't supported.

From source: `just build`, or `go build -o codehalter .`

### Updating

`codehalter --cli` checks at every start whether a newer release exists and asks before installing it. Your answer also covers the copy inside the devcontainer. In an editor session a card offers to install the release into the running container; restart Zed to use it. With `-p` or redirected stdin codehalter only prints that there is a new release.

| | |
|---|---|
| `codehalter --update` | check and install, no question asked |
| `codehalter --version` | the release tag (`dev` for a build from source, which never updates) |
| `codehalter --build` | the tag with the commit date and hash |
| `update_check = false` | in `settings.toml`: never contact GitHub about releases |
| `CODEHALTER_UPDATE=skip` | the same for one run (CI); `=yes` updates without asking |

A download replaces your binary only after it has run and reported the release tag that was asked for.

## Configuration

Codehalter looks for settings in two places, in this order:

1. `<project>/.codehalter/settings.toml` (project-local, preferred)
2. `~/.config/codehalter/settings.toml` (global fallback)

On the first run with neither file, codehalter offers to write a commented skeleton into the project. Or run `codehalter --setup`: it asks for server URL, model name and API key, tests the connection and writes the global file.

The devcontainer mounts the global file itself, so after replacing it on the host (`mv`, or an editor that saves by renaming) restart the container; `--cli` leaves it running, so use `docker restart codehalter-<project folder>`.

```toml
# top-level keys go above the [[llm]] table
# prewarm = false        # no 1-token call at session open to warm the cache
# update_check = false   # no release check at startup

[[llm]]
server = "http://localhost:8080"   # the host root only, codehalter appends the API paths
model = "qwen3.6-27b"
parallel = 1
params = { temperature = 1.0, top_p = 0.95, top_k = 20, min_p = 0.0 }
```

- **One `[[llm]]` entry runs everything.** Further entries are ignored, and the start-up banner says so.
- **`parallel`** caps the concurrent requests, to match the server's slots. `1` works fully. With `2` or more you can run two sessions side by side, and a long summary is shortened beside the turn.
- **`params`** is sent as is in every request: samplers and model-specific knobs. Use the sampler the model's card gives for thinking. `model`, `messages`, `stream` and `tools` always win over it.
- **Leave reasoning on.** codehalter is built and measured with it, and every phase uses the same `params`, so the server never needs a second rendering of the prompt.
- `context_size` and `image_support` are for servers that do not report them; llama.cpp does.
- Older files still load. `params_thinking`, `params_execute`, `thinking_off`, `execute_thinking` and `purpose` are no longer read, and the banner names the ones a file still has.

`/settings` shows which file is in force and probes the configured model again.

### Prompt files

The prompts live in the binary, so an improved one reaches every project with the next version. **To change one for a project, put a file of that name in `.codehalter/`**; delete it and the built-in comes back. The startup banner names every such override.

| File | Role |
|------|------|
| `PLAN.md` | planning: after a failed step, for the completion check and in `/spec` |
| `EXECUTE.md` | sizing the request, doing the work, checking it |
| `DOCUMENT.md` | when and how to update the README |
| `SUMMARISE.md` | the note format for history compression |
| `SPEC*.md` | the kinds of `/spec` round and their checks |
| `SKILL-*.md` | what the model cannot know: the container, its distro, `justfile`, GUI work. Your own are added to the set |
| `TEMPLATE-*.md` | slash-command macros. Your own are added to the set |

### MCP servers

`.codehalter/mcp.toml` lists `[[server]]` entries, either a command to start (`name`, `command`, `args`, `env`) or an address (`url`, `headers`). Their tools appear as `<server>__<tool>`. Changes apply at the next prompt, without a restart, and a server that fails to start shows a red card. A tool call may take as long as it needs; stopping the turn ends it. Both the stateless 2026-07-28 protocol and the 2025-06-18 handshake are supported.

### Example: a single 24 GB GPU

With llama.cpp, `llama-server -m your-model.gguf --port 8080` is enough to start; with Ollama, `ollama serve`. This is my llama.cpp router config for an AMD RX 7900 XTX (24 GB) with 128 GB of RAM:

```ini
[*]
n-gpu-layers  = 99      # offload all layers to the GPU
flash-attn    = on      # smaller KV cache, faster attention
cache-type-k  = q8_0    # quantize the KV cache so a long context fits in 24 GB
cache-type-v  = q5_1
cache-reuse   = 64      # reuse a cached prefix down to 64-token chunks
cache-ram     = 65536   # host-RAM prompt cache: a ceiling in MiB, not a reservation
batch-size    = 1024
ubatch-size   = 512
jinja         = true    # the model's chat template (correct tool-call format)
threads       = 8
threads-batch = 8

[Qwopus3.6-27B]
# url = https://huggingface.co/Jackrong/Qwopus3.6-27B-v2-MTP-GGUF
model              = /mnt/models/Qwopus3.6-27B-v2-MTP-Q5_K_S.gguf
parallel           = 2         # two slots; 1 works too and gets the full context
ctx-size           = 160000    # total across slots, so 80k each
spec-type          = draft-mtp # speculative decoding via the model's MTP head
spec-draft-n-max   = 3
cache-type-k-draft = q8_0
cache-type-v-draft = q8_0
```

`cache-ram` is worth it here even for one user: codehalter keeps the prompt byte-stable, so a prefix pushed out of its slot is restored from RAM instead of being read again. Keep it finite: with no limit an [open bug](https://github.com/ggml-org/llama.cpp/issues/22629) can use up the memory when caching image prompts.

## Features

### Working on a request

- **Size first.** The first step gets the request and decides: answer it, do it at once, or submit a plan of subtasks, each with its own verify recipe. The plan is posted and runs without an "Execute?" question, since the container is the approval. An unclear request gets a clarification card.
- **Verify and replan.** The executor runs the recipe before it says done. A failed step is planned again with what went wrong, up to 5 times, or until the same failure comes back a third time.
- **A check that codehalter runs itself.** A plan of several steps names one command that exits 0 only when the result works. codehalter runs it when a step says done and after a failed step. A "done" while it fails is sent back with the output, at most twice per step.
- **Completion check.** After the last step the planner is asked whether the request is done. After a small, tested change (at most 4 edited lines) this is a short question; otherwise the planner tries the result first, and measures every kind of input when the request sets a limit (time, memory, size). A request without an end goes on: one that says how long ("until I stop you", "for 2 hours") for that time, one for the best result ("as small as possible") until three different ideas in a row bring no gain. Each check tells the model how long it has worked. Three rounds in a row that change no file end the turn.
- **Documentation.** When the change is user-visible, a last pass updates the README.
- **Steer a running turn.** Type while it works (in Zed: **Send Now**). The message goes in before the next model call; the stop button interrupts.
- **Loops are stopped.** A model that keeps getting the same answer with the project unchanged is told so and then planned again. A repeat is judged by the answer and the files, not by the wording of the command. A step is asked to step back every 40 calls and ends at 100, or at 150 when it is still editing and building.
- **Commits only on request.** Ask for a commit or type `/commit`: the agent drafts the message from the diff and the conversation, then commits. It pushes only if you ask for that too.
- **Usage line.** Every reply ends with a line such as `Done · ◷ 47m43s · ⚙ 28m12s · ↑ 193k · ↓ 106k · ≡ 152 · ⌨ 2 · 1.0k pp/s · 65 tg/s`: the turn's time, the part spent in tools, prompt tokens read (without the cached part), tokens written, model replies, your inputs, and the reading and writing speed.

### Tools

| Tool | What it does |
|------|------|
| `read_file` | searches and reads in one call: matches with their surroundings, a whole definition, a line range, or the outline of a long file |
| `edit_file` | replaces an exact snippet, or a block between a `start` and an `end` line. Several edits to one file go in one call, all or none |
| `write_file` | writes a whole file |
| `run_command` | runs a shell command. After 30 seconds it continues as a background job |
| `run_background` | a long run that ends on its own, such as a test suite. The model gets the exit code and the last output when it ends |
| `run_server` | a process that does not end, such as a dev server. With `port` the call returns once it accepts connections |
| `web_search`, `web_read` | DuckDuckGo, and a page's text through headless Firefox. A loaded page is kept for the session, a blocked or empty one is loaded again |
| `screenshot`, `view_image` | a rendered HTML, SVG or image file, or a picture, when the model has vision. With a CSS `selector`, `screenshot` also measures the matches |
| `ask_user` | asks you to pick from a list or type an answer |
| `submit_plan`, `respond` | hand in a plan, or finish the step |

- **Edits are checked before they land.** An edit is refused when the file parsed before it but not after, with the parser's error (`gofmt`, `rustfmt`, `bash -n`, `python3`, `node --check`, `zig ast-check`, `ruby -c`, `php -l`, else the project's formatter). A missing tool never blocks a write.
- **Changes from outside are kept.** When an edit touches lines that you or another program changed since the model last saw them, nothing is written and the model is shown the lines as they are now.
- **Formatting once, at the end.** Files the model changed go through their formatter when the turn ends and before a `git add` or `git commit`, but only files that were new or cleanly formatted before.
- **Background jobs look after themselves.** A turn that waits for a job is parked and goes on when the job ends; you can type meanwhile. Polling by hand, or a second copy of a running job, is refused. A job that uses no processor time and writes nothing for 5 minutes is stopped as stuck. Whatever a command leaves running is stopped with it, and jobs end with the session.
- **All processors are used.** The model is told how many processors and how much memory the container has, and asked to run independent work at the same time.
- **Long output** is cut to its start and end, with a hint on how to narrow it. Commands that only read or search get up to 32 KB.

### Safety

- **Writes only in the project and `/tmp`.** The kernel (Landlock, Linux 5.19 or newer) refuses all other writes, for each command and everything it starts, and the file tools hold the same limit. Exceptions: the package manager when the line runs nothing else, the toolchains' download and build caches, and a git directory outside the project folder. MCP servers run without this limit. Without Landlock the start message says so, and only the prompt holds the rule.
- **Runs only in a container.** See [Sandboxing with a devcontainer](#sandboxing-with-a-devcontainer).

### Project knowledge

- **`AGENT.md`** (or `AGENTS.md`), up to 12 KB, is part of the system prompt: what the project is and how it is built and tested. A project without one gets a card that offers to write it with you. A rule you state for all future work ("never push") is added there as one line.
- **Setup cards.** codehalter detects your stack and offers, on one card each, a missing formatter, a formatter config that matches the style already in the code, a missing syntax checker, or a fix for a broken `mcp.toml`. Nothing is installed without your yes, and a declined card is not shown at every start (see `.codehalter/checks.done`).
- **Macros.** `/<name> <args>` expands `TEMPLATE-<name>.md`. Included are `/commit` and `/grill-me` (the agent interviews you about a plan until everything is settled). `/clean` deletes session logs and `/settings` shows the configuration.

### History

- **Sessions** are saved in `.codehalter/` and can be resumed after a restart.
- **The history is shortened only when the context is full**, or prepared once a session has waited **5 minutes** for you. The model writes a structured note for each request (goal, constraints, tasks, progress, decisions, next steps, critical context). The last ~10k tokens stay word for word, and if that is still too much, only the unfinished step stays.
- **"Full" is the server's own refusal**, not an estimate. Ollama never refuses and silently drops the oldest part, which codehalter cannot see.
- **A busy server is waited for** as long as it reports work. A lost request is sent again.

## The spec loop

`/spec` implements a specification item by item until each requirement has a passing test. The spec can be any Markdown: ids found in the text (flows `F2.3`, parameters `P.policy.x`, tools `tool:x`, or your own patterns) and headed sections become items. The first run asks where the spec is, where to build and with what, and saves the answers in `.codehalter/spec.toml`.

| Command | Effect |
|---------|--------|
| `/spec` | start or resume |
| `/spec status` | coverage per chapter, and what changed in the spec |
| `/spec stop` | end after the current round (so does the stop button) |
| `/spec abort` | stop at once, with its background jobs; the work so far stays, and `/spec` goes on from it |
| `/spec redo` | the model audits the program against the spec and rebuilds what does not deliver |
| `/spec verify` | compare the edits made in chat since the last check with the spec, and report contradictions |

**When an item is done.** A test that the round added or changed is named after the item (`f2_3_…`), and the whole suite passes. An item that starts with a user action also needs a test that uses the real widget. Each finished item is its own commit, of the output directory and `.devcontainer/` only: other files you have staged stay out of it.

**The spec is the master.** Each item is recorded with a fingerprint of its text. Edit a section and the next round redoes that item, with the diff of your edit. Delete it and its code and tests are removed; if more than half of the items disappear at once, nothing is deleted. The spec directory is read-only for the model.

**What a round's work must also pass**, in any language:

- Every new function is called by the program, not only by a test. A pure library gets a small command-line program for this.
- No stand-ins: no `todo!()`, no "not implemented", no test helper that answers for the program.
- The linter finds nothing in the lines the round wrote (`lint_cmd`).
- A file over `max_file_lines` (1500) may grow by at most 20 lines; otherwise the next round splits it.
- A screen with a picture in the spec is rendered (`just snapshot <name>`) and compared with it by a separate model call. Screens that are already done are checked again.
- Another separate call reviews the new tests.
- The largest changes are taken out one by one, and the item's tests must then fail (`mutation_cmd`, `mutation_hunks`).

**When something goes wrong:**

- Findings go back to the model once in the same round before they count as a failed attempt. An item gets two attempts, or three when the second fails differently.
- After that, or when the spec leaves a decision open, the item becomes a question in the spec's `QUESTIONS.md` and the loop goes on. The next `/spec` asks you these questions as cards, or you answer in the file.
- A flaky test, or one that writes outside its temporary directory, does not fail the round. The next round is asked to repair it.
- A failed model call is not an attempt: the loop pauses, and `/spec` resumes it.
- Three items in a row without success stop the loop.
- The loop does not start while the spec has open `REVIEW` or `TBD` markers, or when git would ignore the new files.

**At the end**, every item built since the last check is compared with its spec text by following the code from the user's side, and reopened if something is missing. A final round then builds and runs the program like a user and writes a README for it.

The loop runs only when you type `/spec`. It never waits for you, and a normal chat request is done as asked, without looking at the spec.

## Standalone CLI

`--cli` runs codehalter's own ACP client in the same process, so the agent gets the same protocol an editor would send:

```
codehalter --cli [--cwd DIR] [--resume [SESSION_ID]] [--list] [-p PROMPT] [--rebuild]

  --cli               run the standalone terminal client instead of an ACP server
  --cwd DIR           project directory (default: current directory)
  --resume [ID]       continue a stored session; without an ID, the most recent
                      one for this directory
  --list              print the stored session IDs for this directory (newest
                      first) and exit
  -p PROMPT           run one turn and exit; the exit status is 0 only when the
                      turn finished normally
  --rebuild           rebuild the devcontainer image before starting it
```

The transcript is ordinary output, so scrollback, selection and copy work as usual; a small area at the bottom shows the running reply, plan, tools and status. Redirected output has no escape sequences. Logs go to `.codehalter/cli.log`.

- You can type while a turn runs; the line steers it. While a question is open, the next line is its answer. `Ctrl+V` attaches a picture from the clipboard.
- `Ctrl+C` interrupts the turn, twice while idle leaves. `Ctrl+D` leaves.
- `/help`, `/sessions`, `/new`, `/resume [id]`, `/cwd` and `/quit` belong to the client. Everything else starting with `/` goes to the agent.

**One turn for scripts:** `codehalter --cli -p "run the tests and fix what fails" || echo "turn did not finish"`. Answers can be piped in. Without a terminal, a card with no valid answer takes its first option, and the output says so.

### The launcher

On the host, in a project with a `devcontainer.json`, `codehalter --cli` starts the container itself with `docker compose` or `podman compose` and runs inside it. If an editor already started a container for the project, that one is used. The container keeps running afterwards, so the next start is fast; set `"shutdownAction": "stopContainer"` to stop it. The image is built again when `devcontainer.json` or the Dockerfile has changed since the last start that worked; `--rebuild` forces it, and is the only way with a compose file of your own.

It is a launcher, not a full devcontainer implementation. It supports `image`, `build`, `runArgs`, `containerEnv`, `remoteEnv`, `containerUser`, `remoteUser`, `mounts`, `workspaceFolder`, `workspaceMount`, `forwardPorts`, `overrideCommand`, `init`, `privileged`, `capAdd`, `securityOpt`, `shutdownAction`, `dockerComposeFile` and the usual `${…}` variables. Ports are published on `127.0.0.1`. Editor-only keys are ignored. Anything else, such as `features` or `postCreateCommand`, is refused by name; use the devcontainer CLI then:

```sh
npm i -g @devcontainers/cli
devcontainer up   --workspace-folder .
devcontainer exec --workspace-folder . codehalter --cli
```

Differences from `devcontainer up`: `updateRemoteUserUID` and `userEnvProbe` are not honoured (a note says so), `${devcontainerId}` has another value, and the container is not stopped by default.

## Zed setup

`install.sh` adds this entry when Zed's settings folder exists. By hand, in `~/.config/zed/settings.json`:

```json
{
  "agent_servers": {
    "Codehalter": {
      "type": "custom",
      "command": "codehalter"
    }
  }
}
```

Open the agent panel (`Cmd+?` / `Ctrl+?`), click `+`, and select "Codehalter".

## Sandboxing with a devcontainer

Codehalter edits files and runs commands, so it refuses to start outside a container. Zed starts it *inside* the container when you open the project in one (`Ctrl-Shift-P`, "open dev container"); the terminal client starts the container itself. The startup banner then reports `Container: devcontainer`.

On the first session in a project without a `.devcontainer/`, it asks for a base distro and writes `Dockerfile` and `devcontainer.json`:

| Distro | Base image |
|--------|-----------|
| Alpine | `alpine:3.24` |
| Arch | `quay.io/archlinux/archlinux:base-devel` (+ `yay` AUR helper) |
| Debian | `debian:trixie` |
| Fedora | `fedora:44` |
| Ubuntu | `ubuntu:26.04` |

Each image has a minimal toolchain (git, curl, sudo, openssh, Firefox), a passwordless `dev` sudo user, and codehalter in `~/.local/bin`. Languages are added per project when needed. The `devcontainer.json`:

1. mounts `~/.config/codehalter/settings.toml` read-only. The file is mounted rather than its folder, so a symlinked `settings.toml` works. It must exist on the host; `install.sh`, the scaffold and `--cli` create an empty one:

   ```json
   "source=${localEnv:HOME}/.config/codehalter/settings.toml,target=/home/dev/.config/codehalter/settings.toml,type=bind,readonly"
   ```

2. sets `DEVCONTAINER=true`, so codehalter knows that it runs in a container.
3. adds `host.docker.internal`, so the container reaches services on the host. If your LLM server runs there, use `server = "http://host.docker.internal:8080"`.

The scaffold then asks about three optional mounts:

- **Read-only `.git`**: a hard guarantee instead of an instruction. The agent then gives you the commit command to run yourself.
- **`~/.gitconfig`** (read-only): git in the container uses your name, email and signing key.
- **Host SSH agent**: `git push` and `ssh` can use your keys. This gives the container every key loaded in your agent.

For an existing devcontainer, copy the mounts above into its `devcontainer.json` and run the install command in its image.

**Commits.** When you ask for one, the agent writes the message to `.codehalter/.git_commit` and runs `git commit -F .codehalter/.git_commit`, and `git push` if you asked for it. Where `.git` is read-only or the push has no key, it gives you the command instead. `.codehalter/` is gitignored on first use.

## How it works

1. The editor starts `codehalter` and talks JSON-RPC 2.0 over stdio.
2. At session start it probes the model, builds the system prompt from the prompts, the skills and `AGENT.md`, warms the server's cache and reports what the container is missing.
3. Each prompt goes through these phases:
   - **First step**: answer, do the work, or submit a plan.
   - **Work**: one bounded tool loop per subtask, ending with `respond`. `submit_plan` in the middle revises the remaining subtasks. After 8 rounds with failed tool calls the step is planned again.
   - **Plan**: a pass of its own only after a failure, for the completion check and in `/spec`. Past 6,000 tokens without a plan it is asked to name what blocks it.
   - **Document**: updates the README when the change is user-visible. It is skipped when nothing changed or when the request named the file to change.
4. The conversation is written to `.codehalter/session_<id>.toml` atomically, so a crash leaves the old file or the new one.

**One rendering.** A server caches tokens from the start of the prompt up to the first difference. So codehalter never changes what it already sent: all phases use the same parameters and tools, new skills arrive as messages, and tool calls stay in the history as the model wrote them. Only a new MCP server's tools and a compaction break the cache.

**Thinking goes back to the model.** The server's cache holds a reply with its thinking, so codehalter sends it back (`reasoning_content`) and the next call reads only what is new. A server that refuses the field is asked again without it. Some chat templates leave out the thinking of earlier turns; the server then reads that part again after each new user message, and the log says `prefix cache rewound`.

**Tool calls are not forced** (`tool_choice: "auto"`): a forced call is chosen before the model has weighed what it was just told. A reply without the call a phase needs gets one correction, a plan that cannot be read up to three. Lists that arrive as a string are decoded.

## Glossary

- **Session**: one thread in the editor, saved in `.codehalter/`.
- **Large turn**: one user prompt and everything codehalter does until the `Done` line.
- **Small turn**: one model call plus the results of its tools.
- **Phase**: `plan`, `execute` or `document`.
- **Rendering**: the token sequence the server's chat template makes from messages, tools and parameters.
- **Prefix cache / slot**: the server's memory of one rendering. `parallel = N` gives it N slots.
- **Rewind**: a call for which the server had to read tokens again that it already had. Shown as `CACHE` lines in the session log and on the `Done` line.
- **Compaction**: folding older turns into the summary when the context is full.
- **Turn note**: the structured note about one large turn, the material for the summary.

## Compared to other harnesses

Codehalter borrows the synthetic `respond` tool from [forge](https://github.com/antoinezambelli/forge) and explicit terminal tools from [pi](https://github.com/earendil-works/pi). Surveyed in September 2026:

| Harness | Local models | Editor | Context | Stance |
| --- | --- | --- | --- | --- |
| **codehalter** | llama.cpp router probed per model, slot limits, rewind detector | ACP, and nothing else | On the server's refusal, one note per request | Refuses to run outside a container |
| [opencode](https://github.com/anomalyco/opencode) v2 | Finds Ollama, LM Studio, vLLM | `opencode acp`, own clients | Threshold with reserve, summary with required headings | No language servers or todo tools, no sandbox |
| [pi](https://github.com/earendil-works/pi) | `llama-server` router mode, loads and downloads GGUFs | None: RPC, SDK, extensions | Reserve threshold, fixed-template summary | No MCP, subagents, plan mode or todos on purpose |
| [forge](https://github.com/antoinezambelli/forge) | Reliability proxy for any local server | None: a proxy for other harnesses | Drops nudges, then tool results, then reasoning | One tool, `respond` |
| [hermes-agent](https://github.com/NousResearch/hermes-agent) | Managed llama.cpp, sizes the quant to the GPU | ACP adapter, CLI, desktop | Phased batch compression | Fixed guardrails over prompt wording |
| [Goose](https://goose-docs.ai/docs/gdk/acp/zed/) | Tunes the loop for small open models | Native ACP | Compacts at 80% | YAML recipes, subagents |
| [Crush](https://github.com/charmbracelet/crush) | Finds Ollama, llama.cpp, LM Studio | Third-party bridge | Feeds LSP diagnostics into the context | Still bets on LSP |
| [Claude Code](https://code.claude.com/docs/en/changelog) | None | ACP through an adapter | Auto-compaction | Subagents as the unit of work |
| [Codex CLI](https://learn.chatgpt.com/docs/changelog) | `--oss` with Ollama, LM Studio, MLX | ACP through an external server | Full-history summary at a threshold | `update_plan` off by default |
| [Cline](https://docs.cline.bot/features/focus-chain) / Roo | Any OpenAI-compatible endpoint | VS Code extension | A todo list repeated every few messages | Weak models need a visible task list |
| [Aider](https://aider.chat/HISTORY.html) | Any endpoint | None | Repo map | One model plans, a cheaper one edits |

**What codehalter adds:** a scaffolded devcontainer, writes limited by the kernel, `/spec` with completion tied to a passing test, a pipeline of plan, verified steps and documentation, and web tools without an API key.

**What it does not have:** subagents, language servers and an embedding index (left out on purpose), session branching, provider-specific adapters, a plugin system, and search across past sessions.

## Credits

- [forge](https://github.com/antoinezambelli/forge) by Antoine Zambelli: the synthetic `respond` tool
- [pi/coding-agent](https://github.com/earendil-works/pi/tree/main/packages/coding-agent) by earendil-works: explicit terminal tools
- Code harness idea exchanging with Clemens
