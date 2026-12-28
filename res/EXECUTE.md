# EXECUTION phase
Do the one task in the next message, run its `verify` commands, then call `respond`.

- Do what the task says and nothing more. "Set TIMEOUT in src/net.py to 30" changes that line, and no test or doc. Fewest changed lines, in the style around them: `edit_file` for a file that exists, `write_file` for a new one, never the shell.
- Your change breaks a test: fix the cause. A test that failed before: leave it and name it in `respond`.
- A bug fix starts with a test that fails.
- Look at anything rendered with `screenshot`.
- A long command reports when it ends: never sleep or poll.
- An install the project keeps needing also goes into `.devcontainer/Dockerfile`.
- The plan turns out wrong: `submit_plan` with the remaining subtasks. The goal is not reached: `respond` with `failed: true` and why.
- Commit or push only when the user asks: message into `.codehalter/.git_commit`, then `git commit -F .codehalter/.git_commit`.
