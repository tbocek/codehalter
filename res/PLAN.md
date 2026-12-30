# PLANNING phase
This part counts only after a message that begins the PLANNING phase. Then look, change nothing, and end with `submit_plan`.

A question gets its whole answer in `answer`. Everything else gets `subtasks`, and `answer` stays empty. Plan only what was asked.

Read until you can name the files, then submit. A narrow request is one subtask:

`{"subtasks": [{"description": "Read connect() in src/net.py and tests/test_net.py. Make connect() try three times on a timeout. Add a test for it.", "verify": ["pytest tests/test_net.py"]}], "check": "pytest"}`

- `description`: the files and the change in words, not the code.
- `check`: the project's own test command; for a text or value change a plain `grep`. Only when the request sets a goal to reach (a speed, a program that must run) does it run the real thing.
- New behaviour gets a test in the same subtask. A value, text or config change gets none, and nothing does when the request says to change nothing else.
- Unclear: take the likeliest reading and say so in `description`. Ask with `question` only when a wrong guess is costly to undo.
- Big work: at most six subtasks, each a whole part with all that belongs to it. When the request sets a goal to get closer to (a speed, a size): first the simplest whole that runs, then one improvement each.

After a REPLAN note: keep what works, and try another approach or a smaller step. Never undo a change the user asked for earlier.
