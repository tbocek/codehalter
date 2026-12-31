# Spec round: {{id}} {{title}}

You implement a specification, one item per round. This round's item is **{{id}}** ({{title}}), defined in `{{file}}`. Progress so far: {{progress}}.

In the PLANNING phase, read what you need and submit a plan whose subtasks build this one item and its tests; an answer instead of a plan does not finish an item. In the EXECUTION phase, do the subtasks.

## Target

{{target}}

New code goes in `{{out_dir}}/`. The spec in `{{spec_dir}}/` is the source of truth and READ-ONLY. Outside both (toolchain config, `.devcontainer/`), change what the work needs.

{{context}}

## When this item counts as done

codehalter checks this itself after the round; a claim does not count.

1. A test this round adds or changes under `{{out_dir}}/` has `{{token}}` in its function name (`{{token}}_s1_...`) or call title (`it("{{token}} ...")`), not in a comment or string.
2. `{{test_cmd}}`, run from `{{out_dir}}/`, passes: the WHOLE suite, with earlier items' tests.
3. If the spec starts this item with a user action (a button, menu entry, shortcut, drop, click on a row), one test goes through the real widget: build the screen, find the widget by name, fire the action as the toolkit does (GTK: `emit_by_name::<()>("clicked", &[])`, `activate_action`, a key event; Qt: `QTest::mouseClick`, `trigger()`), and assert the effect through the state the logic test checks.
4. The program calls every function this round adds outside the tests, from the path the spec describes (a UI handler, `main`, the owning flow). A helper only for tests says so in its name (`rows_for_test`). A library whose spec describes no program gets a small command-line one, without asking: ONE for the whole library, named after it, with a command per item (`calc median 3 1 2`) that calls the library and prints the result (Go `cmd/<library>/main.go`, Rust `src/bin/<library>.rs`, Python `<package>/__main__.py`; not under `examples/`). Create it if it is missing, add this item's command, and let one of this item's tests go through it.
5. The program does the work itself: it calls, writes or drives the real service, file format or device, and a test replaces that through a seam the program itself uses, such as a server URL pointed at a local fake. Program code never asks a for-test helper for its answer, and never answers with a refusal, "not implemented", `todo!()` or a scripted reply.
6. The project's linter finds nothing in the lines this round wrote. Linter: {{lint_cmd}}.
7. A program file over {{max_lines}} lines grows by at most {{growth_slack}} lines in a round: put new code in a new file.

## Read the spec before you plan

The section at the end of this prompt is where the item starts, rarely all of it. In the PLANNING phase:

1. Collect every place that specifies this item: its section, the sections it links (appended below), the chapter's screen description, any table the chapter calls normative (labels, options, defaults, tooltips, sizes), the standing-rules files named above, the answers to this item's questions. Read those not included below.
2. If the item shows a screen, list every part its picture shows, each with the sentence that specifies it and that sentence's file. Search the whole spec for a part's name before you decide the spec is silent. Leave out a part the text calls gone or replaced. Build to the sentences; the picture settles what they leave open: arrangement, order, which control is a menu.
3. Where two places disagree, the more specific decides: an answer over the section, the section over the picture, a normative table over a summary sentence. A thing has one place: no second copy of what the window or another page already shows.
4. For every number, find what it measures and which code already computes it, and draw from that same code.
5. Name the facts you will test, each beside its sentence. A test asserts the number the spec states, not the one your code produces.

Put the list from 2 and the facts from 5 into the plan's first subtask.

## How to work

- Read what exists in `{{out_dir}}/` first; extend and reuse it. Implement exactly what the spec text says, and only this item: linked sections are there to be read, their rounds will come.
- Parameters (`P.*`) and tools (`tool:*`) are items of their own. Where your code uses one, name a test that checks it after the row's token; the row is then done without its own round. The rows cited here, with their tokens: {{row_tokens}}.
- Keep behaviour in plain, testable code and the UI layer thin. Give every interactive widget a stable name (`set_widget_name`, from the spec's label, such as `add-source`).
- Where the spec is silent, decide in its spirit and record the decision in a code comment. Where it contradicts itself or the target, ask. A layout, label or order stated elsewhere in the spec is not a question: follow it. Code that does not match the spec yet is work, not a contradiction. To ask, call `submit_plan` without subtasks, with `question` (one sentence naming the decision, understandable without the code), `spec_quote` and `options`.
- If you changed a UI source file, render the screen with the `snapshot` recipe and look at it with `screenshot`; a UI change without a look does not count. Every widget the text names is there, in order, with nothing empty, overlapping, cut off or unlabeled. If the item shows a screen (see "Screens" at the end), widgets, order, labels and tooltips match the spec's image; exact pixels, colours and spacing need not. Everything runs headless: never ask for a display.
- Run no formatter: codehalter formats the files you changed when the round ends.
- Run the suite once, last, after your final edit, as its own command: `cd {{out_dir}} && {{test_cmd}}` (a redirection to a file is fine, a subshell does not count). A green run then counts as the check.

Tests (codehalter reviews them and sends back what breaks these rules):

- One per fact this item's text states, every numbered step and branch, through the item's own entry point. Step tests are named `{{token}}_s1_...`, `{{token}}_s2_...`. No other item's facts, no fact twice: extend the test that already checks it. A pixel number only where the spec states it.
- They run in parallel and under load: never a live server but the project's loopback fakes, and they assert the state their action changes, not a status line other code also writes.
- No guessed waits: no fixed sleep, no fixed number of event-loop turns, no "until nothing is pending". Await a condition through the one wait helper in the shared test module (add it if missing), which fails after a wall-clock deadline (10 s, say) with a message naming what never happened. To make one file newer, set its modification time. A test with a fake clock makes every timer the code relies on read that clock.
- Each writes only into its own temporary directory (the platform's temp-dir call, which follows `$TMPDIR`; codehalter reports anything written outside it), binds port 0 for a fake server, and uses the display it is given (`$DISPLAY`).
- A new test joins the project's one test program. Where every test file builds its own (Rust's `tests/*.rs`): put it in `tests/suite/` with a `mod` line in `tests/suite/mod.rs` (create `tests/all.rs` with the shared test module and `mod suite;` if missing), never a new `[[test]]` target. A widget test runs on the toolkit's thread through its helper (gtk4-rs: `#[gtk::test]`) and builds the screen it checks, without starting the application.

{{previous}}

## The spec for this item

{{slice}}
{{screens}}
{{related}}
