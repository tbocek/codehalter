package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

// discoverSandbox registers run_command only inside a container, which is the
// sandbox; devcontainers are expected to bind-mount .git read-only.
func (a *agent) discoverSandbox() {
	if containerKind() == "" {
		slog.Info("run_command: not registered (not inside a container)")
		return
	}

	a.tools.add(Tool{Def: define("run_command",
		"Run a shell command with bash: builds, tests, installs, git. Files are read with `read_file` and changed with `edit_file` and `write_file`, not here. After 30 seconds it goes on as a background job; its exit code and last output arrive by themselves before your next step. Never `sleep` or poll for it: do other work, or call `respond` saying you wait. Known to take over two minutes: `run_background`. Never ends (dev server, watcher): `run_server`. No trailing `&`. Long output keeps its start and end, so no `head` or `tail`.",
		[]string{"command"}, map[string]any{
			"command":    prop("string", ""),
			"wake_after": prop("integer", "Seconds: if it still runs at this age, wake me once with the end of its log."),
		}), Execute: runCmdExecute})

	a.tools.add(Tool{Def: define("run_background",
		"Like `run_command`, for a command known to take over two minutes (a full test suite, a long build): returns at once with its pid and log path. One with almost no CPU and no output for 5 minutes is stopped as stuck.",
		[]string{"command"}, map[string]any{
			"command":    prop("string", ""),
			"wake_after": prop("integer", "As in `run_command`."),
		}), Execute: runBackgroundExecute})

	a.tools.add(Tool{Def: define("run_server",
		"Start a process that never ends on its own: a dev server, a watcher, a fake service for a check. It runs until `{\"stop\": <job id>}` or the end of the session. No trailing `&`.",
		nil, map[string]any{
			"command": prop("string", "Such as `npm run dev`."),
			"port":    prop("integer", "The port it listens on: returns once it accepts connections, up to 60 s."),
			"stop":    prop("integer", "Instead of command: the job id to stop."),
		}), Execute: runServerExecute})
}

// sleepCmdRe matches a line that starts with `sleep` (optionally after `cd`); a
// sleep later in the line is not a wait for a job.
var sleepCmdRe = regexp.MustCompile(`^\s*(?:cd [^;&|\n]*[;&|\n][;&|\s]*)?sleep(?: |\s*$)`)

// processPollRe finds a loop whose condition asks about a process, the shape of a
// hand-made wait: `while pgrep -f x; do sleep 5; done`, `until ! kill -0 $pid; ...`.
var processPollRe = regexp.MustCompile(`\b(?:while|until)\b[^;\n]*?(?:\bpgrep\b|\bpidof\b|\bps\b|\bkill\s+-0\b|/proc/)`)

// pgrepRe finds `pgrep FLAGS PATTERN` and `pkill FLAGS PATTERN`: group 1 the flags
// (`-f`, `-af`, `-a -f`), then the pattern quoted or bare.
var pgrepRe = regexp.MustCompile(`\b(?:pgrep|pkill)((?:\s+-\w+)+)\s+(?:"([^"]*)"|'([^']*)'|([^\s;|&)]+))`)

// readOnlyTools only read files or print; git and find are checked further below.
var readOnlyTools = map[string]bool{
	"cat": true, "head": true, "tail": true, "sed": true, "awk": true, "grep": true, "egrep": true,
	"fgrep": true, "rg": true, "nl": true, "wc": true, "ls": true, "find": true, "git": true,
	"tree": true, "stat": true, "diff": true, "sort": true, "uniq": true, "cut": true, "tr": true,
	"cd": false, "echo": false, "printf": false, "pwd": false, "true": false,
}

var readOnlyGit = map[string]bool{
	"log": true, "show": true, "diff": true, "status": true, "ls-files": true, "grep": true,
	"blame": true, "rev-parse": true, "shortlog": true, "cat-file": true, "ls-tree": true,
}

// unquoted blanks each quoted span to a pair of quotes and an escaped character to _, so a
// separator, a > or a flag inside an argument is not seen as one.
func unquoted(cmd string) string {
	var b strings.Builder
	var quote byte
	for i := 0; i < len(cmd); i++ {
		c := cmd[i]
		switch {
		case c == '\\' && quote == 0:
			i++
			b.WriteByte('_')
		case c == '\\' && quote == '"':
			i++
		case quote != 0:
			if c == quote {
				quote = 0
				b.WriteString("''")
			}
		case c == '\'' || c == '"':
			quote = c
		default:
			b.WriteByte(c)
		}
	}
	return b.String()
}

// segmentRe: the commands of an unquoted line, split at ; && || | & and newlines; the & of a
// redirect (2>&1, &>f) joins.
var segmentRe = regexp.MustCompile(`(?:>&|&>|[^;&|\n])+`)

// awkWritesRe: an awk program that runs a command or prints into a file or a pipe.
var awkWritesRe = regexp.MustCompile(`system\(|\bprintf?\b[^;}]*(?:>|\|)\s*"`)

// onlyReads: every segment is a file read, a search or a print, and nothing is
// written. Such a command is served whole up to liveExemptCap, not clipped to head and tail.
func onlyReads(cmd string) bool {
	if strings.Contains(cmd, "$(") || strings.Contains(cmd, "`") || strings.Contains(cmd, "<<") {
		return false
	}
	reads := false
	for _, seg := range segmentRe.FindAllString(unquoted(cmd), -1) {
		fields := strings.Fields(seg)
		if len(fields) == 0 {
			continue
		}
		tool := fields[0]
		reader, known := readOnlyTools[tool]
		if !known {
			return false
		}
		reads = reads || reader
		sub := ""
		for i, f := range fields[1:] {
			switch {
			case strings.Contains(f, ">") && f != "2>&1" && f != "2>/dev/null" && f != ">/dev/null" && f != "&>/dev/null":
				return false
			case tool == "sed" && (strings.HasPrefix(f, "--in-place") || !strings.HasPrefix(f, "--") && strings.HasPrefix(f, "-") && strings.Contains(f, "i")),
				tool == "awk" && f == "-i",
				tool == "find" && (strings.HasPrefix(f, "-exec") || strings.HasPrefix(f, "-ok") || strings.HasPrefix(f, "-fprint") || f == "-fls" || f == "-delete"),
				tool == "sort" && (strings.HasPrefix(f, "--output") || !strings.HasPrefix(f, "--") && strings.HasPrefix(f, "-") && strings.Contains(f, "o")),
				tool == "tree" && f == "-o",
				strings.HasPrefix(f, "--output"):
				return false
			case tool == "git" && sub == "" && !strings.HasPrefix(f, "-") && (i == 0 || fields[i] != "-C" && fields[i] != "-c"):
				sub = f
			}
		}
		if tool == "git" && !readOnlyGit[sub] || tool == "awk" && awkWritesRe.MatchString(cmd) {
			return false
		}
		// `uniq in out` writes its second name.
		if tool == "uniq" && len(slices.DeleteFunc(slices.Clone(fields[1:]), func(f string) bool { return strings.HasPrefix(f, "-") })) > 1 {
			return false
		}
	}
	return reads
}

// cmdOutputCap bounds what run_command returns; the terminal itself keeps up to
// terminalOutputLimit. A var so tests can shrink it.
var cmdOutputCap = 64 * 1024

// cmdHandoverWait is when run_command hands a still-running command to the
// background; nothing is killed. 99 of 100 commands end within 30 seconds, and the longer
// ones were mostly a program in an endless loop, stopped by the model as soon as it was told:
// at two minutes each that took 4 to 8 of the 45 minutes a compressor had. A var so tests can shorten it.
var cmdHandoverWait = 30 * time.Second

// boundedCapture keeps the first quarter and the last three quarters; the byte
// cuts may split a rune, which ToValidUTF8 drops.
func boundedCapture(out string) string {
	if len(out) <= cmdOutputCap {
		return out
	}
	head := cmdOutputCap / 4
	tail := cmdOutputCap - head
	return strings.ToValidUTF8(out[:head], "") +
		fmt.Sprintf("\n[... %d bytes omitted ...]\n", len(out)-head-tail) +
		strings.ToValidUTF8(out[len(out)-tail:], "")
}

func runCmdExecute(ctx context.Context, a *agent, sid string, rawArgs string) (string, bool) {
	job, refusal := a.launchJob(ctx, sid, rawArgs, jobHandedOver)
	if job == nil {
		return refusal, false
	}
	hint := func() string {
		note, told := toolHints(job.cmdStr)
		if told != "" {
			a.say(ctx, sid, told+"\n")
		}
		return note
	}

	select {
	case res := <-job.exited:
		out, oerr := a.terminalOutput(ctx, sid, job.terminalId)
		idle := a.idleProcessors(job, false)
		a.endJob(job)
		if res.err != nil {
			// -1 tells "never got to finish" apart from a real exit 1.
			a.FailToolCall(ctx, sid, job.tcId, res.err.Error())
			return fmt.Sprintf("exit -1\n\n%s\n[terminal error: %s]\n", boundedCapture(out), res.err), false
		}
		if oerr != nil {
			slog.Debug("run_command: output read failed", "job", job.id, "err", oerr)
		}
		// A non-zero exit is data, not failure, so failed stays false.
		exitCode := res.exit.code()
		a.retitleToolCall(ctx, sid, job.tcId, fmt.Sprintf("Run: %s (exit %d)", job.cmdStr, exitCode), "completed")
		denied := ""
		if canConfine() && !installsOnly(job.cmdStr) {
			denied = deniedNote(out)
		}
		return fmt.Sprintf("exit %d\n\n%s", exitCode, boundedCapture(out)) + denied + idle + hint(), false
	case <-ctx.Done():
		out, oerr := a.terminalOutput(context.Background(), sid, job.terminalId)
		if oerr != nil {
			slog.Debug("run_command: output read after cancel failed", "job", job.id, "err", oerr)
		}
		a.killJob(job)
		a.endJob(job)
		a.FailToolCall(ctx, sid, job.tcId, ctx.Err().Error())
		return fmt.Sprintf("exit -1\n\n%s\n[terminal error: %s]\n", boundedCapture(out), ctx.Err()), false
	case <-time.After(cmdHandoverWait):
	}

	waited := humanDuration(cmdHandoverWait.Milliseconds())
	idle := a.idleProcessors(job, true) // before the handover, which starts the job's watcher
	notice := a.jobNotice(job, "still running after "+waited+", now")
	a.retitleToolCall(ctx, sid, job.tcId, fmt.Sprintf("Run: %s (still running after %s, continues as job %d)", job.cmdStr, waited, job.id), "in_progress")
	return hint() + "\n" + notice + idle, false
}

// toolHints returns (note for the model, chat line for the user). There are
// deliberately no notes after grep or sed reads: the executor ignored them.
func toolHints(cmd string) (string, string) {
	if note, told := bgSleepHint(cmd); note != "" {
		return note, told
	}
	target, ok := scriptEditTarget(cmd)
	if !ok {
		return "", ""
	}
	return "\n[codehalter: that script edited " + target + ". " + scriptEditPreview(cmd, target) +
			" edit_file checks that old_text (or start) matches exactly one place, applies the change, shows the user a diff, and answers `file written successfully` or says exactly why not; a script does none of that. Use edit_file for the next change.]",
		"💡 told the model: edit_file instead of a script on " + target
}

var pyReplaceRe = regexp.MustCompile(`\.replace\(\s*(` + pyStr + `)\s*,\s*(` + pyStr + `)\s*[,)]`)

const pyStr = `"""(?s:.*?)"""|'''(?s:.*?)'''|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'`

func scriptEditPreview(cmd, target string) string {
	ms := pyReplaceRe.FindAllStringSubmatch(cmd, -1)
	if len(ms) == 0 {
		return fmt.Sprintf("edit_file does the same as a block: {\"path\": %q, \"start\": \"<fragment of the block's first line>\", \"end\": \"<fragment of its last line>\", \"new_text\": \"<the new block>\"}, or several changes at once as {\"path\": %q, \"edits\": [...]}.", target, target)
	}
	// quote decodes a Python literal well enough for a preview, not exactly.
	quote := func(lit string) string {
		s := lit
		switch {
		case len(lit) >= 6 && (strings.HasPrefix(lit, `"""`) && strings.HasSuffix(lit, `"""`) || strings.HasPrefix(lit, `'''`) && strings.HasSuffix(lit, `'''`)):
			s = lit[3 : len(lit)-3]
		case len(lit) >= 2:
			s = strings.NewReplacer(`\n`, "\n", `\t`, "\t", `\"`, `"`, `\'`, `'`, `\\`, `\`).Replace(lit[1 : len(lit)-1])
		}
		b, _ := json.Marshal(truncate(s, 160))
		return string(b)
	}
	pair := fmt.Sprintf(`"old_text": %s, "new_text": %s`, quote(ms[0][1]), quote(ms[0][2]))
	if len(ms) == 1 {
		return fmt.Sprintf(`Its replace is exactly this edit_file call: {"path": %q, %s}.`, target, pair)
	}
	return fmt.Sprintf(`Its %d replaces are ONE edit_file call with an edits list: {"path": %q, "edits": [{%s}, ...the others likewise]}.`, len(ms), target, pair)
}

// A Python heredoc or -c that splices a file and writes it back. Scripts that
// only compute or generate get no note.
var (
	scriptEditRe   = regexp.MustCompile(`python3?\s+(-\s*<<|-c\b)`)
	scriptSpliceRe = regexp.MustCompile(`\.replace\(|\.index\(|\.find\(`)
	scriptWriteRe  = regexp.MustCompile(`open\([^)]*['"][wa]\+?['"]|\.write_text\(`)
	scriptPathRe   = regexp.MustCompile(`['"]([\w./-]+\.(rs|go|py|ts|tsx|js|jsx|c|cc|cpp|h|hpp|java|kt|swift|rb|vue|svelte|css|scss|html|toml|yaml|yml|md))['"]`)
)

func scriptEditTarget(cmd string) (string, bool) {
	if !scriptEditRe.MatchString(cmd) || !scriptSpliceRe.MatchString(cmd) || !scriptWriteRe.MatchString(cmd) {
		return "", false
	}
	if m := scriptPathRe.FindStringSubmatch(cmd); m != nil {
		return m[1], true
	}
	return "", false
}

func wrongToolHint(args toolArgs) string {
	switch {
	case args.has("reads") || args.has("symbol") || (args.has("path") && (args.has("line") || args.has("limit"))):
		return ": these arguments read a file, and run_command takes a `command`: {\"command\": \"sed -n '120,180p' src/cut.rs\"}."
	case args.has("edits") || args.has("old_text") || args.has("start"):
		return ": these arguments are edit_file's. Call edit_file with them, not run_command."
	}
	return ""
}

// bgSleepRe finds `cmd & sleep N` inside a longer line, which sleepCmdRe does
// not see. Group 1 is a backgrounded (subshell), group 2 the seconds.
var bgSleepRe = regexp.MustCompile(`(?:\(([^()]*)\)\s*&|(?:^|[^&])&)\s*(?:;\s*)?sleep\s+(\d+)`)

func bgSleepHint(cmd string) (string, string) {
	m := bgSleepRe.FindStringSubmatch(cmd)
	if m == nil {
		return "", ""
	}
	job := strings.TrimSpace(m[1])
	if job == "" {
		job = "<the command you put in the background>"
	}
	return "\n[codehalter: that line put a command in the background with `&` and slept " + m[2] + " s to wait for it, which is a guess, and what still ran when the line ended was stopped. " +
			"run_background does it properly, and tells you the exit code and the last output the moment it finishes, with nothing to poll: {\"command\": " + strconv.Quote(job) + "}" +
			" (add \"wake_after\": seconds only if you want a look before it finishes). Meanwhile do other work, or call `respond` saying you are waiting. A server goes to `run_server`.]",
		"💡 told the model: run_background instead of `& sleep`"
}
