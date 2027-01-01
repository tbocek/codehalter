package main

import (
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// maxReplans caps the replans of one turn, maxSameFailure the times one failure may
// come back: planning again after the third time has not changed the outcome.
const (
	maxReplans     = 5
	maxSameFailure = 3
)

// completionCheckMark opens the question the planner gets before "Done". A plan that
// arrived with one of its five subtasks ended a turn after three minutes on "Next step
// (not yet done)", and an executor that wrote "Task 3 was not completed" without `failed`
// ended another. No count ends the asking: an open-ended request ("as well as possible")
// is worked on while the planner can tie more work to the request's own words, the work
// is not what an earlier check already named, and one of the last maxIdleRounds rounds changed
// something.
const completionCheckMark = "COMPLETION CHECK"

// maxIdleRounds is how many rounds of remaining work in a row may change no file. It is the
// number of ideas the completion check asks for: with fewer the last one is never tried.
const maxIdleRounds = 3

// The first check quotes the request and its rules in full, and so does one after a compaction
// took them out of the history. Later ones point there: in a turn of 26 rounds the copies were
// a third of the context.
//
// It asks for a try of its own because the executor's tests share the executor's mistake:
// asked only to read the request again, the planner said "done" over 12 of 17 unfinished
// results, and over none with this wording. "Name the proof for each part" reran the known tests.
//
// The rule for a request without an end puts the user's words first. It said that one round
// without a gain is enough, and runs told to "keep improving until the session ends" quoted that
// sentence and stopped after a third of their time, once after a round of tests only. worked is
// there because a model has no clock: "for 2 hours" means nothing without it.
//
// The sentence on limits: a run measured mixed and random data, guessed 18 s for plain text, and
// lost its best result to a file that took 71 s of the 58 the request allowed.
func (s *Session) completionCheckText(request string, worked time.Duration) string {
	clock := fmt.Sprintf("You have worked on it for %d minutes (not a limit).", int(worked.Minutes()))
	quote := "<request>\n" + request + "\n</request>"
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.Messages[min(s.turnStartIdx, len(s.Messages)):] {
		if m.Role == "user" && strings.Contains(m.Content, quote) {
			return completionCheckMark + ": every subtask of this round passed. Decide again by the <request> and the rules of the first " + completionCheckMark + " above: `submit_plan` with the `subtasks` still needed and their `request_quote`, or no subtasks and `answer` set to \"done\". " + clock
		}
	}
	return completionCheckMark + ": every subtask passed and the turn is about to end. The user's request, word for word:\n\n" + quote + "\n\n" +
		"Read it once more. Before you decide, use the result once yourself with `run_command` (a page: with `screenshot`), the way the user will, on something no test or earlier command has tried: the case most likely to be wrong. What the executor says is no proof.\n" +
		"If the request sets a limit (time, memory, size), measure every kind of input at full size, do not estimate. Run at most as many at a time as this machine has processors and memory for, fewer if the program uses several processors itself. If one is over the limit, run it once more alone.\n" +
		"- Something the request asks for is not done, or the executor named work as not done, not completed or a next step: call `submit_plan` with the `subtasks` for exactly that, without redoing what is done, and with `request_quote`: the words of the request this work serves, copied exactly. codehalter checks that they are there. Name all that is missing now, in one plan: a round for each part costs far more than the part.\n" +
		"- The request sets no end. " + clock + " If it says to go on until it is stopped or for a time (\"until the session ends\", \"for 2 hours\"), never answer \"done\" before that: plan the next improvement. If it asks for the best result (\"as small as possible\"), it is fulfilled only when three different ideas in a row brought no gain, each measured on the user's real data; tests and clean-up are not ideas. When small changes stop helping, plan a different approach, not another small change.\n" +
		"- The request is fulfilled, and your own try shows it: call `submit_plan` with no subtasks and `answer` set to \"done\".\n" +
		"Plan nothing the request does not ask for: work with no words of the request behind it is not run."
}

// smallChange is how many changed lines the short completion check stands for.
const smallChange = 4

// shellTestRe is the shell's own `test`, and a file a command writes to: neither runs a test.
var shellTestRe = regexp.MustCompile(`(?:^|[;&|(!\n]|\b(?:if|then|do|while|until)\b)\s*test\s|>+\s*\S+`)

// brokenRe and passedRe read a test run whose exit status another command hides (`; echo`, a pipe).
var (
	brokenRe = regexp.MustCompile(`(?i)fail|error|panic|exit[ =:]*[1-9]|status[ =:]*[1-9]`)
	passedRe = regexp.MustCompile(`(?im)^ok\b|\bpass(?:ed)?\b|\bexit[ =:]*0\b|\bstatus[ =:]*0\b`)
)

// passedTest is the last test run after the last edit, "" when there was none or it cannot be told
// to have passed, and when a command changed the project, since only edits are known line by line.
func passedTest(uses []ToolUse) string {
	cmd := ""
	for _, u := range uses {
		switch {
		case wroteFile(u.Name, u.Output):
			cmd = ""
		case u.Changed:
			return ""
		case u.Name == "run_command":
			c := parseArgs(u.Input).str("command")
			if !testRunRe.MatchString(shellTestRe.ReplaceAllString(c, " ")) || onlyReads(c) {
				continue
			}
			cmd = ""
			out, ok := strings.CutPrefix(u.Output, "exit 0")
			if ok && (!strings.ContainsAny(c, "|;\n") || passedRe.MatchString(out) && !brokenRe.MatchString(out)) {
				cmd = c
			}
		}
	}
	return cmd
}

// changedLines cuts what two versions of a file share at both ends.
func changedLines(before, after string) (was, now []string) {
	was, now = strings.Split(before, "\n"), strings.Split(after, "\n")
	for len(was) > 0 && len(now) > 0 && was[0] == now[0] {
		was, now = was[1:], now[1:]
	}
	for len(was) > 0 && len(now) > 0 && was[len(was)-1] == now[len(now)-1] {
		was, now = was[:len(was)-1], now[:len(now)-1]
	}
	return was, now
}

// shortCheckText is the completion check for a small change that a test run followed: it holds the
// request and all that changed, and asks only whether something is missing. "" when the full one is
// due. In 17 small tasks the full check was 40% of all that was written, and for changes this small
// it found something to do in 1 run of 25.
func (s *Session) shortCheckText(request string, uses []ToolUse) string {
	test := passedTest(uses)
	if test == "" {
		return ""
	}
	s.rt.mu.Lock()
	edits := slices.Clone(s.rt.edits)
	s.rt.mu.Unlock()
	var b strings.Builder
	n := 0
	for _, e := range edits {
		was, now := changedLines(e.before, e.after)
		if n += max(len(was), len(now)); e.before == "" || n > smallChange {
			return ""
		}
		fmt.Fprintf(&b, "\n%s\n", e.path)
		for _, l := range was {
			b.WriteString("- " + l + "\n")
		}
		for _, l := range now {
			b.WriteString("+ " + l + "\n")
		}
	}
	if n == 0 {
		return ""
	}
	return completionCheckMark + ": the change is small, and `" + truncate(test, 200) + "` passed after it. Decide from what stands here, with `submit_plan` as your only call. The user's request, word for word:\n\n" + request + "\n\nAll that changed:\n" + b.String() + "\n" +
		"- Nothing the request asks for is missing: `submit_plan` with no subtasks and `answer` set to \"done\".\n" +
		"- Something it asks for is missing or wrong: `submit_plan` with the `subtasks` for exactly that, and with `request_quote`: the words of the request this work serves, copied exactly."
}

const completionQuoteCorrective = completionCheckMark + ": your `request_quote` is not in the user's request, so the subtasks were not run. Call `submit_plan` again: the same subtasks with `request_quote` copied exactly from the request (at least three words in a row), or no subtasks and `answer` set to \"done\" if the request does not ask for this work."

const completionVerdictCorrective = completionCheckMark + ": your `submit_plan` had no subtasks and its `answer` was not \"done\", so it decided nothing; `answer` is not a place for notes or for what you will do next. Look first with your tools if you need to, then call `submit_plan` once more: the `subtasks` for what the request still asks for, with `request_quote`, or no subtasks and `answer` set to exactly \"done\"."

const checkMissingText = "[codehalter] Your plan has several subtasks and no `check`. Call `submit_plan` again with the same subtasks and `check`: " +
	"ONE shell command that exits 0 only when the project works as the request asks, run the way the result will be used, and non-zero otherwise. " +
	"The first subtask must leave it passing. If no command can tell (the work changes only text or documents), set `check` to \"none\"."

// saysDone reads the check's verdict: "done", whatever the case, quotes or full stop.
func saysDone(answer string) bool {
	a := strings.ToLower(strings.Trim(strings.TrimSpace(answer), "\"'`.! "))
	rest, ok := strings.CutPrefix(a, "done")
	return ok && (rest == "" || strings.ContainsRune(" .:,\n", rune(rest[0])))
}

// quoteInRequest compares by words and without case, as findSpecQuote does. Fewer than
// three words in a row prove nothing: "the" is in every request.
func quoteInRequest(request, quote string) bool {
	// Punctuation is not part of a word: "possible." in the request is "possible" in a quote.
	words := func(t string) []string {
		return strings.FieldsFunc(strings.ToLower(t), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	}
	q := words(quote)
	r := words(request)
	if len(q) == 0 || len(q) < min(3, len(r)) {
		return false
	}
	return strings.Contains(" "+strings.Join(r, " ")+" ", " "+strings.Join(q, " ")+" ")
}

// maxUpserts caps mid-run submit_plan revisions, separately from maxReplans.
const maxUpserts = 20

// errUserCancelled ends the turn with stopReason "cancelled", not an error.
var errUserCancelled = errors.New("user cancelled")

// readLinkedResource honours a #L<start>-<end> fragment; ok is false for a file
// outside cwd, missing, or not local.
func readLinkedResource(cwd, uri string) (snippet, label string, ok bool) {
	if cwd == "" || uri == "" {
		return "", "", false
	}
	path, frag := parseResourceURI(uri)
	start, end := parseLineRange(frag)
	if path == "" {
		return "", "", false
	}
	clean := filepath.Clean(path)
	if !filepath.IsAbs(clean) {
		clean = filepath.Join(cwd, clean)
	}
	// realInside, not a prefix test: a symlink in the project pointing out of it
	// passes a prefix test.
	if !realInside(clean, cwd) {
		return "", "", false
	}
	data, err := os.ReadFile(clean)
	if err != nil {
		return "", "", false
	}
	base := filepath.Base(clean)
	if start > 0 {
		lines := strings.Split(string(data), "\n")
		if start > len(lines) {
			start = len(lines)
		}
		if end < start || end > len(lines) {
			end = len(lines)
		}
		return strings.Join(lines[start-1:end], "\n"), fmt.Sprintf("%s:%d-%d", base, start, end), true
	}
	s := string(data)
	if len(s) > maxLLMInputBytes {
		s = clipUTF8(s, maxLLMInputBytes) + "\n[... truncated ...]"
	}
	return s, base, true
}

// A non-file URI comes back as its own path, so the caller can still name it.
func parseResourceURI(uri string) (path, frag string) {
	if u, err := url.Parse(uri); err == nil && (u.Scheme == "file" || u.Scheme == "") && u.Path != "" {
		return u.Path, u.Fragment
	}
	path = strings.TrimPrefix(uri, "file://")
	if i := strings.IndexByte(path, '#'); i >= 0 {
		path, frag = path[:i], path[i+1:]
	}
	return path, frag
}

// parseLineRange accepts "L810-845", "810:845", "L810"; 0,0 means the whole file.
func parseLineRange(frag string) (int, int) {
	var nums []int
	for _, m := range digitRunRe.FindAllString(frag, -1) {
		if n, err := strconv.Atoi(m); err == nil {
			nums = append(nums, n)
		}
	}
	switch len(nums) {
	case 0:
		return 0, 0
	case 1:
		return nums[0], nums[0]
	default:
		return nums[0], nums[1]
	}
}

const attachedContext = "\n\n[Attached context from %s]\n```\n%s\n```\n"

// Images are stored by content id, so the wire's base64 never lands in session.toml.
func promptContent(cwd string, blocks []ContentBlock) (text string, images []ImageData) {
	for _, block := range blocks {
		slog.Debug("prompt: content block", "type", block.Type, "uri", block.URI, "hasResource", block.Resource != nil)
		switch block.Type {
		case "text":
			text += block.Text
		case "image":
			bytes, err := base64.StdEncoding.DecodeString(block.Data)
			if err != nil {
				slog.Warn("prompt: skipping image with undecodable base64", "err", err)
				continue
			}
			id, err := storeImage(cwd, block.MimeType, bytes)
			if err != nil {
				slog.Warn("prompt: writing image file failed", "id", id, "err", err)
				continue
			}
			images = append(images, ImageData{ID: id, MimeType: block.MimeType})
		case "resource":
			if block.Resource == nil {
				slog.Debug("prompt: resource block with no embedded resource")
				continue
			}
			label, frag := parseResourceURI(block.Resource.URI)
			switch {
			case label == "":
				label = "attachment"
			case frag != "":
				label += " (" + frag + ")"
			}
			switch {
			case block.Resource.Text != "":
				text += fmt.Sprintf(attachedContext, label, block.Resource.Text)
			case block.Resource.Blob != "":
				text += fmt.Sprintf("\n\n[Attached binary resource %s (%s), not inlined]\n", label, block.Resource.MimeType)
			default:
				if snippet, l, ok := readLinkedResource(cwd, block.Resource.URI); ok {
					text += fmt.Sprintf(attachedContext, l, snippet)
				} else {
					slog.Debug("prompt: empty embedded resource", "uri", block.Resource.URI)
				}
			}
		case "resource_link":
			// Inlined so the model doesn't read-loop hunting for the snippet.
			if snippet, label, ok := readLinkedResource(cwd, block.URI); ok {
				text += fmt.Sprintf(attachedContext, label, snippet)
			} else {
				name := block.Name
				path, _ := parseResourceURI(block.URI)
				if name == "" {
					name = path
				}
				text += fmt.Sprintf("\n\n[Referenced file: %s (%s)]\n", name, path)
			}
		default:
			slog.Debug("prompt: ignoring unsupported content block", "type", block.Type)
		}
	}
	return text, images
}

// All three must end as stopReason "cancelled", never as a JSON-RPC error.
func isCancelled(err error) bool {
	return errors.Is(err, errUserCancelled) ||
		errors.Is(err, context.Canceled) ||
		errors.Is(err, context.DeadlineExceeded)
}

var phaseNames = []string{"Planning", "Executing", "Documenting"}

// phaseEntries: the phases so far, the current one in progress unless done. Its content is
// Zed's status line (phaseStatus); its _meta the CLI's parts.
func phaseEntries(sess *Session, phase int, done bool) []PlanEntry {
	entries := make([]PlanEntry, 0, phase+1)
	for i := 0; i <= phase; i++ {
		e := PlanEntry{Content: phaseNames[i], Priority: "medium", Status: "completed"}
		if i == phase && !done {
			e.Status = "in_progress"
			if sess != nil {
				var meter string
				e.Content, meter = sess.phaseStatus(phase)
				e.Meta = &planMeta{Phase: phaseNames[i], Meter: meter}
			}
		}
		entries = append(entries, e)
	}
	return entries
}

// phaseStatus: "Executing · 67m12s · llm[0] ↑426kb ↓37 tok · 812 pp/s · 51 tg/s", the same as
// the CLI's status row without the context (Zed draws that as its ring), and the meter alone.
func (s *Session) phaseStatus(phase int) (string, string) {
	s.turnMu.Lock()
	start := s.turn.start
	s.turnMu.Unlock()
	s.phaseMu.Lock()
	meter, fn, pp, tg := s.meter, s.meterFn, s.pp, s.tg
	s.phaseMu.Unlock()
	if fn != nil {
		meter = fn()
	}
	parts := []string{phaseNames[phase]}
	if !start.IsZero() {
		parts = append(parts, elapsed(time.Since(start)))
	}
	if meter != "" {
		parts = append(parts, meter)
	}
	if pp > 0 {
		parts = append(parts, strconv.Itoa(int(pp+0.5))+" pp/s")
	}
	if tg > 0 {
		parts = append(parts, strconv.Itoa(int(tg+0.5))+" tg/s")
	}
	return strings.Join(parts, " · "), meter
}

// The tracked phase lets holdTurn's release complete it if the turn exits early. While a
// phase is active one ticker per session sends its status every second, so the time moves
// during a long tool run too; it ends itself once no phase is active.
func (a *agent) sendPhase(ctx context.Context, sid string, phase int, done bool) {
	sess := a.getSession(sid)
	if sess == nil { // closed mid-turn
		a.sendUpdate(ctx, sid, planUpdate{Kind: "plan", Entries: phaseEntries(nil, phase, done)})
		return
	}
	sess.phaseMu.Lock()
	sess.phaseCurrent = phase
	sess.phaseActive = !done
	tick := !done && !sess.phaseTicking
	sess.phaseTicking = sess.phaseTicking || tick
	sess.phaseMu.Unlock()
	a.sendUpdate(ctx, sid, planUpdate{Kind: "plan", Entries: phaseEntries(sess, phase, done)})
	if tick {
		go func() {
			t := time.NewTicker(time.Second)
			defer t.Stop()
			for range t.C {
				sess.phaseMu.Lock()
				active, cur := sess.phaseActive, sess.phaseCurrent
				sess.phaseTicking = active
				sess.phaseMu.Unlock()
				if !active {
					return
				}
				a.sendUpdate(context.Background(), sid, planUpdate{Kind: "plan", Entries: phaseEntries(sess, cur, false)})
			}
		}()
	}
}

// setStatus shows what runs now ("queued", a model call's progress), "" for nothing; a
// no-op when no phase is active, so background calls don't clobber the UI.
func (a *agent) setStatus(ctx context.Context, sid string, meter string) {
	sess := a.getSession(sid)
	if sess == nil {
		return
	}
	sess.phaseMu.Lock()
	sess.meter, sess.meterFn = meter, nil
	active, phase := sess.phaseActive, sess.phaseCurrent
	sess.phaseMu.Unlock()
	if active {
		a.sendUpdate(ctx, sid, planUpdate{Kind: "plan", Entries: phaseEntries(sess, phase, false)})
	}
}

// startStatusMeter makes render the meter the phase ticker shows; stop() takes it away.
func (a *agent) startStatusMeter(ctx context.Context, sid string, render func() string) (stop func()) {
	sess := a.getSession(sid)
	if sess == nil {
		return func() {}
	}
	sess.phaseMu.Lock()
	sess.meterFn = render
	sess.phaseMu.Unlock()
	return func() {
		sess.phaseMu.Lock()
		sess.meterFn = nil
		sess.phaseMu.Unlock()
	}
}

const sessionTitleMax = 60

func deriveTitle(raw string) string {
	var line string
	for _, l := range strings.Split(raw, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			line = l
			break
		}
	}
	line = strings.Join(strings.Fields(line), " ")
	if line == "" || utf8.RuneCountInString(line) <= sessionTitleMax {
		return line
	}
	cut := string([]rune(line)[:sessionTitleMax])
	// Only a nearby word boundary: one long token would otherwise collapse to nothing.
	if i := strings.LastIndex(cut, " "); i > sessionTitleMax/2 {
		cut = cut[:i]
	}
	return strings.TrimRight(cut, " ,.;:-") + "…"
}

// No capability gate: a client without session_info_update ignores the unknown kind.
func (a *agent) setSessionTitle(ctx context.Context, sess *Session, raw string) {
	title := deriveTitle(raw)
	if title == "" || title == sess.Title {
		return
	}
	sess.Title = title
	a.sendUpdate(ctx, sess.ID, sessionInfoUpdate{
		Kind:      "session_info_update",
		Title:     title,
		UpdatedAt: time.Now().UTC().Format(time.RFC3339),
	})
}

func (a *agent) Prompt(ctx context.Context, req PromptRequest) (PromptResponse, error) {
	slog.Debug("Prompt: enter", "sid", req.SessionId, "blocks", len(req.Content))
	sess := a.getSession(req.SessionId)
	if sess == nil {
		return PromptResponse{}, fmt.Errorf("no session found")
	}

	// These gates refuse before the message is stored, so history gets no reply.
	if err := a.abortGate(ctx, req.SessionId); err != nil {
		return PromptResponse{}, err
	}
	// Before the turn is taken and before steering: startup takes the turn for its fix
	// cards, and a prompt steered into that fix turn would end at once, unanswered.
	if waited, err := a.awaitStartup(ctx, sess); err != nil {
		if isCancelled(err) {
			return PromptResponse{StopReason: "cancelled"}, nil
		}
		return PromptResponse{}, err
	} else if waited {
		// Startup may have ended on a problem the abort gate above did not see yet.
		if err := a.abortGate(ctx, req.SessionId); err != nil {
			return PromptResponse{}, err
		}
	}

	if sess.turnRunning() && a.steerRunningTurn(ctx, sess, req.Content) {
		return PromptResponse{StopReason: "end_turn"}, nil
	}

	ctx, release, _ := a.holdTurn(ctx, sess, true)
	detached := false // a /spec loop that outlives Zed's cancel releases the turn itself
	defer func() {
		if !detached {
			release()
		}
	}()

	a.restoreTakenOut(ctx, req.SessionId, sess.Cwd)

	// Seeded before prepareChecks, whose LLM calls need a system prompt.
	isFirstMessage := len(sess.Messages) == 0 && sess.Summary == ""
	if sess.SystemPrompt == "" {
		sysPrompt, err := a.systemPrompt(req.SessionId)
		if err != nil {
			return PromptResponse{}, err
		}
		sess.SystemPrompt = sysPrompt
	}

	// Fix cards are held until after the turn, so an accepted one can't jump
	// ahead of the user's request.
	pendingFixes := sess.takeFixes(a.prepareChecks(ctx, sess, req.SessionId))
	if sess.llmProblem != "" {
		return PromptResponse{}, errors.New("no usable LLM, nothing was run. " + sess.llmProblem)
	}

	userText, images := promptContent(sess.Cwd, req.Content)

	// Before macro expansion, so a slash command titles as the command.
	if isFirstMessage {
		a.setSessionTitle(ctx, sess, userText)
	}

	if name, args := splitMacro(userText); name == "spec" {
		resp, err, d := a.runSpecTurn(ctx, req.SessionId, sess, args, pendingFixes, release)
		detached = d
		return resp, err
	}
	if rendered, stopMsg, handled := a.expandMacro(ctx, req.SessionId, sess.Cwd, userText); handled {
		if stopMsg != "" {
			a.say(ctx, req.SessionId, stopMsg+"\n")
			return PromptResponse{StopReason: "end_turn"}, nil
		}
		userText = rendered
	}

	// Before the message is stored: a refused message must not stay in history.
	if mst := int(a.mainSlotTokens.Load()); mst > 0 {
		estTokens := len(userText) / 4
		triggerTokens := mst * compactTriggerPct / 100
		if estTokens > triggerTokens {
			return PromptResponse{}, fmt.Errorf("message too large: ~%d tokens estimated, exceeds the %d-token compaction trigger (per-slot n_ctx %d × %d%%). Trim the prompt or restart your server with a larger -c N / --max-model-len N", estTokens, triggerTokens, mst, compactTriggerPct)
		}
	}

	// In the first message, not the system prompt, so the summariser drops it later.
	stored := userText
	if isFirstMessage && a.projectIsEmpty() {
		stored = emptyProjectHint + "\n---\n" + userText
	}
	sess.AddUser(stored, images...)
	sess.addOrigin(originChat)
	sess.saveOrLog()

	slog.Info("Prompt", "sid", req.SessionId, "sessions", len(a.sessions))

	if err := a.runTurn(ctx, req.SessionId, true); err != nil {
		if isCancelled(err) {
			slog.Warn("Prompt: turn cancelled", "sid", req.SessionId, "err", err)
			// codehalter sets no foreground deadline, so DeadlineExceeded is the client's.
			msg := "⏹ Turn cancelled: the editor aborted the request (Cancel button, or a client-side timeout while the LLM was busy).\n"
			switch {
			case errors.Is(err, errUserCancelled):
				msg = "⏹ Stopped.\n"
			case errors.Is(err, context.DeadlineExceeded):
				msg = "⏹ Turn cancelled: a deadline was exceeded (client-side timeout).\n"
			}
			// Background ctx: the request's own is already cancelled.
			a.say(context.Background(), req.SessionId, msg)
			return PromptResponse{StopReason: "cancelled"}, nil
		}
		sess.AddAssistant("❌ " + err.Error())
		sess.saveOrLog()
		return PromptResponse{}, err
	}

	// Steering or a job note that came after the final round asked the model is nobody's yet.
	a.drainSteer(ctx, sess)

	slog.Debug("Prompt: draining pre-turn fix cards (post-turn)", "sid", req.SessionId, "fixes", len(pendingFixes))
	a.drainFixes(ctx, req.SessionId, pendingFixes)

	// The stop reason is how the client tells a clean turn from an abort.
	if ctx.Err() != nil {
		return PromptResponse{StopReason: "cancelled"}, nil
	}
	return PromptResponse{StopReason: "end_turn"}, nil
}

// awaitStartup parks a prompt until startup has finished; waited reports that it had to. It
// holds no turn meanwhile: startup takes the turn for its fix cards, so holding it here
// would leave each waiting on the other.
func (a *agent) awaitStartup(ctx context.Context, sess *Session) (waited bool, err error) {
	sid := sess.ID
	startup := a.startupDone()
	if startup == nil {
		slog.Debug("Prompt: indexDone nil, no gate", "sid", sid)
		return false, nil
	}
	select {
	case <-startup:
		slog.Debug("Prompt: indexDone gate passed", "sid", sid)
		return false, nil
	default:
	}
	// In an editor a message sent while startup asks is the user answering past its card.
	// The CLI gives a line typed then to the open question, so a prompt here is a `-p` one,
	// sent before anyone could answer: it waits like any other.
	if a.asking.Load() > 0 && !a.standalone {
		slog.Debug("Prompt: indexDone gate refused (startup is asking)", "sid", sid)
		return false, errors.New("Please answer the pending question above first.")
	}
	a.awaitingStartup.Add(1)
	defer a.awaitingStartup.Add(-1)
	// No turn to cancel yet, so Stop is wired here: it also cancels startup, which would
	// otherwise let this prompt through.
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	defer sess.onCancel(func() { cancel(errUserCancelled) })()
	slog.Debug("Prompt: waiting for startup", "sid", sid)
	a.say(ctx, sid, "⏳ Still setting up; your message runs as soon as that is done.\n")
	select {
	case <-startup:
		// Stop cancels startup too, so both may be ready: the Stop wins.
		if ctx.Err() != nil {
			return true, context.Cause(ctx)
		}
		return true, nil
	case <-ctx.Done():
		return true, context.Cause(ctx)
	}
}

// A prompt typed while a turn runs. Images cannot be queued, and the reply says
// so. False when there was nothing to handle.
func (a *agent) steerRunningTurn(ctx context.Context, sess *Session, content []ContentBlock) bool {
	text, images := promptContent(sess.Cwd, content)
	t := strings.TrimSpace(text)
	const noLoop = "No /spec loop is running in this session.\n"
	switch {
	case t == "/spec stop":
		if sess.specFence() == "" {
			a.say(ctx, sess.ID, noLoop)
		} else if !sess.requestSpecStop() {
			a.say(ctx, sess.ID, "\n⏹ **/spec stops after the round in flight** (its tests and commit finish first). To stop right away, send `/spec abort`.\n")
		}
	case t == "/spec abort":
		if sess.abortSpec() {
			a.say(ctx, sess.ID, "⏹ Aborting /spec now: the round in flight is cut off. What it did so far stays in the project; the next `/spec` continues from it.\n")
		} else {
			a.say(ctx, sess.ID, noLoop)
		}
	case strings.HasPrefix(t, "/spec") && sess.specFence() != "":
		a.say(ctx, sess.ID, "A /spec loop is running. `/spec stop` ends it after the round in flight; then `"+t+"`.\n")
	case t == "":
		return false
	case len(images) > 0:
		sess.addSteer(text)
		a.say(ctx, sess.ID, fmt.Sprintf("↪ Queued your message for the turn in flight (%d image(s) left out, send them once it finishes). Stop the turn to interrupt it instead.\n", len(images)))
	default:
		sess.addSteer(text)
		a.say(ctx, sess.ID, "↪ Queued for the turn in flight, it lands at its next step. Stop the turn to interrupt it instead.\n")
	}
	return true
}

// abortGate also says the abort in chat: Zed keeps the first red box open, so a
// later error alone is invisible.
func (a *agent) abortGate(ctx context.Context, sid string) error {
	a.mu.Lock()
	abort := a.abortReason
	a.mu.Unlock()
	slog.Debug("Prompt: abort gate", "sid", sid, "abortReason", abort)
	if abort == "" {
		return nil
	}
	a.say(ctx, sid, abort+"\n")
	return errors.New(abort)
}

// runTurn is shared by typed prompts and accepted fix cards; the caller presents errors. typed: the
// user wrote the prompt, which the turn's Done line counts as an input.
func (a *agent) runTurn(ctx context.Context, sid string, typed bool) error {
	sess := a.getSession(sid)
	if sess != nil {
		sess.startTurn(time.Now())
		if typed {
			sess.addInput()
		}
		// The 400-recovery's first fold keeps this turn verbatim and folds only
		// the completed turns before it.
		sess.markTurnStart()
	}
	result, err := a.orchestrate(ctx, sid)
	if sess != nil && ctx.Err() == nil {
		a.formatPending(ctx, sess)
	}

	if err != nil {
		return err
	}
	if sess == nil || result.Text == "" {
		return nil
	}
	if r := sess.turnStats(); r.activeMs > 0 {
		if size := int(a.mainSlotTokens.Load()); size > 0 && r.lastPrompt > 0 {
			a.sendUpdate(ctx, sid, usageUpdate{Kind: "usage_update", Used: r.lastPrompt, Size: size})
		}
		// ◷ the turn's time, ⚙ the part spent in tools, ↑ the prompt the server had to read (not the
		// gross total, which re-counts the cached prefix every call), ↓ generated, ≡ model replies, and
		// ⌨ what the user typed or answered, shown only when there was some.
		line := "\n\n✅ Done · ◷ " + humanDuration(r.activeMs)
		if r.toolMs > 0 {
			line += " · ⚙ " + humanDuration(min(r.toolMs, r.activeMs))
		}
		if r.haveServerCache {
			line += " · ↑ " + humanCount(r.evaluatedPrompt)
		} else {
			line += " · ↑ " + humanCount(r.lastPrompt) + " ctx"
		}
		line += " · ↓ " + humanCount(r.completion)
		if r.calls > 0 {
			line += fmt.Sprintf(" · ≡ %d", r.calls)
		}
		if r.inputs > 0 {
			line += fmt.Sprintf(" · ⌨ %d", r.inputs)
		}
		if r.haveServerCache && r.promptMs > 0 && r.evaluatedPrompt > 0 {
			line += " · " + humanRate(r.evaluatedPrompt, r.promptMs) + " pp/s"
		}
		if r.genMs > 0 && r.completion > 0 {
			line += " · " + humanRate(r.completion, r.genMs) + " tg/s"
		}
		// Discarded decode is already inside gen, where it reads as productive.
		if r.wastedCompletion >= wastedCompletionFloor {
			line += fmt.Sprintf(" · %s discarded", humanCount(r.wastedCompletion))
			if r.genMs > 0 && r.completion > 0 {
				line += " (" + humanDuration(r.genMs*int64(r.wastedCompletion)/int64(r.completion)) + ")"
			}
		}
		// Invisible otherwise: the turn still succeeds, just several times slower.
		if r.cacheRewinds > 0 {
			line += fmt.Sprintf("\n\n⚠ Prefix cache rewound %d× (%s re-read). ",
				r.cacheRewinds, humanCount(r.cacheRewound))
			line += "The CACHE lines say which of two causes it was: a gap of minutes means the server dropped an idle " +
				"slot and no setting will fix it, seconds apart means something rewrote the middle of the prompt (a tool " +
				"result that replayed differently, or a chat template that repositions content as the conversation grows). "
			line += "See the session log (CACHE lines) for the calls."
		}
		a.say(ctx, sid, line+"\n")
	}
	return nil
}

func changedProject(uses []ToolUse) bool {
	return slices.ContainsFunc(uses, func(u ToolUse) bool { return u.Changed || wroteFile(u.Name, u.Output) })
}

func (a *agent) orchestrate(ctx context.Context, sid string) (toolLoopResult, error) {
	sess := a.getSession(sid)
	if sess == nil {
		return toolLoopResult{}, fmt.Errorf("no session found")
	}
	sess.rt.mu.Lock()
	sess.rt.edits = nil
	sess.rt.mu.Unlock()

	request := sess.lastUserText() // before planning adds its own user messages
	audit, verify := sess.rt.specAudit.Load(), sess.rt.specVerify.Load()
	// The first step gets the request itself and decides how big it is: it answers a question and
	// makes a small change at once, and plans only work of several parts (its submit_plan is the plan).
	// A planning pass before every request cost a small one more tokens than the work.
	if a.llmConn() == nil {
		return toolLoopResult{}, errNoLLM
	}
	p := &planResult{Subtasks: []subtask{{request: true}}}
	if sess.specFence() != "" || audit || verify {
		a.sendPhase(ctx, sid, 0, false)
		var err error
		if p, err = a.runPlanPhase(ctx, sid, ""); err != nil {
			return toolLoopResult{}, err
		}
	}
	if verify {
		p.Subtasks = nil // it reports; a plan that survived the retry must not change anything
	}
	if audit && len(p.Redo) > 0 {
		a.say(ctx, sid, fmt.Sprintf("The audit found %d item(s) recorded as done that do not deliver: %s\n\n", len(p.Redo), strings.Join(p.Redo, ", ")))
		sess.setSpecHandoff("redo " + strings.Join(p.Redo, " "))
		return toolLoopResult{Text: "handed over to /spec"}, nil
	}
	if len(p.Subtasks) == 0 {
		if p.answer == "" {
			a.say(ctx, sid, "⚠ I couldn't produce a clear answer or a plan for that. Try rephrasing, or ask for a specific change.\n")
			return toolLoopResult{}, nil
		}
		// Returning the answer as Text lets runTurn's epilogue run.
		a.say(ctx, sid, p.answer+"\n\nℹ Answered directly, no code change to execute.\n")
		return toolLoopResult{Text: p.answer}, nil
	}
	if !p.Subtasks[0].request {
		a.renderPlan(ctx, sid, "Plan:", p.Subtasks)
	}
	plan := p
	// takeCheck adopts the check a plan names; a later plan may replace it.
	takeCheck := func(p *planResult) {
		if p != nil && sess.setCheck(p.Check) {
			a.say(ctx, sid, fmt.Sprintf("🔒 Check: `%s`: codehalter runs it when a step says done.\n", truncate(sess.checkCommand(), 200)))
		}
	}
	takeCheck(p)

	var lastResult toolLoopResult
	var uses []ToolUse // of all steps so far
	var failureBags []map[string]bool
	replans := 0
	upserts := 0
	checks := 0 // completion checks that added work
	roundChanged, idleRounds, started := false, 0, time.Now()
	var followBags []map[string]bool // what earlier checks named as remaining
	changed, named := false, false   // named: the request names a file that a step edited

	for {
		if err := ctx.Err(); err != nil {
			return lastResult, err
		}
		allOk := true
		upserted := false
		var failedAt int
		var failedReason string
		var failedOutOfCalls bool

		for i, st := range plan.Subtasks {
			if err := ctx.Err(); err != nil {
				return lastResult, err
			}
			a.sendPhase(ctx, sid, 1, false)
			if !st.request {
				a.say(ctx, sid, fmt.Sprintf("\n=== Task %d/%d: %s ===\n\n", i+1, len(plan.Subtasks), st.Description))
			}

			outcome := a.runExecutePhase(ctx, sid, st, i, len(plan.Subtasks))
			lastResult = outcome.Result
			uses = append(uses, outcome.Result.ToolUses...)
			if outcome.Cancelled != nil {
				return lastResult, outcome.Cancelled
			}
			if changedProject(outcome.Result.ToolUses) {
				changed, roundChanged = true, true
				named = named || namesEditedFile(request, outcome.Result.ToolUses)
			}

			if outcome.Upsert != nil {
				first := st.request
				plan = outcome.Upsert
				// Work of several steps with nothing that says whether it works: ask once.
				if first && len(plan.Subtasks) >= 2 && strings.TrimSpace(plan.Check) == "" && sess.checkCommand() == "" {
					a.sendPhase(ctx, sid, 0, false)
					if again, err := a.runPlanPhase(ctx, sid, checkMissingText); err == nil && len(again.Subtasks) > 0 {
						plan = again
					} else if ctx.Err() != nil {
						return lastResult, ctx.Err()
					}
				}
				if first {
					a.renderPlan(ctx, sid, "Plan:", plan.Subtasks)
				} else if upserts++; upserts > maxUpserts {
					a.say(ctx, sid, fmt.Sprintf("⚠ Plan revised %d times: stopping to avoid a re-plan loop.\n", upserts))
					return lastResult, nil
				} else {
					a.renderPlan(ctx, sid, "\n📝 Plan updated, remaining:", plan.Subtasks)
				}
				takeCheck(plan)
				upserted = true
				break
			}
			if outcome.Success {
				continue
			}
			allOk = false
			failedAt = i
			failedReason = outcome.Reason
			failedOutOfCalls = outcome.OutOfCalls
			break
		}

		if upserted {
			continue
		}

		if allOk {
			// A /spec round has its own gates, and a turn that changed nothing was a lookup.
			if !changed || sess.specFence() != "" {
				break
			}
			// One try without a gain is no end: "the 4-byte hash was larger, not installed" was
			// followed by better ideas.
			if roundChanged {
				idleRounds = 0
			} else if checks > 0 {
				idleRounds++
			}
			if idleRounds >= maxIdleRounds {
				a.say(ctx, sid, fmt.Sprintf("ℹ The last %d rounds of remaining work changed no file: ending the turn here.\n", maxIdleRounds))
				break
			}
			a.sendPhase(ctx, sid, 0, false)
			checkText := ""
			if checks == 0 && replans == 0 {
				checkText = sess.shortCheckText(request, uses)
			}
			if checkText == "" {
				checkText = sess.completionCheckText(request, time.Since(started))
				if status := sess.checkStatusLine(); status != "" {
					checkText += "\n\n" + status
				}
			}
			more, err := a.runPlanPhase(ctx, sid, checkText)
			switch {
			case err != nil:
			case len(more.Subtasks) > 0 && !quoteInRequest(request, more.RequestQuote):
				more, err = a.runPlanPhase(ctx, sid, completionQuoteCorrective)
			case len(more.Subtasks) == 0 && !saysDone(more.answer):
				// "Let me inspect the directory first" in `answer` is not a verdict, and ended the turn as one.
				more, err = a.runPlanPhase(ctx, sid, completionVerdictCorrective)
			}
			if err != nil {
				if ctx.Err() != nil {
					return lastResult, err
				}
				// The work is done and checked; a check that could not run must not lose it.
				a.say(ctx, sid, fmt.Sprintf("⚠ Could not check the result against the request (%v); ending the turn on what passed.\n", err))
				break
			}
			if len(more.Subtasks) == 0 {
				break
			}
			if !quoteInRequest(request, more.RequestQuote) {
				a.say(ctx, sid, "ℹ The planner named more work but no words of the request that ask for it: not run.\n")
				break
			}
			var descs []string
			for _, st := range more.Subtasks {
				descs = append(descs, st.Description)
			}
			bag, repeated := issueBag(descs), false
			// Near-identical, not similar: "improve the encoder beyond 797238 bytes" came again as
			// "beyond 679914", and stopping there ended a turn right after its best round.
			for _, prev := range followBags {
				repeated = repeated || jaccard(bag, prev) >= stuckOutputSimilarity
			}
			if repeated {
				a.say(ctx, sid, "ℹ The planner named the same remaining work as after an earlier round, which did not get it done: ending the turn here.\n")
				break
			}
			followBags = append(followBags, bag)
			checks++
			// A fresh plan: what failed and was solved rounds ago must not end this one.
			roundChanged, replans, failureBags = false, 0, nil
			a.renderPlan(ctx, sid, fmt.Sprintf("\n🔎 The request asks for more (\"%s\"), remaining:", truncate(strings.TrimSpace(more.RequestQuote), 80)), more.Subtasks)
			plan = more
			takeCheck(plan)
			continue
		}

		// Out of calls is the same sentence for any step, whatever it did: three different
		// steps that ran long, the last one close to done, were "the same failure 3 times".
		// maxReplans still bounds them.
		dupCount := 1
		if !failedOutOfCalls {
			bag := issueBag([]string{failedReason})
			for _, prev := range failureBags {
				if jaccard(bag, prev) >= failureSimilarityThreshold {
					dupCount++
				}
			}
			failureBags = append(failureBags, bag)
		}

		a.say(ctx, sid, fmt.Sprintf("⚠ Task %d/%d failed: %s\n", failedAt+1, len(plan.Subtasks), failedReason))

		if dupCount >= maxSameFailure {
			a.say(ctx, sid, fmt.Sprintf("⚠ The same failure came back %d times: giving up.\n", dupCount))
			return lastResult, nil
		}

		replans++
		if replans >= maxReplans {
			a.say(ctx, sid, fmt.Sprintf("⚠ Replan budget (%d) exhausted: giving up.\n", maxReplans))
			return lastResult, nil
		}

		same := ""
		if dupCount >= 2 {
			same = fmt.Sprintf(" Same failure has surfaced %d times: the prior fix didn't work; propose a structurally different approach.", dupCount)
		}
		replanCtx := fmt.Sprintf("REPLAN: prior subtask failed: %s. %s%s See history for executor attempts. Follow the 'Replanning' section in PLAN.md.",
			failedReason, failureDigest(lastResult.ToolUses), same)
		// The failed step may have ended anywhere: only a run of the check says where the project stands.
		if ran, _, _ := a.runPlanCheck(ctx, sess, "step failed"); ran {
			replanCtx += "\n\n" + sess.checkStatusLine()
		}

		a.sendPhase(ctx, sid, 0, false)
		newPlan, err := a.runPlanPhase(ctx, sid, replanCtx)
		if err != nil {
			return lastResult, err
		}
		if len(newPlan.Subtasks) == 0 {
			// Its answer, or its question to the user, is what is left to say.
			lastResult.Text = cmp.Or(newPlan.answer, "Replan produced no further subtasks: stopping.")
			a.say(ctx, sid, lastResult.Text+"\n")
			return lastResult, nil
		}
		a.renderPlan(ctx, sid, "Replan:", newPlan.Subtasks)
		plan = newPlan
		takeCheck(plan)
	}

	// A /spec round plans its own docs step; a documenter after it edits past the round's test
	// run. A turn that changed nothing has nothing to document, and a request that named the
	// file to change asked for that file only.
	if changed && !named && sess.specFence() == "" {
		a.sendPhase(ctx, sid, 2, false)
		lastResult = a.runDocumentPhase(ctx, sid, lastResult)
	}
	a.sendPhase(ctx, sid, 2, true)

	return lastResult, nil
}

func namesEditedFile(request string, uses []ToolUse) bool {
	return slices.ContainsFunc(uses, func(u ToolUse) bool {
		path := parseArgs(u.Input).str("path")
		if path == "" || !wroteFile(u.Name, u.Output) {
			return false
		}
		return regexp.MustCompile(`(^|[^\w.-])` + regexp.QuoteMeta(filepath.Base(path)) + `($|\W)`).MatchString(request)
	})
}

// failureDigest is what a failed subtask spent its calls on: "see history" alone
// let replans repeat the same hunt.
func failureDigest(uses []ToolUse) string {
	var reads, edits, runs int
	var edited []string
	// Grouped by what came back, as the repetition tracker does: the same answer
	// under a new echo label or log name is the same call, shown as its first form.
	count := map[string]int{}
	first := map[string]string{}
	for _, u := range uses {
		args := parseArgs(u.Input)
		cmd := args.str("command")
		switch {
		case isReadCall(u.Name, u.Input):
			reads++
		case wroteFile(u.Name, u.Output):
			edits++
			if p := args.str("path"); p != "" && !slices.Contains(edited, p) {
				edited = append(edited, p)
			}
		case u.Name == "run_command" && u.Changed:
			edits++
			runs++
		case u.Name == "run_command", u.Name == "run_background", u.Name == "run_server":
			runs++
		}
		// A short answer ("exit 0") says which call only by the call itself, and so does a
		// write's: 32 different edits had been summed up as the first one "repeated 32 times".
		h := "call " + u.Name + " " + u.Input
		if out := repeatText(u.Input, u.Output); len(out) >= repeatMinOutput && answerRepeats(u.Name) {
			h = "answer " + out
		}
		if count[h]++; first[h] == "" {
			first[h] = u.Name + " " + u.Input
			if cmd != "" {
				first[h] = cmd
			}
		}
	}
	var digest strings.Builder
	fmt.Fprintf(&digest, "What the failed subtask did, counted by codehalter: %d tool calls, %d of them reads or searches, %d edits, %d commands run.", len(uses), reads, edits, runs)
	switch {
	case edits == 0:
		digest.WriteString(" It changed no file.")
	case len(edited) > 0:
		fmt.Fprintf(&digest, " Files changed through edits: %s.", strings.Join(edited, ", "))
	}
	keys := slices.Collect(maps.Keys(count))
	slices.SortFunc(keys, func(x, y string) int { return cmp.Or(count[y]-count[x], strings.Compare(first[x], first[y])) })
	var repeated []string
	for _, k := range keys {
		if count[k] < 3 || len(repeated) == 3 {
			break
		}
		repeated = append(repeated, fmt.Sprintf("`%s` %d times", truncate(first[k], 100), count[k]))
	}
	if len(repeated) > 0 {
		digest.WriteString(" Repeated: " + strings.Join(repeated, "; ") + ".")
	}
	if reads >= 20 && reads > 2*(edits+runs) {
		digest.WriteString(" It kept looking things up: put what it was hunting for (the verified signatures, paths and line ranges) into the new subtasks, so the executor does not have to find it again.")
	}
	return digest.String()
}

// No "Execute?" gate: the devcontainer is the approval.
func (a *agent) renderPlan(ctx context.Context, sid, header string, subtasks []subtask) {
	if len(subtasks) == 0 {
		return
	}
	var b strings.Builder
	b.WriteString(header)
	b.WriteString(planTableHead)
	for _, st := range subtasks {
		b.WriteString(planRow(st))
	}
	a.say(ctx, sid, b.String())
}

func (a *agent) systemPrompt(sid string) (string, error) {
	sess := a.getSession(sid)
	if sess == nil {
		return "", fmt.Errorf("no session found")
	}

	var b strings.Builder
	if skills := loadSkills(sess.Cwd, skillSet(sess.Cwd)); skills != "" {
		b.WriteString(skills)
	}
	fmt.Fprintf(&b, "Project directory: %s\n", sess.Cwd)
	name, content := loadAgentsFile(sess.Cwd)
	if content != "" {
		over := ""
		if len(content) > agentsFileBudget {
			over = fmt.Sprintf(" %s is %d KB now, over its %d KB budget: the next time you edit it, make it SHORTER, delete what the code, the tests and git already say.", name, len(content)/1024, agentsFileBudget/1024)
		}
		fmt.Fprintf(&b, "\n\n## Project instructions (%s)\n\nThe project's own instructions. Follow them, unless the user asks for something else here. When your work makes a line wrong, correct that line in %s in the same task: every later session believes it. It is a brief, not a log: nothing about what a task did. A new line takes the place of another, but never of a rule the user stated; at most 150 lines.%s\n\n%s\n", name, name, over, content)
	}

	if name == "" {
		name = "AGENT.md"
	}
	// Only the directories, never the moving item count: the prefix must stay stable.
	if cfg, err := loadSpecConfig(sess.Cwd); err == nil && cfg != nil {
		fmt.Fprintf(&b, "\n\n## This project is built with /spec\n\n`%s/` is implemented into `%s/` item by item by /spec, which only the user starts. A chat request is done as asked, without reading the spec to check it: `/spec verify` compares such changes with the spec later, when the user runs it. Inside a /spec round (the prompt says which item it is) the item is already chosen: plan and execute that item, and leave %s alone: it is read-only while /spec runs. Only a lasting rule the user types meanwhile goes in, as one line in the user's own words.\n", cfg.SpecDir, cfg.OutDir, name)
	}

	// In the cached prefix, not re-sent per phase: each copy would stack in history.
	// EXECUTE.md first: every request starts there. With PLAN.md first the model asked
	// itself in 25 of 27 turns whether it was planning.
	for _, f := range []string{"EXECUTE.md", "PLAN.md"} {
		if text := a.loadPromptFile(sid, f); text != "" {
			b.WriteString("\n\n")
			b.WriteString(strings.ReplaceAll(text, "{{agent_file}}", name))
		}
	}

	return b.String(), nil
}

// An existing file wins even when empty: an empty DOCUMENT.md turns the document phase off.
func (a *agent) loadPromptFile(sid string, filename string) string {
	cwd := ""
	if sess := a.getSession(sid); sess != nil {
		cwd = sess.Cwd
	}
	body, _ := builtin(cwd, filename)
	return body
}

var agentsFileNames = []string{"AGENTS.md", "AGENT.md", "agents.md", "agent.md"}

const agentsFileBudget = 12 * 1024

// agentsFileRefusal: during /spec rounds the brief is read-only, since every
// round planned a bullet for its item and it went from 73 to 179 lines in a day; only a rule the
// user types meanwhile goes in. Elsewhere, over budget, it may not grow.
func (a *agent) agentsFileRefusal(sid, path, oldContent, newContent string) string {
	sess := a.getSession(sid)
	if sess == nil || filepath.Dir(path) != filepath.Clean(sess.Cwd) || !slices.Contains(agentsFileNames, filepath.Base(path)) {
		return ""
	}
	if sess.specFence() != "" {
		said := sess.saidDuringSpec()
		if addsOnlyWhatUserSaid(said, oldContent, newContent) {
			return ""
		}
		refusal := fmt.Sprintf("refused: %s is read-only while /spec runs. It is the project brief, not a log: this round's work is recorded in the code, its tests and git. Nothing was written; go on with the task without it.", filepath.Base(path))
		if len(said) > 0 {
			refusal += fmt.Sprintf(" The one exception is a rule the user typed during this run and meant for all future work: add it as one line that copies the user's words, with no heading, and change nothing else. The user typed: %q", said[max(0, len(said)-3):])
		}
		return refusal
	}
	if len(newContent) <= agentsFileBudget || len(newContent) <= len(oldContent) {
		return ""
	}
	return fmt.Sprintf("refused: %s would be %.1f KB, over its %d KB budget, and this change makes it longer. Nothing was written. It is a brief for the next agent, not a log of the work: in the same edit, shorten or delete lines that the code, the tests and git already say, so the file does not grow.",
		filepath.Base(path), float64(len(newContent))/1024, agentsFileBudget/1024)
}

// addsOnlyWhatUserSaid: next is old with lines added, each a run of words from one of the user's messages.
func addsOnlyWhatUserSaid(said []string, old, next string) bool {
	kept, added := strings.Split(strings.TrimSpace(old), "\n"), false
	for _, line := range strings.Split(strings.TrimSpace(next), "\n") {
		switch {
		case len(kept) > 0 && line == kept[0]:
			kept = kept[1:]
		case strings.TrimSpace(line) == "":
		case slices.ContainsFunc(said, func(text string) bool { return quoteInRequest(text, line) }):
			added = true
		default:
			return false
		}
	}
	return added && strings.TrimSpace(strings.Join(kept, "")) == ""
}

func loadAgentsFile(cwd string) (string, string) {
	for _, name := range agentsFileNames {
		data, err := os.ReadFile(filepath.Join(cwd, name))
		if err != nil {
			continue
		}
		if s := strings.TrimSpace(string(data)); s != "" {
			return name, s
		}
	}
	return "", ""
}

func humanCount(n int) string {
	switch {
	case n < 1000:
		return strconv.Itoa(n)
	case n < 1_000_000:
		return trimUnit(float64(n)/1e3, "k")
	case n < 1_000_000_000:
		return trimUnit(float64(n)/1e6, "m")
	default:
		return trimUnit(float64(n)/1e9, "g")
	}
}

func humanBytes(n int) string {
	switch {
	case n < 1024:
		return strconv.Itoa(n) + "b"
	case n < 1024*1024:
		return trimUnit(float64(n)/1024, "kb")
	default:
		return trimUnit(float64(n)/(1024*1024), "mb")
	}
}

func trimUnit(v float64, u string) string {
	if v >= 10 || v == float64(int64(v)) {
		return fmt.Sprintf("%.0f%s", v, u)
	}
	return fmt.Sprintf("%.1f%s", v, u)
}

func humanDuration(ms int64) string {
	d := time.Duration(ms) * time.Millisecond
	if d < time.Minute {
		return fmt.Sprintf("%.1fs", d.Seconds())
	}
	h := int(d / time.Hour)
	m := int(d % time.Hour / time.Minute)
	s := int(d % time.Minute / time.Second)
	if h > 0 {
		return fmt.Sprintf("%dh%dm%ds", h, m, s)
	}
	return fmt.Sprintf("%dm%ds", m, s)
}

func humanRate(tokens int, ms int64) string {
	if ms <= 0 {
		return "0"
	}
	r := float64(tokens) * 1000 / float64(ms)
	switch {
	case r >= 1000:
		return humanCount(int(r))
	case r >= 10:
		return fmt.Sprintf("%.0f", r)
	default:
		return fmt.Sprintf("%.1f", r)
	}
}
