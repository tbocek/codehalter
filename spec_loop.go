package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// The whole /spec loop is one Prompt: Cancel stops it anywhere and the next /spec resumes from
// the recomputed ledger. Every passing item is committed, so nothing depends on the session.

// specTestTimeout is generous: a GUI project's first test build compiles its whole dependency tree.
const specTestTimeout = 30 * time.Minute

const specTestTailBytes = 4000

const specSpecDiffBytes = 4000

// specQuestionError stops the item until the spec's QUESTIONS.md answers it (see runPlanPhase).
// Problem: the question still missed what makes it answerable after one corrective, so it
// is not written to QUESTIONS.md.
type specQuestionError struct {
	Q       specQuestion
	Problem string
}

func (e *specQuestionError) Error() string { return "the planner needs an answer: " + e.Q.Question }

// setSpecFence takes an absolute dir; "" lifts the fence.
func (s *Session) setSpecFence(dir string) {
	s.rt.mu.Lock()
	s.rt.specFenceDir = dir
	s.rt.mu.Unlock()
}

func (s *Session) setSpecAbort(abort context.CancelFunc) {
	s.rt.mu.Lock()
	s.rt.specAbort = abort
	s.rt.mu.Unlock()
}

func (s *Session) abortSpec() bool {
	s.rt.mu.Lock()
	abort := s.rt.specAbort
	s.rt.mu.Unlock()
	if abort == nil {
		return false
	}
	abort()
	return true
}

// runSpecTurn: Zed sends text typed mid-turn only after a cancel, so once the loop
// runs a cancel means "stop after this round" and frees Zed's request; the loop
// keeps the turn until it ends, and the text (`/spec abort`) reaches it there.
func (a *agent) runSpecTurn(ctx context.Context, sid string, sess *Session, args string, fixes []fixProblem, release func()) (resp PromptResponse, err error, detached bool) {
	loopCtx, abort := context.WithCancel(context.WithoutCancel(ctx))
	sess.setSpecAbort(abort)
	type result struct {
		resp PromptResponse
		err  error
	}
	done := make(chan result, 1)
	go func() {
		resp, err := a.runSpec(loopCtx, sid, sess, args, fixes)
		sess.setSpecAbort(nil)
		abort()
		done <- result{resp, err}
	}()
	select {
	case r := <-done:
		return r.resp, r.err, false
	case <-ctx.Done():
	}
	if sess.specFence() == "" {
		abort() // no round in flight to finish
		r := <-done
		return r.resp, r.err, false
	}
	if !sess.requestSpecStop() {
		a.say(context.Background(), sid, "\n⏹ **/spec stops after the round in flight** (its tests and commit finish first). To stop right away, send `/spec abort`.\n")
	}
	go func() {
		<-done
		release()
	}()
	return PromptResponse{StopReason: "cancelled"}, nil, true
}

// requestSpecStop ends the running loop at its next round boundary, not now. It
// reports whether a stop was already asked for: Zed sends a typed `/spec stop` as
// a cancel first and the text after, and the user hears it once.
func (s *Session) requestSpecStop() (already bool) {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	already, s.rt.specStop = s.rt.specStop, true
	return already
}

func (s *Session) setSpecHandoff(cmd string) {
	s.rt.mu.Lock()
	s.rt.specHandoff = cmd
	s.rt.mu.Unlock()
}

func (s *Session) takeSpecHandoff() string {
	s.rt.mu.Lock()
	cmd := s.rt.specHandoff
	s.rt.specHandoff = ""
	s.rt.mu.Unlock()
	return cmd
}

func (s *Session) takeSpecStop() bool {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	stop := s.rt.specStop
	s.rt.specStop = false
	return stop
}

func (s *Session) specFence() string {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	return s.rt.specFenceDir
}

// specFenceRefusal is enforced in code, not in a prompt: deleting an id from the spec is the one
// way a round could make an item "done" without implementing it.
func (a *agent) specFenceRefusal(sid, absPath string) string {
	sess := a.getSession(sid)
	if sess == nil {
		return ""
	}
	fence := sess.specFence()
	if fence == "" || (absPath != fence && !strings.HasPrefix(absPath, fence+string(filepath.Separator))) {
		return ""
	}
	return "error: the spec is read-only while /spec runs, so " + absPath + " cannot be written. The spec is the source of truth: implement what it says in the output directory. If the spec itself is wrong, say so in your reply instead of changing it."
}

type specMode int

const (
	specModeItem     specMode = iota // implement an item the spec added
	specModeSetup                    // the one-off project skeleton round
	specModeChange                   // redo an item whose spec text moved
	specModeRemove                   // delete an item the spec no longer has
	specModeRefactor                 // the code's shape, no item: an over-size file blocked a round, or the run's end
)

// specUneditedFilesSaid: a round's commit changing more files than this that no edit tool touched
// is said (a formatter run over the whole project once changed 859).
const specUneditedFilesSaid = 50

// specRefactorID is the refactor round's pseudo-item.
const specRefactorID = "refactor"

type specRoundResult struct {
	Mode      specMode
	Redo      bool // the item was sent back with /spec redo
	Committed bool
	Question  string
	// UIUnseen lists UI source files edited without a single screenshot.
	UIUnseen []string
	// PicturesUnseen lists the item's own spec pictures that no render was put beside.
	PicturesUnseen []string
	// PicturesDiffer: codehalter's own render beside a spec picture, judged not to match by a fresh look.
	PicturesDiffer []string
	// PicturesBroken: a done item's screen whose render matched its picture before and differs now.
	PicturesBroken []string
	// Unsteady: snapshot commands that drew the same code differently twice (specConfig.Snapshot).
	Unsteady []string
	// TestReview: what a fresh look at the round's test changes found (only the in-round check asks).
	TestReview []string
	TurnErr    string
	TestsPass  bool
	TestTail   string
	Covered    bool // a test names the item; for setup, any test source exists
	// Gates on what the round wrote: functions only tests reach, lint findings in
	// its own lines, files grown past the size budget.
	Unreachable []string
	StandIns    []string // program lines that stand in for the work: a for-test helper asked, "not implemented"
	Lint        []string
	Oversize    []string
	Oversized   []string // the files behind Oversize
	// Unproven: program changes the round made that the item's tests still pass without (spec_mutants.go).
	Unproven []string
	// Refactor: the debt shrank, and how it moved.
	Improved bool
	Debt     string
}

// specDecide counts the attempt in cfg.Attempts, so a cancelled and resumed /spec gives no fresh budget.
// prev is what the item's last attempt failed; fails is what this one failed.
// A second failure of another kind earns one more attempt: the item moved.
// testNoiseRe is what differs between two runs of the same failure: counts, timings,
// pids, and the hash cargo puts in a test binary's name. A digit inside a name stays
// (sec05_cut_1 and sec05_cut_2 are different tests).
var testNoiseRe = regexp.MustCompile(`[0-9a-f]{12,}|\b\d+(?:\.\d+)?`)

func specDecide(cfg *specConfig, item string, r specRoundResult, prev string) (done, block bool, reason, fails string) {
	if r.Question != "" {
		return false, true, "the planner asked a question instead of guessing", ""
	}
	switch {
	case r.Mode == specModeRemove:
		if r.TurnErr == "" && r.TestsPass && !r.Covered {
			return true, false, "", ""
		}
	case r.Mode == specModeRefactor:
		if r.TurnErr == "" && r.TestsPass && r.Committed && r.Improved && len(r.Lint)+len(r.Oversize) == 0 {
			return true, false, "", ""
		}
	case r.Mode == specModeChange:
		// The test for the OLD text still covers a changed item; the commit is the evidence of work.
		if r.TurnErr == "" && r.Covered && r.TestsPass && r.Committed && len(r.PicturesUnseen)+len(r.PicturesDiffer)+len(r.PicturesBroken)+len(r.TestReview) == 0 &&
			len(r.Unreachable)+len(r.StandIns)+len(r.Lint)+len(r.Oversize)+len(r.Unproven) == 0 {
			return true, false, "", ""
		}
	default:
		// A reopened item's old test still names it: like a change, it needs a commit.
		if r.TurnErr == "" && r.Covered && r.TestsPass && len(r.UIUnseen)+len(r.PicturesUnseen)+len(r.PicturesDiffer)+len(r.PicturesBroken)+len(r.TestReview) == 0 && (r.Committed || !r.Redo) &&
			len(r.Unreachable)+len(r.StandIns)+len(r.Lint)+len(r.Oversize)+len(r.Unproven) == 0 {
			return true, false, "", ""
		}
	}
	var why, kinds []string
	add := func(kind, text string) {
		why = append(why, text)
		if !slices.Contains(kinds, kind) {
			kinds = append(kinds, kind)
		}
	}
	if len(r.UIUnseen) > 0 && r.TurnErr == "" {
		add("ui", fmt.Sprintf("you changed the UI (%s) and never looked at it: render the screen and look at it with `screenshot`", strings.Join(r.UIUnseen, ", ")))
	}
	if len(r.PicturesUnseen) > 0 && r.TurnErr == "" {
		add("picture", fmt.Sprintf("the spec has a picture of this screen (%s) and the round never put the app beside it: render that screen with the snapshot recipe under the picture's own name (add the name to the recipe if it has none), and codehalter shows the spec's picture and the render side by side; make the arrangement match where the spec text asks for it", strings.Join(r.PicturesUnseen, ", ")))
	}
	if len(r.PicturesDiffer) > 0 && r.TurnErr == "" {
		add("picture-differs", "codehalter rendered the screen itself and an independent look put it beside the spec's picture: the arrangement differs. "+strings.Join(r.PicturesDiffer, "; ")+
			". Fix each in the program, the way a user sees the screen: changing only how the snapshot stages it fixes nothing. "+
			"One exception: where the picture shows something open over the window (a menu, a popover, a dialog), that is a surface of its own, and a render of the window alone does not contain it. "+
			"The snapshot then draws the window first and the open surface on top of it, at the place it opens and at its own size; a render showing the menu alone, stretched over the whole window, is fixed in the snapshot")
	}
	if len(r.PicturesBroken) > 0 && r.TurnErr == "" {
		add("picture-broken", "screens of items already done matched their pictures before and no longer do: "+strings.Join(r.PicturesBroken, "; ")+
			". Put each back the way its picture shows, without undoing this item's own work: those items are done and their screens must stay as they were")
	}
	if len(r.TestReview) > 0 && r.TurnErr == "" {
		add("testreview", "an independent review of the tests this round wrote found: "+strings.Join(r.TestReview, "; ")+
			". Narrow each test to a fact this item's text states, merge or remove the repeats, wait for the event instead of a guessed time, and keep every test in its own temporary directory, on port 0 and on the display it is given")
	}
	if r.TurnErr != "" {
		add("error", "the round ended with an error: "+r.TurnErr)
	}
	if r.Mode == specModeChange && !r.Committed && r.TurnErr == "" {
		add("nochange", "the spec text changed but no code did: update the implementation AND its test to match the new text")
	}
	if r.Redo && !r.Committed && r.TurnErr == "" {
		add("nochange", "the item was sent back with /spec redo but no code changed: rebuild what falls short of the spec text")
	}
	if r.Mode == specModeRemove && r.Covered {
		add("stillnamed", fmt.Sprintf("a test in the output directory still names %s", item))
	}
	switch {
	case r.Covered, r.Mode == specModeRemove, r.Mode == specModeRefactor:
	case r.Mode == specModeSetup:
		add("notests", "no test source exists in the output directory yet")
	default:
		add("unnamed", fmt.Sprintf("no test this round added or changed is named after %s: put `%s` in a test function's name or in a test call's title; a comment or a string that mentions it does not count", item, specTestToken(item)))
	}
	if len(r.Unreachable) > 0 {
		add("unreachable", "the program does not call these functions the round added: "+strings.Join(r.Unreachable, "; ")+
			". Call each from the path the spec describes (a UI handler, main, the flow that owns it) or delete it; a helper that exists only for tests says so in its name (`rows_for_test`)")
	}
	if len(r.StandIns) > 0 {
		add("standin", "the program stands in for the work instead of doing it: "+strings.Join(r.StandIns, "; ")+
			". Build the real thing the spec describes (call the service, write the format, drive the device); a test replaces it through a seam the program itself uses, such as a server URL pointed at a local fake, never through a slot only tests fill. An item whose work is a refusal or a scripted answer is not done")
	}
	if len(r.Unproven) > 0 {
		add("unproven", "each of these changes was taken back out alone and the tests that name the item still passed: "+strings.Join(r.Unproven, "; ")+
			". A test that passes without the fix proves nothing about it. For each, make a test fail without it: drive the input the way a user or the real file does (a wheel notch, an existing file, the state the fix is for) and assert what the change makes different. A change the item does not need is taken out")
	}
	if len(r.Lint) > 0 {
		add("lint", "the linter reports problems in lines this round wrote:\n\n```\n"+strings.Join(r.Lint, "\n")+"\n```")
	}
	for _, o := range r.Oversize {
		add("oversize", o)
	}
	if r.Mode == specModeRefactor && !r.Improved && r.TurnErr == "" {
		add("noprogress", "the refactoring made no measured progress ("+r.Debt+"): one of the numbers must go down and none up")
	}
	if !r.TestsPass {
		// The kind carries the run's last lines, numbers and build hashes blanked: another
		// test failing is progress, not the same failure twice (two rounds once failed on
		// two different widget tests and the item was handed to the user as stuck).
		lines := strings.Split(strings.TrimSpace(r.TestTail), "\n")
		last := strings.Join(lines[max(0, len(lines)-12):], "\n")
		add("tests:"+testNoiseRe.ReplaceAllString(last, "#"), "the test command did not pass. The end of its output:\n\n```\n"+strings.TrimSpace(r.TestTail)+"\n```")
	}
	if len(why) == 0 {
		add("unfinished", "the round did not finish the item")
	}
	if cfg.Attempts == nil {
		cfg.Attempts = map[string]int{}
	}
	cfg.Attempts[item]++
	reason, fails = strings.Join(why, "; "), strings.Join(kinds, ",")
	limit := specMaxAttempts
	if cfg.Attempts[item] == specMaxAttempts && prev != "" && fails != prev {
		limit++
	}
	if cfg.Attempts[item] >= limit {
		return false, true, reason, fails
	}
	return false, false, reason, fails
}

func specPaths(cwd, specArg, outArg string) (specRel, outRel string, err error) {
	rel := func(p string) (string, error) {
		abs := p
		if !filepath.IsAbs(abs) {
			abs = filepath.Join(cwd, p)
		}
		abs = filepath.Clean(abs)
		r, err := filepath.Rel(cwd, abs)
		if err != nil || r == ".." || strings.HasPrefix(r, ".."+string(filepath.Separator)) {
			return "", fmt.Errorf("%s is outside the project", p)
		}
		return filepath.ToSlash(r), nil
	}
	if specRel, err = rel(specArg); err != nil {
		return "", "", err
	}
	if outRel, err = rel(outArg); err != nil {
		return "", "", err
	}
	if st, err := os.Stat(filepath.Join(cwd, specRel)); err != nil || !st.IsDir() {
		return "", "", fmt.Errorf("spec directory %s does not exist", specArg)
	}
	switch {
	case specRel == ".":
		return "", "", errors.New("the spec directory cannot be the project root: it is fenced read-only while the loop runs")
	case outRel == specRel,
		strings.HasPrefix(outRel+"/", specRel+"/"),
		outRel != "." && strings.HasPrefix(specRel+"/", outRel+"/"):
		return "", "", errors.New("the spec directory and the output directory must not contain each other")
	}
	return specRel, outRel, nil
}

// specIgnoredProbes finds unanchored ignore rules from the old code (`cut/`, `*.json`) that would
// silently drop the rewrite's files from every per-item commit.
func specIgnoredProbes(ctx context.Context, cwd, outRel string, idx *specIndex) []string {
	if _, err := specGit(ctx, cwd, "rev-parse", "--is-inside-work-tree"); err != nil {
		return nil
	}
	probes := []string{"Cargo.toml", "package.json", "src/lib.rs", "src/main.rs", "tests/smoke.rs", "tests/fixture.json", "test_data/x", "fixtures/x.json"}
	// A rewrite names its modules after the chapters: "09-llm-and-tools.md" → "llm_and_tools", "llm".
	var names []string
	for _, d := range idx.docs {
		if strings.Contains(d.rel, "/") {
			continue
		}
		stem := strings.ToLower(strings.TrimSuffix(d.rel, filepath.Ext(d.rel)))
		stem = strings.TrimLeft(stem, "0123456789-_ ")
		words := strings.FieldsFunc(stem, func(r rune) bool { return r == '-' || r == '_' || r == ' ' })
		if len(words) == 0 || stem == "readme" {
			continue
		}
		for _, n := range []string{strings.Join(words, "_"), words[0]} {
			if !slices.Contains(names, n) {
				names = append(names, n)
				probes = append(probes, "src/"+n+"/mod.rs", n+"/x")
			}
		}
	}
	var in strings.Builder
	for _, p := range probes {
		in.WriteString(filepath.ToSlash(filepath.Join(outRel, p)))
		in.WriteByte('\n')
	}
	c := exec.CommandContext(ctx, "git", "-C", cwd, "check-ignore", "-v", "--stdin")
	c.Stdin = strings.NewReader(in.String())
	out, err := c.Output()
	if err != nil && len(out) == 0 {
		return nil // exit 1 with no output: nothing is ignored
	}
	var lines []string
	seen := map[string]bool{}
	for _, ln := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		src, path, ok := strings.Cut(ln, "\t") // "<file>:<line>:<pattern>\t<path>"
		if !ok || seen[src] {
			continue
		}
		seen[src] = true
		lines = append(lines, fmt.Sprintf("`%s` (%s) hides %s", src[strings.LastIndex(src, ":")+1:], src[:strings.LastIndex(src, ":")], path))
	}
	return lines
}

// specRun.idx is replaced every round, since the loop re-reads the spec.
type specRun struct {
	a      *agent
	sid    string
	sess   *Session
	cfg    *specConfig
	idx    *specIndex
	outAbs string

	reasons     map[string]string // why the last round on an item did not count
	lastDelta   string            // the change report already shown
	vanished    bool              // the last scan lost most of the ledger at once
	lintMissing string            // why the linter did not run: the next round installs it
	// blocked: given up on in this run, with why; not saved, since most blocks
	// outlive their cause.
	blocked map[string]string
	// completionChecked: the done items were checked against the spec in this run.
	completionChecked bool
	// cleanup: the run's last refactor round, for what the rounds' own gates let through, is due;
	// cleanedUp: it was picked.
	cleanup, cleanedUp bool
	fails              map[string]string // which checks an item's last attempt failed (see specDecide)
}

type specWork struct {
	Item string
	Mode specMode
	// Answered: the item's answered questions from QUESTIONS.md, as the file words them.
	Answered string
	Reason   string
	Note     string // change: the spec's diff; removal: the text that was deleted
	Redo     bool
	Debt     specDebt // refactor: measured when the round was picked
	// LintMissing: why the linter did not run last round, so this one installs it.
	LintMissing string
	// Isolation: what codehalter's test run wrote outside its temp dir (specConfig.Isolation);
	// this round isolates those tests first.
	Isolation string
	// Flaky: a test failed and then passed unchanged (specConfig.Flaky); this round
	// makes it deterministic first.
	Flaky string
	// Snapshot: snapshot commands that drew the same code differently twice
	// (specConfig.Snapshot); this round makes them deterministic first.
	Snapshot string
	// CacheDirs: build output git does not ignore, left out of the commits
	// (specConfig.CacheDirs); this round makes git ignore it first.
	CacheDirs string
}

func (r *specRun) say(ctx context.Context, s string) { r.a.say(ctx, r.sid, s) }

func (r *specRun) save(ctx context.Context) {
	if err := saveSpecConfig(r.sess.Cwd, r.cfg); err != nil {
		r.say(ctx, "⚠ /spec: "+err.Error()+"\n")
	}
}

// refactorOver ends a refactor round, through or not: its files are not split again
// before an item passes.
func (r *specRun) refactorOver() {
	for _, f := range r.cfg.Refactor {
		if !slices.Contains(r.cfg.Refactored, f) {
			r.cfg.Refactored = append(r.cfg.Refactored, f)
		}
	}
	r.cfg.Refactor, r.cleanup = nil, false
}

// dropAnswers takes a built item's answered questions out of QUESTIONS.md.
func (r *specRun) dropAnswers(ctx context.Context, item string) bool {
	if r.idx.answered(item) == "" {
		return false
	}
	n, err := removeAnsweredQuestions(filepath.Join(r.sess.Cwd, r.cfg.SpecDir), item)
	if err != nil {
		r.say(ctx, fmt.Sprintf("⚠ /spec: taking %s's answered question out of %s: %v\n", item, specQuestionsFile, err))
	}
	if n == 0 {
		return false
	}
	r.idx.questions[item] = slices.DeleteFunc(r.idx.questions[item], func(q specQuestion) bool { return q.Answer != "" })
	r.say(ctx, fmt.Sprintf("🗑 %s is built with your answer, so its question is out of `%s/%s`.\n", item, r.cfg.SpecDir, specQuestionsFile))
	return true
}

// dropBuiltAnswers catches answers whose item was finished without dropAnswers (by an
// older codehalter, or a failed write). Built with the answer means the ledger's
// fingerprint includes it; an answer given after the build leaves the item changed instead.
func (r *specRun) dropBuiltAnswers(ctx context.Context) {
	ids := slices.Sorted(maps.Keys(r.idx.questions))
	for _, id := range ids {
		led, done := r.cfg.Items[id]
		if !done || r.cfg.Redo[id] != "" || led.Hash != specItemHash(r.idx, id) {
			continue
		}
		if r.dropAnswers(ctx, id) {
			led.Hash = specItemHash(r.idx, id)
			r.cfg.Items[id] = led
			r.save(ctx)
		}
	}
}

func (r *specRun) scan() error {
	idx, err := scanSpec(filepath.Join(r.sess.Cwd, r.cfg.SpecDir), r.cfg.idPatterns(), r.cfg.Context, r.cfg.Skip)
	if err == nil {
		r.idx = idx
	}
	return err
}

func (r *specRun) testCmd() string {
	if r.cfg.TestCmd != "" {
		return r.cfg.TestCmd
	}
	return detectSpecTestCmd(r.outAbs)
}

func (a *agent) runSpec(ctx context.Context, sid string, sess *Session, args string, pendingFixes []fixProblem) (PromptResponse, error) {
	end := PromptResponse{StopReason: "end_turn"}
	runStart := time.Now() // the jobs started from here on are the run's: an abort stops them
	// Taken first so an early return below cannot leave it for a later turn.
	cfg, cmd, ok := a.specResolve(ctx, sid, sess, args)
	if !ok {
		return end, nil
	}
	r := &specRun{a: a, sid: sid, sess: sess, cfg: cfg, outAbs: filepath.Join(sess.Cwd, cfg.OutDir),
		reasons: map[string]string{}, blocked: map[string]string{}}
	if path := restoreSpecMutant(sess.Cwd); path != "" {
		r.say(ctx, "🧬 put back `"+path+"`: a mutation check was stopped while it had a change of the last round taken out\n")
	}
	if err := r.scan(); err != nil {
		r.say(ctx, "⚠ /spec: reading the spec: "+err.Error()+"\n")
		return end, nil
	}
	if len(r.idx.order) == 0 {
		r.say(ctx, fmt.Sprintf("⚠ /spec: found no requirement ids and no sections in `%s/`. The id patterns are %s; set `id_patterns` in .codehalter/spec.toml if this spec names its requirements differently.\n", cfg.SpecDir, strings.Join(cfg.idPatterns(), ", ")))
		return end, nil
	}
	if cmd == "verify" {
		return a.specVerify(ctx, r)
	}
	if cmd == "redo" {
		// The audit's submit_plan `redo` goes through orchestrate, which leaves "redo <ids>" as a handoff.
		if !r.preflight(ctx) {
			return end, nil
		}
		r.say(ctx, "\n## /spec redo · finding what falls short\n\n")
		sess.rt.mu.Lock()
		sess.rt.specAudit = true
		sess.rt.mu.Unlock()
		turnErr := a.runPromptTurn(ctx, sess, a.specAuditPrompt(sid, cfg, r.idx, r.testCmd()))
		sess.rt.mu.Lock()
		sess.rt.specAudit = false
		sess.rt.mu.Unlock()
		if isCancelled(turnErr) {
			return PromptResponse{StopReason: "cancelled"}, nil
		}
		handoff := sess.takeSpecHandoff()
		if !strings.HasPrefix(handoff, "redo ") {
			r.say(ctx, "Nothing was reopened: the audit found every finished item delivering.\n")
			return end, nil
		}
		cmd = handoff
	}
	if strings.HasPrefix(cmd, "redo ") {
		// The ids come from the model: one misremembered id must not discard the rest.
		ids, unknown := specRedoTargets(cfg, r.idx, strings.Fields(strings.TrimPrefix(cmd, "redo ")))
		if len(unknown) > 0 {
			r.say(ctx, fmt.Sprintf("⚠ not in `%s/`, skipped: %s\n", cfg.SpecDir, strings.Join(unknown, ", ")))
		}
		if len(ids) == 0 {
			r.say(ctx, "Nothing to reopen.\n")
			return end, nil
		}
		cfg.reopen(ids)
		r.save(ctx)
		r.say(ctx, fmt.Sprintf("↩ reopened %d item(s): %s. The loop rebuilds them now, under the current rules.\n\n", len(ids), strings.Join(ids, ", ")))
		// Fall through: reopening is the first half of "do these again".
	}
	if cmd == "status" || cmd == "stop" {
		covered, testFiles, err := specCoverage(r.outAbs, r.idx.order)
		if err != nil {
			r.say(ctx, "⚠ /spec: scanning "+cfg.OutDir+": "+err.Error()+"\n")
			return end, nil
		}
		if cmd == "stop" {
			// A running loop's stop is intercepted in Prompt; reaching here means none runs.
			r.say(ctx, "No /spec loop is running. Where it stands:\n\n")
		}
		// Reconcile as a run would, so status names the work it picks up first.
		delta := specReconcile(cfg, r.idx, covered)
		r.say(ctx, renderSpecStatus(cfg, r.idx, testFiles, r.testCmd())+"\n"+renderSpecDelta(delta))
		r.save(ctx)
		return end, nil
	}
	if !r.preflight(ctx) {
		return end, nil
	}
	r.askOpenQuestions(ctx)

	sess.setSpecFence(filepath.Join(sess.Cwd, cfg.SpecDir))
	defer sess.startToolLog()() // what each round did, whatever a compaction folds away
	defer sess.setSpecFence("")
	sess.takeSpecStop() // a request left over from an earlier loop is not this one's

	// The pre-turn checks run every round: dedupe so an unfixed problem gets one card.
	var fixes []fixProblem
	addFixes := func(fs []fixProblem) {
		for _, f := range fs {
			if !slices.ContainsFunc(fixes, func(g fixProblem) bool { return g.desc == f.desc }) {
				fixes = append(fixes, f)
			}
		}
	}
	addFixes(pendingFixes)
	// Only `/spec abort` cancels a running loop (see runSpecTurn).
	stopped := func() (PromptResponse, error) {
		r.save(context.Background())
		jobs := ""
		if names := a.stopJobsSince(sid, runStart); len(names) > 0 {
			jobs = " Stopped what it ran in the background: " + strings.Join(names, ", ") + "."
		}
		a.say(context.Background(), sid, "⏹ **/spec aborted.** What the round in flight did so far stays in the project; `/spec` continues from it."+jobs+"\n")
		return PromptResponse{StopReason: "cancelled"}, nil
	}

	maxBlocked := cfg.MaxBlocked
	if maxBlocked <= 0 {
		maxBlocked = defaultSpecMaxBlocked
	}
	for consecutive, round := 0, 1; ; round++ {
		if err := ctx.Err(); err != nil {
			return stopped()
		}
		// Re-read every round: the user may edit the spec or the code in between.
		if err := r.scan(); err != nil {
			r.say(ctx, "⚠ /spec: reading the spec: "+err.Error()+"\n")
			break
		}
		r.dropBuiltAnswers(ctx)
		covered, testFiles, err := specCoverage(r.outAbs, r.idx.order)
		if err != nil {
			r.say(ctx, "⚠ /spec: scanning "+cfg.OutDir+": "+err.Error()+"\n")
			break
		}
		// The last round has committed and is in the ledger: the clean place to honour a stop.
		if sess.takeSpecStop() {
			r.say(ctx, fmt.Sprintf("\n⏹ **/spec stopped** as asked, after %d round(s). Nothing is half done: every finished item is committed and in the ledger. `/spec` resumes with the next item.\n\n", round-1))
			r.say(ctx, renderSpecStatus(cfg, r.idx, testFiles, r.testCmd())+"\n")
			r.save(ctx)
			break
		}
		w := r.pickWork(ctx, covered, testFiles)
		if w.Item == "" {
			if r.vanished {
				break // the change report said why; "finished" would vouch for a spec that is not there
			}
			if !r.completionChecked {
				r.completionChecked = true
				reopened, err := r.completionCheck(ctx)
				if err != nil {
					return stopped()
				}
				if len(reopened) > 0 {
					r.say(ctx, fmt.Sprintf("\n🔍 %d item(s) do not do all their spec says yet and are open again: %s\n\n", len(reopened), strings.Join(reopened, ", ")))
					continue
				}
			}
			// Once a run, before the final pass: what the rounds' gates let through
			// (helpers copied between tests, files grown past the budget a little at a time).
			if !r.cleanedUp {
				r.cleanedUp = true
				if d := measureSpecDebt(r.outAbs, cfg); d.overLines+d.dead+d.copies > 0 {
					r.cleanup = true
					continue
				}
			}
			if f := cfg.Final; f == nil || f.Items != len(cfg.Items) || f.Blocked != r.notDone() {
				if err := r.finalPass(ctx); err != nil {
					return stopped()
				}
			}
			r.say(ctx, fmt.Sprintf("\n✅ **/spec finished**: every item in `%s/` is covered by a passing test, blocked in this run, or waiting on a question.", cfg.SpecDir))
			if open := specOpenQuestions(r.idx); len(open) > 0 {
				r.say(ctx, fmt.Sprintf(" %d question(s) wait on your answer in `%s/%s`; /spec asks them when it starts next.", len(open), cfg.SpecDir, specQuestionsFile))
				stale := 0
				for _, q := range open {
					if specStaleNote(q) != "" {
						stale++
					}
				}
				if stale > 0 {
					r.say(ctx, fmt.Sprintf(" %d of them were asked by another codehalter than this one; `/spec status` names them.", stale))
				}
			}
			if len(r.blocked) > 0 {
				r.say(ctx, fmt.Sprintf(" %d item(s) blocked in this run; the next /spec tries them again.", len(r.blocked)))
			}
			if cfg.Final != nil {
				r.say(ctx, fmt.Sprintf(" `%s/README.md` says how to build, run and test it.", cfg.OutDir))
			}
			r.say(ctx, "\n\n")
			break
		}
		addFixes(a.prepareChecks(ctx, sess, sid))

		w.LintMissing = r.lintMissing
		if w.Mode == specModeItem || w.Mode == specModeChange {
			w.Flaky, w.Isolation, w.Snapshot, w.CacheDirs = cfg.Flaky, cfg.Isolation, cfg.Snapshot, cfg.CacheDirs
		}
		prompt, head := a.specRoundPrompt(sid, cfg, r.idx, w, r.testCmd(), r.lintCmd())
		r.say(ctx, fmt.Sprintf("\n## /spec round %d · %s\n\n", round, head))
		mark, started := sess.toolMark(), time.Now() // the round's own tool calls start here
		turnErr := a.runPromptTurn(ctx, sess, prompt)
		if isCancelled(turnErr) {
			return stopped()
		}
		// All the checks run once before the round is judged, so what they find costs a
		// turn, not an attempt: one uncalled function once blocked a two-round item. When
		// they find nothing, nothing ran since, and the judgement reuses them.
		var clean *specInspection
		if turnErr == nil && (w.Mode == specModeItem || w.Mode == specModeChange) {
			uses := sess.toolUsesSince(mark)
			res := specRoundResult{Mode: w.Mode, Redo: w.Redo, Committed: true}
			if covered, coveredBy, err := r.inspect(ctx, w, uses, started, true, &res); isCancelled(err) {
				return stopped()
			} else if err == nil {
				if done, _, findings, _ := specDecide(&specConfig{}, w.Item, res, ""); done {
					clean = &specInspection{res, covered, coveredBy}
				} else {
					r.say(ctx, "🔎 Before this round counts: "+firstLine(findings)+"\n")
					turnErr = a.runPromptTurn(ctx, sess, a.renderSpecPrompt(sid, "SPEC-CHECK.md", []string{
						"{{id}}", w.Item, "{{findings}}", findings, "{{out_dir}}", cfg.OutDir, "{{test_cmd}}", r.testCmd()}))
					if isCancelled(turnErr) {
						return stopped()
					}
				}
			}
		}
		// The model call failed, not the item: nothing counts, and the next round would
		// meet the same server. Three items became questions about an image limit.
		var lce *llmCallError
		if errors.As(turnErr, &lce) {
			r.save(ctx)
			r.say(ctx, fmt.Sprintf("\n⏹ **/spec paused**: the LLM request failed, so this round does not count against %s and nothing was recorded: %s\nWhen the server answers again, `/spec` resumes with the same item.\n", w.Item, firstLine(lce.Error())))
			break
		}
		done, block, err := r.finishRound(ctx, w, turnErr, mark, started, clean)
		if isCancelled(err) {
			return stopped()
		}
		if err != nil {
			r.save(ctx) // keeps what reconcile adopted and renamed
			break       // finishRound said why
		}
		switch {
		case done:
			consecutive = 0
		case block:
			consecutive++
		}
		if block && w.Mode == specModeSetup {
			r.say(ctx, "The project setup could not be finished, and every item depends on it. Fix what the block says, then run /spec again.\n")
			break
		}
		if consecutive >= maxBlocked {
			r.say(ctx, fmt.Sprintf("Stopping: %d items in a row did not pass their attempts, which usually means one shared problem (the build, the test command, a missing toolchain). Each has a question in `%s/%s` with what stopped it; `/spec status` lists them.\n", consecutive, cfg.SpecDir, specQuestionsFile))
			break
		}
	}

	a.drainSteer(ctx, sess)
	a.drainFixes(ctx, sid, fixes)
	return end, nil
}

func (a *agent) specResolve(ctx context.Context, sid string, sess *Session, args string) (cfg *specConfig, cmd string, ok bool) {
	say := func(s string) { a.say(ctx, sid, s) }
	cmd, err := parseSpecArgs(args)
	if err != nil {
		say(err.Error() + "\n")
		return nil, "", false
	}
	if cfg, err = loadSpecConfig(sess.Cwd); err != nil {
		say("⚠ " + err.Error() + "\n")
		return nil, "", false
	}
	if cfg != nil {
		return cfg, cmd, true
	}
	specArg, outArg, target, ok := a.specSetupDialog(ctx, sid, sess)
	if !ok {
		return nil, "", false
	}
	specRel, outRel, err := specPaths(sess.Cwd, specArg, outArg)
	if err != nil {
		say("⚠ /spec: " + err.Error() + "\n")
		return nil, "", false
	}
	cfg = &specConfig{SpecDir: specRel, OutDir: outRel, Target: target}
	if err := os.MkdirAll(filepath.Join(sess.Cwd, outRel), 0o755); err != nil {
		say("⚠ /spec: creating " + outRel + ": " + err.Error() + "\n")
		return nil, "", false
	}
	if err := saveSpecConfig(sess.Cwd, cfg); err != nil {
		say("⚠ /spec: " + err.Error() + "\n")
		return nil, "", false
	}
	line := fmt.Sprintf("**/spec** `%s/` → `%s/`", cfg.SpecDir, cfg.OutDir)
	if cfg.Target != "" {
		line += " · target: " + cfg.Target
	}
	say(line + "\n\n")
	return cfg, cmd, true
}

func (r *specRun) preflight(ctx context.Context) bool {
	cfg := r.cfg
	var problems []string
	markers := r.idx.openMarkers(cfg.openMarkers(), cfg.SpecDir)
	if len(markers) > 0 && !cfg.AcceptOpenMarkers {
		shown := markers
		if len(shown) > 10 {
			shown = append(shown[:10:10], fmt.Sprintf("and %d more", len(markers)-10))
		}
		problems = append(problems, fmt.Sprintf("The spec still has %d open-decision marker(s) (%s): %s. Every round would settle those by itself.",
			len(markers), strings.Join(cfg.openMarkers(), "/"), strings.Join(shown, ", ")))
	}
	if ign := specIgnoredProbes(ctx, r.sess.Cwd, cfg.OutDir, r.idx); len(ign) > 0 {
		problems = append(problems, fmt.Sprintf("git would ignore files the rewrite creates, so the per-item commits would silently leave them out: %s. Anchor those rules to where the old code writes (a leading `/`, e.g. `/cut/`), or scope them to its directory.",
			strings.Join(ign, "; ")))
	}
	if len(problems) == 0 {
		return true
	}
	r.say(ctx, "**/spec pre-flight**\n\n- "+strings.Join(problems, "\n- ")+"\n\n")
	ok, tcId, err := r.a.askYesNoWithCard(ctx, r.sid, "Start the spec loop anyway?", "think", "Start anyway", "Stop")
	if err != nil {
		r.a.FailToolCall(ctx, r.sid, tcId, err.Error())
		return false
	}
	r.a.CompleteToolCall(ctx, r.sid, tcId, []ToolCallContent{TextContent(map[bool]string{true: "Starting", false: "Stopped"}[ok])})
	if ok && len(markers) > 0 {
		cfg.AcceptOpenMarkers = true
		r.save(ctx)
	}
	return ok
}

// pickWork returns an empty Item when nothing is left. Deletions go first so no later round
// builds on code the spec dropped.
func (r *specRun) pickWork(ctx context.Context, covered map[string]string, testFiles int) specWork {
	cfg := r.cfg
	delta := specReconcile(cfg, r.idx, covered)
	if rep := renderSpecDelta(delta); rep != "" && rep != r.lastDelta {
		r.say(ctx, rep)
		r.lastDelta = rep
	}
	r.vanished = delta.Vanished

	skip := func(id string) bool { return r.blocked[id] != "" || r.idx.asked(id) }
	firstOpen := func(ids []string) string {
		for _, id := range ids {
			if !skip(id) {
				return id
			}
		}
		return ""
	}
	removed := ""
	if !delta.Vanished {
		removed = firstOpen(delta.Removed)
	}
	changed := firstOpen(delta.Changed)

	var w specWork
	split := ""
	if len(cfg.Refactor) > 0 {
		if split = specSplitTargets(r.outAbs, cfg); split == "" {
			cfg.Refactor = nil // split since, by hand or by a round
		}
	}
	switch {
	case r.testCmd() == "" || testFiles == 0:
		w = specWork{Item: specSetupID, Mode: specModeSetup}
	case split != "":
		w = specWork{Item: specRefactorID, Mode: specModeRefactor, Debt: measureSpecDebt(r.outAbs, cfg)}
		w.Debt.targets = split
	case r.cleanup:
		w = specWork{Item: specRefactorID, Mode: specModeRefactor, Debt: measureSpecDebt(r.outAbs, cfg)}
	case removed != "":
		w = specWork{Item: removed, Mode: specModeRemove}
		w.Note = specRemovedText(ctx, r.sess.Cwd, cfg, w.Item)
	case changed != "":
		w = specWork{Item: changed, Mode: specModeChange}
		// The edit since the item was built, so the round sees what changed, not the section again.
		// Against the working tree, not HEAD: the user's spec edit is usually not committed yet, and a
		// round given an empty diff built another bullet of the section instead of the edited one.
		if commit := cfg.Items[w.Item].Commit; commit != "" {
			doc := cfg.SpecDir + "/" + r.idx.docs[r.idx.items[w.Item].Doc].rel
			if out, err := specGit(ctx, r.sess.Cwd, "diff", commit, "--", doc); err != nil {
				slog.Debug("spec: diff of a changed item", "item", w.Item, "err", err)
			} else {
				w.Note = strings.TrimSpace(clipBytes(out, specSpecDiffBytes))
			}
		}
	default:
		w.Item = nextSpecItem(r.idx, cfg, skip)
	}
	w.Answered = r.idx.answered(w.Item)
	w.Redo = cfg.Redo[w.Item] != ""
	w.Reason = r.reasons[w.Item]
	// The differences stay in the reason on every attempt; a failed attempt adds why it failed.
	if found, ok := strings.CutPrefix(cfg.Redo[w.Item], specCheckMark); ok {
		w.Reason = strings.TrimSpace("The completion check found that the program does not do all this item's spec text says yet, though its tests pass. Build what is missing, in the program, not in a test; where the spec pictures a screen, look at yours next to the picture. What is missing:\n\n" + found + "\n\n" + w.Reason)
	} else if w.Reason == "" && w.Redo {
		w.Reason = specRedoReason
	}
	return w
}

// specBaseVars: noTarget stands in for an empty target; contextLead/contextTail wrap the rules list.
func specBaseVars(cfg *specConfig, idx *specIndex, testCmd, noTarget, contextLead, contextTail string) []string {
	target := cfg.Target
	if target == "" {
		target = noTarget
	}
	context := ""
	if names := cfg.context(idx); len(names) > 0 {
		// A new slice: cfg.context may hand back cfg.Context, which is saved.
		files := make([]string, len(names))
		for i, f := range names {
			files[i] = "`" + cfg.SpecDir + "/" + f + "`"
		}
		context = contextLead + strings.Join(files, ", ") + contextTail
	}
	var docs []string
	for _, d := range idx.docs {
		docs = append(docs, "`"+cfg.SpecDir+"/"+d.rel+"`")
	}
	return []string{"{{spec_dir}}", cfg.SpecDir, "{{out_dir}}", cfg.OutDir, "{{target}}", target,
		"{{test_cmd}}", testCmd, "{{context}}", context, "{{files}}", strings.Join(docs, ", ")}
}

const specNoTargetBuilt = "No technology was given with /spec; the project in the output directory is what it is."

func (a *agent) renderSpecPrompt(sid, file string, vars []string) string {
	s := strings.NewReplacer(vars...).Replace(a.loadPromptFile(sid, file))
	// Empty optional placeholders leave blank-line runs.
	for strings.Contains(s, "\n\n\n") {
		s = strings.ReplaceAll(s, "\n\n\n", "\n\n")
	}
	return s
}

// specFinalPrompt: blocked is the run's blocked items with why; the open questions come from idx.
func (a *agent) specFinalPrompt(sid string, cfg *specConfig, idx *specIndex, testCmd string, blocked map[string]string) string {
	var lines []string
	for _, id := range idx.order {
		if why := blocked[id]; why != "" {
			lines = append(lines, "- "+id+": "+why)
		}
	}
	for _, q := range specOpenQuestions(idx) {
		lines = append(lines, "- "+q.ID+": waits on the user's answer to \""+q.Question+"\" in "+cfg.SpecDir+"/"+specQuestionsFile)
	}
	list := "none"
	if len(lines) > 0 {
		list = strings.Join(lines, "\n")
	}
	return a.renderSpecPrompt(sid, "SPEC-FINAL.md", append(specBaseVars(cfg, idx, testCmd, specNoTargetBuilt, "Standing rules: ", "."),
		"{{items}}", strconv.Itoa(len(cfg.Items)), "{{blocked_count}}", strconv.Itoa(len(lines)), "{{blocked}}", list))
}

// notDone counts what the final pass lists as not done, so it runs again when that moves.
func (r *specRun) notDone() int { return len(r.blocked) + len(specOpenQuestions(r.idx)) }

// roundRanGreen: the last matching run exited 0 by the terminal's count (a wrapped
// run's exit is its echo's, so it does not match) and nothing changed since.
func (r *specRun) roundRanGreen(uses []ToolUse, cmd string, since time.Time) bool {
	type event struct {
		at    time.Time
		green bool
		since time.Time // nothing may be written after this: a job ran on the code as it started
	}
	// green: the run's own exit, or, when the line echoed it, the last value it echoed.
	green := func(echo *exitEcho, exit0 bool, out string) bool {
		if echo == nil {
			return exit0
		}
		if echo.file != "" {
			b, _ := os.ReadFile(echo.file) // gone: no echo found, so not green
			out = string(b)
		}
		m := regexp.MustCompile(`(?m)^`+regexp.QuoteMeta(echo.label)+`=(\d+)\s*$`).FindAllStringSubmatch(out, -1)
		return len(m) > 0 && m[len(m)-1][1] == "0"
	}
	var evs []event
	for _, u := range uses {
		args := parseArgs(u.Input)
		switch {
		case u.StartedAt.IsZero():
		case u.Name == "edit_file" || u.Name == "write_file":
			p := args.str("path")
			if p != "" && !filepath.IsAbs(p) {
				p = filepath.Join(r.sess.Cwd, p)
			}
			if p != "" && realInside(p, r.outAbs) {
				evs = append(evs, event{at: u.StartedAt})
			}
		// A handed-over run reports its exit as a job run.
		case u.Name == "run_command" && strings.HasPrefix(u.Output, "exit "):
			if ok, echo := testRunMatches(args.str("command"), cmd, r.sess.Cwd, r.outAbs); ok {
				end := u.StartedAt.Add(time.Duration(u.DurationMs) * time.Millisecond)
				evs = append(evs, event{at: end, green: green(echo, strings.HasPrefix(u.Output, "exit 0\n"), u.Output), since: end})
			}
		}
	}
	r.sess.rt.mu.Lock()
	for _, j := range r.sess.rt.jobRuns {
		if ok, echo := testRunMatches(j.cmd, cmd, r.sess.Cwd, r.outAbs); ok && j.ended.After(since) {
			out := ""
			if echo != nil && echo.file == "" {
				b, _ := os.ReadFile(j.log) // gone: no echo found, so not green
				out = string(b)
			}
			evs = append(evs, event{at: j.ended, green: green(echo, j.code == 0, out), since: j.started})
		}
	}
	r.sess.rt.mu.Unlock()
	slices.SortStableFunc(evs, func(x, y event) int { return x.at.Compare(y.at) })
	// Why a round's own run did not count, said once per round: one green run was run again
	// though everything checked out by hand.
	if len(evs) == 0 {
		slog.Info("spec: test run not reused: no matching run this round", "cmd", cmd, "jobRuns", len(r.sess.rt.jobRuns))
		return false
	}
	if last := evs[len(evs)-1]; !last.green {
		slog.Info("spec: test run not reused: the last matching event is not a green run", "at", last.at, "since", last.since, "events", len(evs))
		return false
	}
	// A write after the last run undoes it. Only what git keeps counts: a test run writes
	// its own output into the tree (a rendered video in fixtures/, a scratch project), all
	// of it ignored, and 29 green runs were run again for it. A render's shots are no write.
	ranOn := evs[len(evs)-1].since
	out, err := specGit(context.Background(), r.outAbs, "-c", "core.quotePath=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard")
	if err != nil {
		slog.Info("spec: test run not reused: git ls-files failed", "err", err, "out", truncate(out, 200))
		return false // without git, run the suite rather than guess
	}
	for _, rel := range strings.Split(out, "\x00") {
		if rel == "" || strings.HasPrefix(rel, "shots/") {
			continue
		}
		// A file deleted since counts as a change too.
		if info, err := os.Stat(filepath.Join(r.outAbs, rel)); err != nil || info.ModTime().After(ranOn) {
			slog.Info("spec: test run not reused: a file changed after the run started", "file", rel, "ranOn", ranOn, "statErr", err)
			return false
		}
	}
	slog.Info("spec: test run reused", "ranOn", ranOn)
	return true
}

// echoedExitRe is a trailing `; echo "exit=$?"`, to the output or into a file: the line's
// own exit is then the echo's, and the run's is where the echo wrote it. 76 of 121 full
// suites codehalter ran again were the model's green run ended this way.
var echoedExitRe = regexp.MustCompile(`(?i);\s*echo\s+"?(\w*exit)=\$\?"?(?:\s*>>?\s*(\S+))?\s*$`)

// exitEcho says where a run echoed its exit code: label, and file ("" for its output).
type exitEcho struct{ label, file string }

// testRunMatches: the terminal's cwd is the project root, so a run without `cd <out> &&`
// only matches when the output directory is the root. echo is set when the line ends in
// an echoed exit code.
func testRunMatches(line, cmd, cwd, outAbs string) (ok bool, echo *exitEcho) {
	line = strings.TrimSpace(line)
	if m := echoedExitRe.FindStringSubmatchIndex(line); m != nil {
		echo = &exitEcho{label: line[m[2]:m[3]]}
		if m[4] >= 0 {
			echo.file = line[m[4]:m[5]]
			if !filepath.IsAbs(echo.file) {
				echo.file = filepath.Join(outAbs, echo.file)
			}
		}
		line = strings.TrimSpace(line[:m[0]])
	}
	dir := cwd
	if strings.HasPrefix(line, "cd ") {
		rest := strings.TrimSpace(line[3:])
		i := strings.Index(rest, "&&")
		if i < 0 {
			return false, nil
		}
		d := strings.Trim(strings.TrimSpace(rest[:i]), "'\"")
		if !filepath.IsAbs(d) {
			d = filepath.Join(cwd, d)
		}
		dir = d
		line = strings.TrimSpace(rest[i+2:])
	}
	if filepath.Clean(dir) != filepath.Clean(outAbs) {
		return false, nil
	}
	if !strings.HasPrefix(line, cmd) {
		return false, nil
	}
	tail := strings.TrimSpace(line[len(cmd):])
	// Only redirections may follow: `> f`, `>> f`, `2>&1`, `2> f`.
	for _, tok := range strings.Fields(tail) {
		switch {
		case tok == "2>&1", strings.HasPrefix(tok, ">"), strings.HasPrefix(tok, "2>"):
		case strings.ContainsAny(tok, ";&|(`$"):
			return false, nil
		default:
			// a redirection's file name, which must have followed a `>`
			if !strings.Contains(tail, ">") {
				return false, nil
			}
		}
	}
	return true, echo
}

// uiSourceExt keeps a README that mentions libadwaita from counting as a screen.
var uiSourceExt = map[string]bool{".rs": true, ".py": true, ".go": true, ".c": true, ".cc": true, ".cpp": true, ".h": true, ".hpp": true, ".ts": true, ".tsx": true, ".js": true, ".jsx": true, ".vue": true, ".svelte": true, ".swift": true, ".kt": true, ".ui": true, ".blp": true, ".qml": true, ".slint": true}

var uiMarkers = []string{"gtk::", "adw::", "use gtk", "use adw", "gtk4::", "libadwaita", "QtWidgets", "QWidget", "#include <Q", "from PyQt", "from PySide", "import tkinter", "egui::", "iced::", "slint::", "fltk::"}

// uiEditedUnseen ignores test code: a widget test imports the toolkit too.
func uiEditedUnseen(uses []ToolUse, cwd string) []string {
	seen := map[string]bool{}
	var files []string
	for _, u := range uses {
		if u.ImageID != "" || u.SameImageAs != "" {
			return nil // a screenshot, or a render codehalter attached (attachRenderedScreen), maybe one already in view
		}
		switch u.Name {
		case "screenshot":
			return nil
		case "edit_file", "write_file":
			path := parseArgs(u.Input).str("path")
			if path == "" || seen[path] || !uiSourceExt[strings.ToLower(filepath.Ext(path))] {
				continue
			}
			seen[path] = true
			abs := path
			if !filepath.IsAbs(abs) {
				abs = filepath.Join(cwd, abs)
			}
			data, err := os.ReadFile(abs)
			if err != nil {
				continue
			}
			text := string(data)
			text = strings.TrimSuffix(text, testSourceText(strings.TrimPrefix(path, cwd+string(filepath.Separator)), text))
			if slices.ContainsFunc(uiMarkers, func(m string) bool { return strings.Contains(text, m) }) {
				files = append(files, path)
			}
		}
	}
	return files
}

const specRedoReason = "The user sent this item back with /spec redo. It was implemented and its test passes, but what was built does not do what the spec says: a screen without its widgets, a button without its wire, a flow that cannot be reached from the UI. Rebuild it against the spec text below under the rules above. Keep and extend the existing code and tests where they are right. Where AGENT.md describes the old state as the design, correct that line, in a line; do not add notes about what this round built."

func (a *agent) specAuditPrompt(sid string, cfg *specConfig, idx *specIndex, testCmd string) string {
	// Every id verbatim: named from memory, the model invents them.
	var ids strings.Builder
	for d, doc := range idx.docs {
		var in []string
		for _, id := range idx.order {
			if idx.items[id].Doc == d {
				in = append(in, "`"+id+"`")
			}
		}
		if len(in) > 0 {
			fmt.Fprintf(&ids, "- `%s`: %s\n", doc.rel, strings.Join(in, ", "))
		}
	}
	return a.renderSpecPrompt(sid, "SPEC-REDO.md", append(specBaseVars(cfg, idx, testCmd, specNoTargetBuilt, "Standing rules: ", "."),
		"{{ids}}", strings.TrimRight(ids.String(), "\n")))
}

const (
	// A request or an edit is evidence, not the whole file: the model reads the file itself.
	specVerifyTextMax = 800
	// One round's worth of changes; more goes into further rounds.
	specVerifyPartMax = 48000
)

// specVerifyGroups is what one session did in chat since the check: each request that
// changed a file, with the changes, as pieces no bigger than a part. A request with more
// edits than that is repeated, so no edit is read without what it was for. Edits to the
// spec and to .codehalter are left out.
func specVerifyGroups(s *Session, specDir string, since time.Time, partMax int) []string {
	inside := func(path, dir string) bool {
		rel := strings.TrimPrefix(filepath.ToSlash(path), filepath.ToSlash(s.Cwd)+"/")
		return rel == dir || strings.HasPrefix(rel, dir+"/")
	}
	head := "### Session " + s.ID + "\n"
	var groups []string
	group, request, round := "", "", true
	flush := func() {
		if group != "" {
			groups = append(groups, group)
			group = ""
		}
	}
	for _, m := range s.Messages {
		switch m.Origin {
		case originChat:
			flush()
			request, round = m.Content, false
		case originAuto:
			flush()
			round = true
		}
		// No chat request yet: a session from before origins, whose edits cannot be told apart.
		if m.Role == "user" || request == "" || round || !m.StartedAt.After(since) {
			continue
		}
		for _, u := range m.ToolUses {
			if u.Failed || (u.Name != "edit_file" && u.Name != "write_file") {
				continue
			}
			var in struct {
				Path string `json:"path"`
			}
			if json.Unmarshal([]byte(u.Input), &in) != nil || in.Path == "" || inside(in.Path, specDir) || inside(in.Path, sessionDir) {
				continue
			}
			line := fmt.Sprintf("- %s %s: %s\n", u.Name, in.Path, truncate(u.Input, specVerifyTextMax))
			if group != "" && len(group)+len(line) > partMax {
				flush()
			}
			if group == "" {
				group = fmt.Sprintf("%sRequest: %s\n", head, truncate(request, specVerifyTextMax))
			}
			group += line
		}
	}
	flush()
	// A fold took the messages it replaced; only one newer than the check can hide changes.
	if s.Summary != "" && len(s.Messages) > 0 && s.Messages[0].StartedAt.After(since) {
		groups = append([]string{fmt.Sprintf("%sEarlier in this session, the messages themselves are gone, only this summary: %s\n", head, truncate(s.Summary, specVerifyTextMax))}, groups...)
	}
	return groups
}

// specVerifyParts goes over the sessions newer than the last check, oldest first, and
// packs what they changed into parts of at most partMax.
func specVerifyParts(cwd, specDir string, since time.Time, partMax int) ([]string, error) {
	infos, err := listSessions(cwd)
	if err != nil {
		return nil, err
	}
	var ids []string
	for _, info := range infos {
		if st, err := os.Stat(sessionPath(cwd, info.SessionId, "toml")); err == nil && st.ModTime().After(since) {
			ids = append(ids, info.SessionId)
		}
	}
	slices.Sort(ids) // an id starts with its date
	var parts []string
	part := ""
	for _, id := range ids {
		s, err := loadSession(cwd, id)
		if err != nil {
			slog.Warn("spec verify: unreadable session", "id", id, "err", err)
			continue
		}
		for _, g := range specVerifyGroups(s, specDir, since, partMax) {
			if part != "" && len(part)+len(g) > partMax {
				parts = append(parts, part)
				part = ""
			}
			part += g + "\n"
		}
	}
	if part != "" {
		parts = append(parts, part)
	}
	return parts, nil
}

// specVerify is a report and nothing else: no fence and no preflight, since it builds
// and changes nothing, and which side of a contradiction wins is the user's.
func (a *agent) specVerify(ctx context.Context, r *specRun) (PromptResponse, error) {
	end := PromptResponse{StopReason: "end_turn"}
	r.sess.saveOrLog() // this session's own changes are read from its file
	var since time.Time
	if r.cfg.VerifiedAt != nil {
		since = *r.cfg.VerifiedAt
	}
	parts, err := specVerifyParts(r.sess.Cwd, r.cfg.SpecDir, since, specVerifyPartMax)
	if err != nil {
		r.say(ctx, "⚠ /spec verify: "+err.Error()+"\n")
		return end, nil
	}
	if len(parts) == 0 {
		r.say(ctx, "Nothing to verify: no chat session changed a file since the last check.\n")
		return end, nil
	}
	// Taken before the turns: a change another session makes meanwhile counts for the next check.
	checked := time.Now()
	r.sess.rt.mu.Lock()
	r.sess.rt.specVerify = true
	r.sess.rt.mu.Unlock()
	defer func() {
		r.sess.rt.mu.Lock()
		r.sess.rt.specVerify = false
		r.sess.rt.mu.Unlock()
	}()
	for i, changes := range parts {
		label := ""
		if len(parts) > 1 {
			label = fmt.Sprintf(" · part %d of %d", i+1, len(parts))
		}
		r.say(ctx, "\n## /spec verify"+label+" · the chat changes since the last check against `"+r.cfg.SpecDir+"/`\n\n")
		prompt := a.renderSpecPrompt(r.sid, "SPEC-VERIFY.md", append(specBaseVars(r.cfg, r.idx, r.testCmd(), specNoTargetBuilt, "Standing rules: ", "."),
			"{{changes}}", changes))
		turnErr := a.runPromptTurn(ctx, r.sess, prompt)
		if isCancelled(turnErr) {
			return PromptResponse{StopReason: "cancelled"}, nil
		}
		// The check stays where it was, so the next one reads every part again.
		if turnErr != nil {
			r.say(ctx, fmt.Sprintf("⚠ /spec verify stopped at part %d of %d: %v\n", i+1, len(parts), turnErr))
			return end, nil
		}
	}
	r.cfg.VerifiedAt = &checked
	if err := saveSpecConfig(r.sess.Cwd, r.cfg); err != nil {
		r.say(ctx, "⚠ /spec verify: "+err.Error()+"\n")
	}
	return end, nil
}

func (r *specRun) finalPass(ctx context.Context) error {
	cfg := r.cfg
	prompt := r.a.specFinalPrompt(r.sid, cfg, r.idx, r.testCmd(), r.blocked)
	r.say(ctx, "\n## /spec final pass · build, run and write the README\n\n")
	turnErr := r.a.runPromptTurn(ctx, r.sess, prompt)
	if isCancelled(turnErr) {
		return turnErr
	}
	if turnErr != nil {
		r.say(ctx, "⚠ final pass: the round ended with an error: "+firstLine(turnErr.Error())+". It runs again on the next /spec.\n")
		return nil
	}
	pass, tail := r.a.runSpecTests(ctx, r.sid, r.outAbs, cfg.OutDir, r.testCmd())
	if err := ctx.Err(); err != nil {
		return err
	}
	if !pass {
		r.say(ctx, "⚠ final pass: the test command did not pass afterwards, so it is not recorded and runs again on the next /spec. The end of its output:\n"+tail+"\n")
		return nil
	}
	sha := r.a.specCommit(ctx, r.sid, r.sess.Cwd, cfg, r.idx, "final pass", specModeItem)
	cfg.Final = &specFinal{Items: len(cfg.Items), Blocked: r.notDone(), Commit: sha, At: time.Now().UTC(), Version: versionStamp()}
	r.save(ctx)
	r.say(ctx, "✅ final pass done.\n")
	return nil
}

// finishRound's err means cancelled, or a scan failure it already reported.
// mark is the round's start in the session's tool log (toolMark).
// specInspection is a pass of the checks that found nothing.
type specInspection struct {
	res       specRoundResult
	covered   map[string]string
	coveredBy string
}

func (r *specRun) finishRound(ctx context.Context, w specWork, turnErr error, mark int, started time.Time, clean *specInspection) (done, block bool, err error) {
	cfg, item := r.cfg, w.Item
	uses := r.sess.toolUsesSince(mark)
	res := specRoundResult{Mode: w.Mode, Redo: w.Redo}
	var covered map[string]string
	var coveredBy string
	var q *specQuestionError
	if clean != nil {
		res, covered, coveredBy = clean.res, clean.covered, clean.coveredBy
		res.Committed = false // what the commit below says
	} else if errors.As(turnErr, &q) {
		res.Question = q.Q.Question
	} else {
		if turnErr != nil {
			res.TurnErr = turnErr.Error()
		}
		if covered, coveredBy, err = r.inspect(ctx, w, uses, started, false, &res); err != nil {
			return false, false, err
		}
	}

	// Commit before deciding: whether anything changed is the verdict for a change round.
	sha := ""
	if res.TurnErr == "" {
		sha = r.a.specCommit(ctx, r.sid, r.sess.Cwd, cfg, r.idx, item, w.Mode)
		res.Committed = sha != ""
	}
	// A round that reformats the whole project buries its own change: one ran `cargo fmt`, and its
	// commit touched 859 files no edit tool had opened, every line of them then counted as the
	// round's own by the lint gate. Said, so the user sees it; the rules ask rounds not to.
	if sha != "" {
		if out, err := specGit(ctx, r.sess.Cwd, "show", "--name-only", "--format=", sha); err == nil {
			edited := map[string]bool{}
			for _, u := range uses {
				if u.Name != "edit_file" && u.Name != "write_file" {
					continue
				}
				p := parseArgs(u.Input).str("path")
				if rel, err := filepath.Rel(r.sess.Cwd, p); filepath.IsAbs(p) && err == nil {
					p = rel
				}
				edited[filepath.ToSlash(filepath.Clean(p))] = true
			}
			var others []string
			for _, f := range strings.Fields(out) {
				if !edited[f] {
					others = append(others, f)
				}
			}
			if len(others) > specUneditedFilesSaid {
				r.a.logSession(r.sid, "SPEC", "%s: commit %s changed %d files no edit tool touched", item, sha, len(others))
				r.say(ctx, fmt.Sprintf("⚠ the commit of %s changed %d files that no edit in the round touched (%s, …): a command rewrote them, most likely a formatter run over the whole project. Look at `git show --stat %s`.\n", item, len(others), strings.Join(others[:3], ", "), sha[:min(len(sha), 10)]))
			}
		}
	}
	done, block, reason, fails := specDecide(cfg, item, res, r.fails[item])
	// An over-size file the item had to grow is the code's shape, not the item: the
	// next round splits it, and a round that failed only on it does not count. A file
	// already split since an item last passed is not split again.
	if w.Mode != specModeRefactor && !done {
		var due []string
		for _, f := range res.Oversized {
			if !slices.Contains(cfg.Refactored, f) && !slices.Contains(cfg.Refactor, f) {
				due = append(due, f)
			}
		}
		if len(due) > 0 {
			cfg.Refactor = append(cfg.Refactor, due...)
			if fails == "oversize" {
				if cfg.Attempts[item]--; cfg.Attempts[item] <= 0 {
					delete(cfg.Attempts, item)
				}
				block = false
			}
			r.say(ctx, fmt.Sprintf("✂ %s is too big to add to; the next round splits it, then %s goes on.\n", strings.Join(due, ", "), item))
		}
	}
	if r.fails == nil {
		r.fails = map[string]string{}
	}
	r.fails[item] = fails
	if done || block {
		delete(cfg.Bases, item)
		delete(r.fails, item)
		delete(cfg.Attempts, item)
		delete(r.reasons, item)
	}
	title := item
	if it := r.idx.items[item]; it != nil && it.Title != "" {
		title = it.Title
	} else if led, ok := cfg.Items[item]; ok && led.Title != "" {
		title = led.Title
	}
	switch {
	case block && w.Mode == specModeRefactor:
		// A refactor is not an item: it never blocks the loop.
		r.refactorOver()
		block = false
		r.say(ctx, fmt.Sprintf("↷ refactor round did not get through: %s. The work goes on.\n", firstLine(reason)))
	case done:
		delete(cfg.Redo, item)
		switch w.Mode {
		case specModeRemove:
			delete(cfg.Items, item)
			r.say(ctx, fmt.Sprintf("🗑 %s removed: the spec no longer has it.\n", item))
		case specModeSetup:
			r.say(ctx, "✅ project setup is done.\n")
		case specModeRefactor:
			r.refactorOver()
			r.say(ctx, "✅ refactor done: "+res.Debt+"\n")
		default:
			if coveredBy == "" {
				coveredBy = covered[item]
			}
			if w.Flaky != "" && cfg.Flaky == w.Flaky {
				cfg.Flaky = "" // the round that was asked to fix it is through
			}
			if w.Isolation != "" && cfg.Isolation == w.Isolation {
				cfg.Isolation = ""
			}
			if w.Snapshot != "" && cfg.Snapshot == w.Snapshot {
				cfg.Snapshot = ""
			}
			cfg.Refactored = nil
			// The fingerprint below is taken without the answers, so their going is no change to the spec.
			r.dropAnswers(ctx, item)
			cfg.Items[item] = specLedger{
				Hash:      specItemHash(r.idx, item),
				Title:     r.idx.items[item].Title,
				File:      r.idx.docs[r.idx.items[item].Doc].rel,
				CoveredBy: coveredBy,
				Commit:    sha,
				At:        time.Now().UTC(),
				Version:   versionStamp(),
				Named:     true,
			}
			r.say(ctx, fmt.Sprintf("✅ %s is covered.\n", item))
		}
	case block && q != nil && q.Problem == "":
		// Not a block: the item waits in QUESTIONS.md, where the answer becomes spec.
		// Questions in a row are no shared failure, so they do not stop the loop.
		block = w.Mode == specModeSetup
		q.Q.ID = item
		if err := appendSpecQuestion(filepath.Join(r.sess.Cwd, cfg.SpecDir), title, q.Q); err != nil {
			r.blocked[item] = "the planner asked a question, and writing it to " + specQuestionsFile + " failed: " + err.Error()
			r.say(ctx, fmt.Sprintf("⛔ %s blocked for this run: %s\nThe question: %s\n", item, r.blocked[item], q.Q.Question))
			break
		}
		r.say(ctx, fmt.Sprintf("❓ %s waits on your answer: %s\nIt is in `%s/%s` with the spec text it rests on and the options; the next /spec asks it, or write the answer there.\n", item, q.Q.Question, cfg.SpecDir, specQuestionsFile))
	case block && w.Mode != specModeSetup:
		// A stuck item becomes a question too: whether its cause is gone, or what
		// gets past it, is the user's to say, and the item waits in the spec.
		if q != nil {
			reason = "the planner needed a decision the spec does not make, but could not ask it answerably (" + q.Problem + "). Its question: " + q.Q.Question
		}
		if err := appendSpecQuestion(filepath.Join(r.sess.Cwd, cfg.SpecDir), title, specStuckQuestion(r.idx, cfg.SpecDir, item, reason)); err != nil {
			r.blocked[item] = firstLine(reason)
			r.say(ctx, fmt.Sprintf("⛔ %s blocked for this run: %s\nWriting its question to %s failed (%v); the next /spec tries it again.\n", item, firstLine(reason), specQuestionsFile, err))
			break
		}
		r.say(ctx, fmt.Sprintf("❓ %s did not pass its attempts: %s\nHow it goes on is a question in `%s/%s`, with what stopped it and the options. It waits there; answer it and run /spec.\n", item, firstLine(reason), cfg.SpecDir, specQuestionsFile))
	case block:
		r.blocked[item] = firstLine(reason)
		r.say(ctx, fmt.Sprintf("⛔ %s blocked for this run: %s\nThe next /spec tries it again.\n", item, firstLine(reason)))
	default:
		r.reasons[item] = reason
		r.say(ctx, fmt.Sprintf("↻ %s is not done yet, one more round: %s\n", item, firstLine(reason)))
	}
	// Set after the clearing above: a round that was asked to fix a snapshot and drew it
	// differently again has not fixed it.
	if len(res.Unsteady) > 0 {
		cfg.Snapshot = strings.Join(res.Unsteady, "\n")
	}
	r.save(ctx)
	return done, block, nil
}

// inspect fills res with what decides the round; review adds the test review, which runs
// only in the in-round check, so what it finds costs a turn, never an attempt.
func (r *specRun) inspect(ctx context.Context, w specWork, uses []ToolUse, started time.Time, review bool, res *specRoundResult) (covered map[string]string, coveredBy string, err error) {
	cfg, item := r.cfg, w.Item
	switch cmd := r.testCmd(); {
	case cmd == "":
		res.TestTail = "no test command found: `" + cfg.OutDir + "/` has no justfile with a test recipe, no Cargo.toml, package.json or go.mod"
	case r.roundRanGreen(uses, cmd, started):
		res.TestsPass = true
		r.say(ctx, fmt.Sprintf("🧪 `%s` passed in the round, after its last change; not run again\n", cmd))
	default:
		// A fresh $TMPDIR for the run, and a look at what it wrote outside it: a test on a fixed
		// path collides with itself run beside it, and the suite cannot go parallel.
		var watch *writeWatch
		var env []string
		if fresh, err := os.MkdirTemp("", "codehalter-tests-"); err != nil {
			slog.Debug("spec: no fresh TMPDIR for the test run", "err", err)
		} else {
			defer func() {
				if err := os.RemoveAll(fresh); err != nil {
					slog.Debug("spec: removing the test run's TMPDIR", "dir", fresh, "err", err)
				}
			}()
			watch, env = watchWrites(r.sess.Cwd, fresh), []string{"TMPDIR=" + fresh}
		}
		res.TestsPass, res.TestTail = r.a.runSpecTests(ctx, r.sid, r.outAbs, cfg.OutDir, cmd, env...)
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		// The same code once more: a pass now is a flaky test, not this round's
		// failure. Two such tests failed thirteen rounds that never touched them.
		if !res.TestsPass {
			r.say(ctx, "🧪 running the suite once more, unchanged, to tell a flaky test from a real failure\n")
			again, againTail := r.a.runSpecTests(ctx, r.sid, r.outAbs, cfg.OutDir, cmd, env...)
			if err := ctx.Err(); err != nil {
				return nil, "", err
			}
			if again {
				cfg.Flaky = res.TestTail
				r.say(ctx, "⚠ **Flaky test:** the suite failed, then passed with nothing changed. This round is not held to it; the next item round makes that test deterministic first. The failure:\n```\n"+
					strings.ReplaceAll(tailUTF8(res.TestTail, 1200), "```", "` ` `")+"\n```\n")
				res.TestsPass, res.TestTail = true, ""
			} else {
				res.TestTail = againTail
			}
		}
		// Like a flaky test, no fault of this round's: the next item round isolates them first.
		if watch != nil {
			if strays := watch.strays(); len(strays) > 0 {
				cfg.Isolation = strings.Join(strays, "\n")
				r.say(ctx, "⚠ **Tests not isolated:** the test run wrote outside its own temporary directory: "+strings.Join(strays, ", ")+". This round is not held to it; the next item round makes those tests isolated first.\n")
			}
		}
	}
	// A snapshot recipe makes looking possible; only then is an unseen UI change blind.
	if w.Mode != specModeRemove && justRecipe(r.outAbs, "snapshot") {
		res.UIUnseen = uiEditedUnseen(uses, r.sess.Cwd)
		// A screen item passed on a test of its tooltips while the page was laid out other than
		// its picture: a picture the spec gives is compared, whether the round touched the UI or not.
		pics := specOwnPictures(r.idx.slice(item, cfg.SpecDir))
		for _, pic := range pics {
			if !slices.ContainsFunc(uses, func(u ToolUse) bool { return strings.Contains(u.Output, sideBySideMark+pic) }) {
				res.PicturesUnseen = append(res.PicturesUnseen, pic)
			}
		}
		// Only the final judgement looks, and only when the rest passed: a look costs a render and a call.
		if res.TestsPass && res.TurnErr == "" && len(res.PicturesUnseen) == 0 && (w.Mode == specModeItem || w.Mode == specModeChange) {
			res.PicturesDiffer, res.Unsteady = r.checkPictures(ctx, item, pics, false)
			// …and the screens of the items already done: only those whose render matched before and
			// is different now are looked at (checkPictures).
			seen := map[string]bool{}
			for _, pic := range pics {
				seen[pic] = true
			}
			for _, id := range slices.Sorted(maps.Keys(cfg.Items)) {
				if _, ok := r.idx.items[id]; !ok || id == item || ctx.Err() != nil {
					continue
				}
				var done []string
				for _, pic := range specOwnPictures(r.idx.slice(id, cfg.SpecDir)) {
					if !seen[pic] && cfg.Pictures[pic] != "" {
						seen[pic] = true
						done = append(done, pic)
					}
				}
				broken, unsteady := r.checkPictures(ctx, id, done, true)
				for _, d := range broken {
					res.PicturesBroken = append(res.PicturesBroken, id+"'s "+d)
				}
				res.Unsteady = append(res.Unsteady, unsteady...)
			}
		}
	}
	covered, testFiles, err := specCoverage(r.outAbs, r.idx.order)
	if err != nil {
		r.say(ctx, "⚠ /spec: scanning "+cfg.OutDir+": "+err.Error()+"\n")
		return nil, "", err
	}
	base := cfg.Bases[item]
	if base == "" || cfg.Attempts[item] == 0 {
		base = "HEAD"
		if sha, err := specGit(ctx, r.sess.Cwd, "rev-parse", "HEAD"); err == nil {
			base = strings.TrimSpace(sha)
			if cfg.Bases == nil {
				cfg.Bases = map[string]string{}
			}
			cfg.Bases[item] = base
		}
	}
	ch := specRoundChanges(ctx, r.sess.Cwd, cfg.OutDir, base)
	switch {
	case w.Mode == specModeSetup:
		res.Covered = testFiles > 0
	case w.Mode == specModeRemove || !ch.ok:
		_, res.Covered = covered[item]
	default:
		// An older test that happens to carry the token proves nothing about this round.
		coveredBy = specNamedIn(r.outAbs, item, ch.files())
		res.Covered = coveredBy != ""
	}
	if review && ch.ok && res.TurnErr == "" && (w.Mode == specModeItem || w.Mode == specModeChange) {
		res.TestReview = r.reviewTests(ctx, item, base, ch)
	}
	if ch.ok && res.TurnErr == "" {
		r.gates(ctx, w, ch, res)
	}
	// Last, and only on a round that passed everything else: it costs a filtered test run per change.
	if res.TestsPass && res.Covered && ch.ok && res.TurnErr == "" && (w.Mode == specModeItem || w.Mode == specModeChange) &&
		len(res.Unreachable)+len(res.StandIns)+len(res.Lint)+len(res.Oversize)+len(res.PicturesDiffer)+len(res.PicturesBroken) == 0 {
		res.Unproven = r.unprovenHunks(ctx, item, base, coveredBy, ch)
	}
	return covered, coveredBy, nil
}

func (a *agent) specRoundPrompt(sid string, cfg *specConfig, idx *specIndex, w specWork, testCmd, lintCmd string) (prompt, head string) {
	item, mode, note := w.Item, w.Mode, w.Note
	base := specBaseVars(cfg, idx, testCmd,
		"No technology was given with /spec. Use what the spec implies; where it leaves the choice open, pick a mainstream option and state it in the project README.",
		"Standing rules for every item: ", ". Read them if they are not already in this conversation.")
	lint := "none is set up for this project, so this one is free"
	if lintCmd != "" {
		lint = fmt.Sprintf("`%s`, run from `%s/`", lintCmd, cfg.OutDir)
		if w.LintMissing != "" {
			lint += fmt.Sprintf(". It does not run in this container yet (%s): install it first, the way SKILL-base.md installs tools, and persist the install in `.devcontainer/Dockerfile`", w.LintMissing)
		}
	}
	maxLines := strconv.Itoa(cfg.maxFileLines())
	if cfg.maxFileLines() < 0 {
		maxLines = "any number of" // the budget is off
	}
	base = append(base, "{{lint_cmd}}", lint, "{{max_lines}}", maxLines, "{{growth_slack}}", strconv.Itoa(specFileGrowthSlack))
	previous := ""
	switch {
	case w.Answered != "" && w.Reason != "":
		previous = "## Answered in the spec's " + specQuestionsFile + "\n\n" + w.Answered + "\n\n## The previous round on this item did not count\n\n" + w.Reason + "\n\nFix that first."
	case w.Answered != "":
		previous = "## Answered in the spec's " + specQuestionsFile + "\n\nThe user answered this item's question. The answer is spec: build to it.\n\n" + w.Answered
	case w.Reason != "":
		previous = "## The previous round on this item did not count\n\n" + w.Reason + "\n\nFix that first."
	}
	if w.Isolation != "" {
		previous = strings.TrimSpace("## First: tests that are not isolated\n\ncodehalter ran the test command with a fresh `$TMPDIR`, and the run wrote these outside it:\n\n```\n" +
			strings.ReplaceAll(w.Isolation, "```", "` ` `") + "\n```\n\nA test that writes a fixed path collides with the same test running beside it, so the suite cannot run its test files in parallel. Before this item, find the tests that write these and make each write only into its own temporary directory (the platform's temp-dir call, which follows `$TMPDIR`); where the program itself writes to a fixed place, the test passes it a directory of its own. Delete what the runs left behind.\n\n" + previous)
	}
	if w.CacheDirs != "" {
		previous = strings.TrimSpace("## First: build output git does not ignore\n\ncodehalter left these directories out of the commits: each holds a `CACHEDIR.TAG`, the mark a build tool puts in the directory it builds into, and git does not ignore them:\n\n```\n" +
			strings.ReplaceAll(w.CacheDirs, "```", "` ` `") + "\n```\n\nBuild output is never committed. Before this item, for each of them: if the program or its tests use the project it was built from, add an anchored rule for that build directory to `.gitignore` and check it with `git check-ignore -v`; if nothing uses that project (a scratch build left from trying something), delete the project and its build directory whole.\n\n" + previous)
	}
	if w.Snapshot != "" {
		previous = strings.TrimSpace("## First: a snapshot that is not deterministic\n\ncodehalter ran each of these twice on the same code, and the two pictures differ:\n\n" +
			w.Snapshot + "\n\nA screen that draws differently from run to run cannot be compared with its picture in the spec: the check judges whichever state the render happened to catch, and a screen that was right is reported broken. Before this item, make each of them write the same bytes on every run. The usual cause is a picture taken after a guess: a timer, a fixed number of frames, or the first frame, which catches a setup step (a scroll to the top, a divider placed once its widget has a size, the window taking its size, data loaded in the background) done in one run and not yet in the next. Take the picture at an event the app raises itself: each such step registers as owed when it is scheduled and as done when it ran, the screen is ready at the first painted frame where nothing shown is still owed, and the picture is taken one frame later only if no widget moved in between; otherwise the snapshot exits non-zero naming the step still owed or the widget that moved, and writes no picture. Turn animations off, and run each snapshot in a working directory of its own at a fixed path with a fresh copy of the fixture, so no run sees what an earlier one left and no temporary path shows in the picture. A clock, a random value or the machine's user name drawn on screen is fixed in snapshot mode. Prove it: run the command twice and compare the two files byte for byte (`cmp`).\n\n" + previous)
	}
	if w.Flaky != "" {
		previous = strings.TrimSpace("## First: a flaky test\n\ncodehalter ran the test suite twice on the same code: it failed, then passed. A test that does that fails other rounds at random, which is no fault of theirs. Before this item, find that test and make it deterministic: it must not call a live server (use the project's loopback fakes) or read a status line that other parts of the program also write (assert the state the action itself changes). The usual cause is a wait that guesses: a fixed sleep, a fixed number of event-loop turns, or \"until nothing is pending\", which runs out before a timer, a thread or a child process is done on a busy machine. Replace it with a wait for the condition itself, against a deadline in wall-clock seconds, through the shared test module's wait helper. Fix any other test that waits the same way. The failure from the run that failed:\n\n```\n" +
			strings.ReplaceAll(w.Flaky, "```", "` ` `") + "\n```\n\n" + previous)
	}

	if mode == specModeRemove {
		led := cfg.Items[item]
		title := led.Title
		if title == "" {
			title = item
		}
		coveredBy := led.CoveredBy
		if coveredBy == "" {
			coveredBy = "not recorded; search the output directory for the id"
		}
		old := note
		if old == "" {
			old = "(the old text is not recoverable from git; go by the id and the test that names it)"
		}
		return a.renderSpecPrompt(sid, "SPEC-REMOVE.md", append(base,
			"{{id}}", item, "{{title}}", title, "{{covered_by}}", coveredBy, "{{old_text}}", old,
			"{{previous}}", previous,
		)), "remove " + item + " (gone from the spec)"
	}

	if mode == specModeSetup {
		return a.renderSpecPrompt(sid, "SPEC-SETUP.md", append(base,
			"{{previous}}", previous, "{{items}}", fmt.Sprintf("%d requirement items", len(idx.order)),
		)), "project setup in `" + cfg.OutDir + "/`"
	}

	if mode == specModeRefactor {
		return a.renderSpecPrompt(sid, "SPEC-REFACTOR.md", append(base,
			"{{previous}}", previous, "{{debt}}", w.Debt.String()+".", "{{targets}}", w.Debt.targets,
		)), "refactor `" + cfg.OutDir + "/` · " + w.Debt.String()
	}

	it := idx.items[item]
	sl := idx.slice(item, cfg.SpecDir)
	title := strings.TrimSpace(strings.TrimPrefix(it.Title, item))
	if title == "" {
		title = item
	}
	k, _ := specTallies(cfg, idx)
	done := 0
	for _, t := range k {
		done += t.done
	}
	progress := fmt.Sprintf("%d of %d items covered (flows %d/%d, sections %d/%d, parameters and tools %d/%d)",
		done, len(idx.order), k[specDefHeading].done, k[specDefHeading].total, k[specDefSection].done, k[specDefSection].total, k[specDefTableRow].done, k[specDefTableRow].total)
	screens := ""
	if len(sl.Images) > 0 {
		screens = "Screens this text shows (look at them with `screenshot path=...`): " + strings.Join(sl.Images, ", ") + "\n"
	}
	related := ""
	if len(sl.Related) > 0 {
		related = "Also relevant, read if you need it: " + strings.Join(sl.Related, ", ") + "\n"
	}
	if note != "" {
		change := "## This item was implemented before, and the spec has changed since\n\n" +
			"The code and its test match the OLD text. Update both to the text below; where the diff removes something, remove it from the code too.\n\n```diff\n" +
			note + "\n```"
		if previous != "" {
			change += "\n\n" + previous
		}
		previous = change
	}
	var rows []string
	for _, id := range idx.idsIn(sl.Text) {
		if cited := idx.items[id]; cited != nil && cited.Kind == specDefTableRow && id != item && !cfg.done(id) {
			rows = append(rows, fmt.Sprintf("`%s` → `%s`", id, specTestToken(id)))
		}
	}
	rowTokens := "none open"
	if len(rows) > 0 {
		rowTokens = strings.Join(rows, ", ")
	}
	return a.renderSpecPrompt(sid, "SPEC.md", append(base,
		"{{id}}", item, "{{title}}", title, "{{file}}", cfg.SpecDir+"/"+idx.docs[it.Doc].rel,
		"{{progress}}", progress, "{{token}}", specTestToken(item),
		"{{slice}}", strings.TrimRight(sl.Text, "\n"), "{{screens}}", screens, "{{related}}", related,
		"{{previous}}", previous, "{{row_tokens}}", rowTokens,
	)), fmt.Sprintf("%s %s · %s", item, title, progress)
}

func (r *specRun) gates(ctx context.Context, w specWork, ch specChanges, res *specRoundResult) {
	if w.Mode == specModeItem || w.Mode == specModeChange {
		res.Unreachable = specUnreachable(r.outAbs, ch, loadSpecProgram(r.outAbs))
		res.StandIns = specStandIns(r.outAbs, ch)
	}
	res.Oversize, res.Oversized = specOversize(r.outAbs, r.cfg, ch)
	if cmd := r.lintCmd(); cmd != "" && res.TestsPass {
		r.say(ctx, fmt.Sprintf("🔎 linting: `%s` in `%s/`\n", cmd, r.cfg.OutDir))
		findings, missing := specLint(ctx, r.outAbs, cmd, ch)
		if missing != "" && r.lintMissing == "" {
			r.say(ctx, fmt.Sprintf("⚠ /spec: `%s` does not run here (%s); the next round installs it. `lint_cmd` in .codehalter/spec.toml sets another linter, `lint_cmd = \"off\"` none.\n", cmd, missing))
		}
		r.lintMissing = missing
		if len(findings) > 0 {
			r.say(ctx, fmt.Sprintf("🔎 %d lint finding(s) in lines this round wrote\n", len(findings)))
		}
		res.Lint = findings
	}
	if w.Mode == specModeRefactor {
		after := measureSpecDebt(r.outAbs, r.cfg)
		res.Improved = after.better(w.Debt)
		res.Debt = w.Debt.String() + " → " + after.String()
	}
}

// specCheckVerdictRe reads one line of the completion check's answer: "F1.2: DONE",
// "- `F1.2` - MISSING: the Save button writes nothing" (a dash of any width, or a
// colon). The name is everything before the verdict, so an id with a colon of its
// own (`tool:set_policy: MISSING`) is read whole.
var specCheckVerdictRe = regexp.MustCompile("(?i)^[\\s*>-]*(.+?)\\s*[:\u2014\u2013-]\\s*\\**(DONE|MISSING)\\b\\**[\\s:\u2014\u2013.-]*(.*)$")

// specCheckMark starts a Redo entry the completion check wrote; the rest is what is missing.
const specCheckMark = "completion check: "

// specCheckBatch is how many items of one spec file a completion round checks.
const specCheckBatch = 8

// completionCheck asks, per spec file in batches, whether each done item not yet
// checked does what its text says, in the program and on its pictured screen; a
// named green test proves neither. Missing items reopen, done ones are marked checked.
func (r *specRun) completionCheck(ctx context.Context) (reopened []string, err error) {
	cfg, idx := r.cfg, r.idx
	type batch struct {
		file string
		ids  []string
	}
	var batches []batch
	total := 0
	for _, id := range idx.order {
		// A parameter or tool row is checked through the flows that cite it.
		if it := idx.items[id]; !cfg.done(id) || cfg.Items[id].Checked != "" || it.Kind == specDefTableRow {
			continue
		}
		file := cfg.SpecDir + "/" + idx.docs[idx.items[id].Doc].rel
		if n := len(batches); n == 0 || batches[n-1].file != file || len(batches[n-1].ids) == specCheckBatch {
			batches = append(batches, batch{file: file})
		}
		batches[len(batches)-1].ids = append(batches[len(batches)-1].ids, id)
		total++
	}
	if total == 0 {
		return nil, nil
	}
	r.say(ctx, fmt.Sprintf("\n🔍 Every item is done, blocked in this run or waiting on a question. Checking the %d done item(s) not checked yet against the spec, in %d round(s).\n", total, len(batches)))
	base := specBaseVars(cfg, idx, r.testCmd(), specNoTargetBuilt, "", "")
	for i, b := range batches {
		var list []string
		for _, id := range b.ids {
			it := idx.items[id]
			line := fmt.Sprintf("- `%s` %s (`%s:%d`)", id, strings.TrimSpace(strings.TrimPrefix(it.Title, id)), b.file, it.Line+1)
			if pics := specOwnPictures(idx.slice(id, cfg.SpecDir)); len(pics) > 0 {
				line += "; the spec pictures it: `" + strings.Join(pics, "`, `") + "`"
			}
			list = append(list, line)
		}
		r.say(ctx, fmt.Sprintf("\n## /spec completion check %d of %d · `%s` · %s\n\n", i+1, len(batches), b.file, strings.Join(b.ids, ", ")))
		mark := r.sess.toolMark()
		turnErr := r.a.runPromptTurn(ctx, r.sess, r.a.renderSpecPrompt(r.sid, "SPEC-COMPLETE.md", append(base,
			"{{file}}", b.file, "{{items}}", strings.Join(list, "\n"))))
		if isCancelled(turnErr) {
			return reopened, turnErr
		}
		if turnErr != nil {
			r.say(ctx, fmt.Sprintf("⚠ The completion check of %s failed: %v\n", strings.Join(b.ids, ", "), turnErr))
		}
		// The last verdict per item counts: the executor's respond, or the planner's
		// answer when it looked and answered directly; a closing summary may follow.
		verdicts, found := map[string]string{}, map[string]string{}
		for _, u := range r.sess.toolUsesSince(mark) {
			text := u.Output
			if u.Name == submitPlanToolName {
				text = parseArgs(u.Input).str("answer")
			} else if u.Name != respondToolName {
				continue
			}
			for _, ln := range strings.Split(text, "\n") {
				v := specCheckVerdictRe.FindStringSubmatch(strings.TrimSpace(ln))
				if v == nil {
					continue
				}
				// The item the line names: its exact id, else the one id of the batch it
				// shortens (`§10-parameters#3-project-settings` for `…-tab-controls`) or
				// that it opens with before a title (`F1.2 Save`).
				name, id := strings.Trim(v[1], " `*"), ""
				if slices.Contains(b.ids, name) {
					id = name
				} else {
					for _, cand := range b.ids {
						if strings.HasPrefix(cand, name) || strings.HasPrefix(name, cand+" ") {
							if id != "" {
								id = "" // two fit: neither is meant for sure
								break
							}
							id = cand
						}
					}
				}
				if id != "" {
					verdicts[id], found[id] = strings.ToUpper(v[2]), strings.TrimSpace(v[3])
				}
			}
		}
		for _, id := range b.ids {
			switch {
			case verdicts[id] == "MISSING" && found[id] != "":
				cfg.reopen([]string{id})
				cfg.Redo[id] = specCheckMark + found[id]
				reopened = append(reopened, id)
				r.say(ctx, "↩ "+id+" is not done: "+found[id]+"\n")
			case verdicts[id] == "DONE":
				led := cfg.Items[id]
				led.Checked = time.Now().UTC().Format("2006-01-02") + " " + versionStamp()
				cfg.Items[id] = led
				r.say(ctx, "✅ "+id+" does what the spec says.\n")
			default:
				r.say(ctx, "⚠ "+id+": the check gave no verdict; it stays done and is checked on the next run.\n")
			}
		}
		r.save(ctx)
	}
	return reopened, nil
}

// specOwnPictures: the screenshots in an item's own section. A linked section's
// picture is another item's, and an .svg is a drawing (a proposed state, a diagram).
func specOwnPictures(sl specSlice) []string {
	own, _, _ := strings.Cut(sl.Text, "\n\n--- ")
	var pics []string
	for _, img := range sl.Images {
		if ext := strings.ToLower(filepath.Ext(img)); (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp") && strings.Contains(own, filepath.Base(img)) {
			pics = append(pics, img)
		}
	}
	return pics
}

// runSpecTests is codehalter's own check of a /spec round; env is added to the command's environment.
func (a *agent) runSpecTests(ctx context.Context, sid, outAbs, outRel, cmd string, env ...string) (bool, string) {
	ok, tail, took := a.runCheckCommand(ctx, sid, outAbs, fmt.Sprintf("Checking: %s in %s/", cmd, outRel), cmd, env...)
	switch {
	case ok:
		a.say(ctx, sid, fmt.Sprintf("🧪 tests passed in %s\n", took))
	case ctx.Err() != nil:
		a.say(context.Background(), sid, fmt.Sprintf("🧪 test run cut short by `/spec abort` after %s\n", took))
	default:
		a.say(ctx, sid, fmt.Sprintf("🧪 tests failed after %s\n", took))
	}
	return ok, tail
}

// runCheckCommand runs a check of codehalter's own directly, not in a visible terminal. It
// shows as a card whose last lines follow the run: six minutes of a check that said nothing
// looked like a stuck one. It returns whether the command passed, the tail of its output
// with the exit status, and how long it took.
func (a *agent) runCheckCommand(ctx context.Context, sid, dir, title, cmd string, env ...string) (bool, string, string) {
	tcId := a.StartToolCall(ctx, sid, title, "execute", nil)
	tctx, cancel := context.WithTimeout(ctx, specTestTimeout)
	defer cancel()
	// Registered like a job (id 0): a restart that killed codehalter mid-check left the check's
	// Xvfb running for hours, and the next start stops what such a pid file names. The file's
	// name as $0 identifies the shell; the trailing exit keeps it from exec'ing that name away.
	pidPath := filepath.Join(os.TempDir(), fmt.Sprintf("codehalter-%d-job-0.pid", os.Getpid()))
	c := exec.CommandContext(tctx, specShell(), "-lc", oomVictim+"\n"+cmd+"\nexit $?", filepath.Base(pidPath))
	c.Dir = dir
	if len(env) > 0 {
		c.Env = append(os.Environ(), env...)
	}
	ownProcessGroup(c) // cut short, it is stopped whole: the shell alone left cargo and Xvfb running
	var buf lockedBuffer
	c.Stdout, c.Stderr = &buf, &buf
	start := time.Now()
	err := c.Start()
	if err == nil {
		if werr := os.WriteFile(pidPath, []byte(strconv.Itoa(c.Process.Pid)), 0o644); werr != nil {
			slog.Debug("spec: check's pid file", "err", werr)
		}
		defer removeJobFiles(pidPath)
		done := make(chan error, 1)
		go func() { done <- c.Wait() }()
		tick := time.NewTicker(time.Second)
		shown := ""
	wait:
		for {
			select {
			case err = <-done:
				// A process the run left behind still held its output open: the command itself
				// ended, and its own exit status is the verdict.
				if errors.Is(err, exec.ErrWaitDelay) && c.ProcessState != nil && c.ProcessState.Success() {
					err = nil
				}
				break wait
			case <-tick.C:
				if last := lastLines(buf.Tail(4096), 3); last != shown {
					shown = last
					a.sendUpdate(ctx, sid, toolCallUpdate{Kind: "tool_call_update", ToolCallId: tcId, Status: "in_progress", Content: []ToolCallContent{TextContent(last)}})
				}
			}
		}
		tick.Stop()
		// What a test left running (a fake server it did not stop) goes with the check; a
		// process holding the output open no longer holds the check (WaitDelay).
		endProcessGroup(c)
	}
	out := buf.String()
	if err != nil {
		a.FailToolCall(ctx, sid, tcId, lastLines(out, 3))
	} else {
		a.CompleteToolCall(ctx, sid, tcId, nil)
	}
	tail := collapseStackTraces(out)
	if len(tail) > specTestTailBytes {
		tail = "…" + tailUTF8(tail, specTestTailBytes)
	}
	took := humanDuration(time.Since(start).Milliseconds())
	if err != nil {
		// Always append the exit status: a command that dies before printing leaves an empty tail.
		switch {
		case tctx.Err() == context.DeadlineExceeded:
			tail += fmt.Sprintf("\n[codehalter stopped the test command after %s]", specTestTimeout)
		case strings.TrimSpace(tail) == "":
			tail = fmt.Sprintf("[the command printed nothing and ended with: %v]", err)
		default:
			tail += fmt.Sprintf("\n[%v]", err)
		}
		return false, tail, took
	}
	return true, tail, took
}

// lockedBuffer collects a command's output while another goroutine reads it.
type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lockedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

// Tail is the last n bytes, from a rune's start: the card shows three lines, and a suite
// prints hundreds of KB.
func (l *lockedBuffer) Tail(n int) string {
	l.mu.Lock()
	defer l.mu.Unlock()
	b := l.b.Bytes() // no copy of the whole
	if len(b) > n {
		b = b[len(b)-n:]
	}
	for len(b) > 0 && !utf8.RuneStart(b[0]) {
		b = b[1:]
	}
	return string(b)
}

// lastLines: the last n non-blank lines of out.
func lastLines(out string, n int) string {
	var keep []string
	for _, ln := range slices.Backward(strings.Split(strings.TrimRight(out, "\n"), "\n")) {
		if strings.TrimSpace(ln) == "" {
			continue
		}
		keep = append([]string{ln}, keep...)
		if len(keep) == n {
			break
		}
	}
	return strings.Join(keep, "\n")
}

// specShell runs with -lc: a login shell finds toolchains on the profile PATH
// (rustup's ~/.cargo/bin). Alpine has no bash.
func specShell() string {
	if _, err := exec.LookPath("bash"); err == nil {
		return "bash"
	}
	return "sh"
}

func specGit(ctx context.Context, cwd string, args ...string) (string, error) {
	out, err := exec.CommandContext(ctx, "git", append([]string{"-C", cwd}, args...)...).CombinedOutput()
	return string(out), err
}

// specCommit stages only the output dir and .devcontainer so a user's unrelated change does not
// ride along. "" means nothing to commit, which is how a change round detects no code change.
//
// A directory git does not ignore that holds a `CACHEDIR.TAG`, the mark build tools put in their
// output, is left out and kept in specConfig.CacheDirs, so the next item round makes git ignore
// it: a round built a scratch project under tests/ and committed its 556 MiB `target/` (1161 files),
// which every later `grep -r` of the tests then read.
func (a *agent) specCommit(ctx context.Context, sid, cwd string, cfg *specConfig, idx *specIndex, item string, mode specMode) string {
	git := func(args ...string) (string, error) { return specGit(ctx, cwd, args...) }
	if _, err := git("rev-parse", "--is-inside-work-tree"); err != nil {
		return ""
	}
	paths := []string{cfg.OutDir}
	if fileExists(cwd, ".devcontainer") {
		paths = append(paths, ".devcontainer")
	}
	untracked, err := git(append([]string{"ls-files", "--others", "--exclude-standard", "-z", "--"}, paths...)...)
	if err != nil {
		a.say(ctx, sid, "⚠ /spec: listing the untracked files failed, so nothing is committed: "+firstLine(untracked)+"\n")
		return ""
	}
	var caches []string
	for _, f := range strings.Split(untracked, "\x00") {
		if path.Base(f) == "CACHEDIR.TAG" {
			caches = append(caches, path.Dir(f))
		}
	}
	slices.Sort(caches)
	cfg.CacheDirs = strings.Join(caches, "\n")
	add := append([]string{"add", "-A", "--"}, paths...)
	for _, d := range caches {
		add = append(add, ":(exclude)"+d)
	}
	if len(caches) > 0 {
		a.say(ctx, sid, "⚠ left out of the commit, as build output git does not ignore (each holds a `CACHEDIR.TAG`): "+strings.Join(caches, ", ")+". The next item round makes git ignore them.\n")
	}
	if out, err := git(add...); err != nil {
		a.say(ctx, sid, "⚠ /spec: git add failed: "+firstLine(out)+"\n")
		return ""
	}
	if _, err := git("diff", "--cached", "--quiet"); err == nil {
		return "" // nothing staged
	}
	msg := "spec: " + item
	switch {
	case item == specSetupID:
		msg = "spec: set up " + cfg.OutDir + "/"
	case mode == specModeRefactor:
		msg = "spec: refactor " + cfg.OutDir + "/"
	case mode == specModeRemove:
		msg = "spec: remove " + item
	case idx.items[item] != nil && idx.items[item].Title != "":
		msg = "spec: " + item + " " + strings.TrimPrefix(idx.items[item].Title, item+" ")
	}
	if mode == specModeChange {
		msg = strings.Replace(msg, "spec: ", "spec: update ", 1)
	}
	if out, err := git("commit", "-q", "-m", msg); err != nil {
		a.say(ctx, sid, "⚠ /spec: git commit failed, the work stays uncommitted: "+firstLine(out)+"\n")
		return ""
	}
	a.say(ctx, sid, "📌 committed: "+msg+"\n")
	sha, err := git("rev-parse", "HEAD")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(sha)
}

const specSuggestTimeout = 2 * time.Minute

// suggestSpecTarget asks the model first: a page says things a keyword scan cannot.
func (a *agent) suggestSpecTarget(ctx context.Context, sid, entry string) (outDir, target string) {
	if entry == "" {
		return "", ""
	}
	if conn, _ := a.connForBackgroundLLM(); conn != nil {
		askCtx, cancel := context.WithTimeout(ctx, specSuggestTimeout)
		defer cancel()
		prompt := "Below is the entry page of a software specification that is about to be implemented from scratch.\n\n" +
			"Answer in exactly two lines, nothing else:\n" +
			"out_dir=<one directory name for the new implementation>\n" +
			"target=<the language and toolkit the spec asks for, a few words>\n\n" +
			"Write out_dir=unknown and target=unknown if the page does not say.\n\n---\n" +
			clipBytes(entry, maxLLMInputBytes)
		out, _, _, err := a.llmStream(askCtx, sid, conn.withThinkingDisabled(),
			[]llmMessage{{Role: "user", Content: prompt}}, nil, nil, nil, nil)
		if err != nil {
			slog.Debug("spec setup: the suggestion call failed", "err", err)
		}
		for _, line := range strings.Split(out, "\n") {
			line = strings.TrimSpace(strings.Trim(strings.TrimSpace(line), "`*"))
			if v, ok := strings.CutPrefix(line, "out_dir="); ok {
				outDir = strings.Trim(strings.TrimSpace(v), "`\"/")
			}
			if v, ok := strings.CutPrefix(line, "target="); ok {
				target = strings.Trim(strings.TrimSpace(v), "`\"")
			}
		}
		if strings.EqualFold(outDir, "unknown") {
			outDir = ""
		}
		if strings.EqualFold(target, "unknown") {
			target = ""
		}
	}
	if outDir == "" || target == "" {
		gOut, gTarget := specGuessTarget(entry)
		if outDir == "" {
			outDir = gOut
		}
		if target == "" {
			target = gTarget
		}
	}
	return outDir, target
}

// specSetupDialog uses three cards, not one form: each question's options depend on the previous answer.
func (a *agent) specSetupDialog(ctx context.Context, sid string, sess *Session) (specDir, outDir, target string, ok bool) {
	say := func(s string) { a.say(ctx, sid, s) }
	cands := specDirCandidates(sess.Cwd)
	if len(cands) == 0 {
		say("No specification found: `/spec` looks for a directory holding at least two markdown files. Put the spec in one and run `/spec` again.\n")
		return "", "", "", false
	}
	if len(cands) > 3 {
		cands = cands[:3]
	}
	tcId := a.StartToolCall(ctx, sid, "Which directory holds the specification?", "think", nil)
	answer, err := a.askFormAuto(ctx, sid, tcId, "Which directory holds the specification? Pick one, or type another path.", cands, true)
	if err != nil {
		a.FailToolCall(ctx, sid, tcId, err.Error())
		return "", "", "", false
	}
	specDir = strings.TrimSpace(answer)
	if specDir == "" {
		specDir = cands[0]
	}
	specDir = filepath.Clean(strings.Trim(specDir, "`\""))
	if st, err := os.Stat(filepath.Join(sess.Cwd, specDir)); err != nil || !st.IsDir() {
		a.FailToolCall(ctx, sid, tcId, specDir+" is not a directory in this project")
		say("⚠ /spec: `" + specDir + "` is not a directory in this project.\n")
		return "", "", "", false
	}
	entryRel, entry := specEntryPage(filepath.Join(sess.Cwd, specDir))
	a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("Spec: " + specDir + "/, entry page " + entryRel)})
	say("Reading `" + specDir + "/" + entryRel + "` for what it asks to be built…\n")
	gOut, gTarget := a.suggestSpecTarget(ctx, sid, entry)

	outOpts := specOutDirOptions(sess.Cwd, specDir, gOut)
	var described []string
	for _, d := range outOpts {
		desc := "new"
		if lang, deps := manifestStack(filepath.Join(sess.Cwd, d)); lang != "" {
			desc = "existing " + lang
			if len(deps) > 0 {
				desc += " project: " + strings.Join(deps, ", ")
			}
		}
		described = append(described, "`"+d+"/` ("+desc+")")
	}
	q := "Where should the implementation go? Pick a directory, or type one."
	if len(described) > 0 {
		q += " " + strings.Join(described, "; ") + "."
	}
	tcId2 := a.StartToolCall(ctx, sid, "Where to build?", "think", nil)
	answer2, err := a.askFormAuto(ctx, sid, tcId2, q, outOpts, true)
	if err != nil {
		a.FailToolCall(ctx, sid, tcId2, err.Error())
		return "", "", "", false
	}
	outDir = filepath.Clean(strings.Trim(strings.TrimSpace(answer2), "`\"/ "))
	if outDir == "" || outDir == "." {
		a.FailToolCall(ctx, sid, tcId2, "no directory given")
		say("⚠ /spec: nothing to build into. Run `/spec` again when you know where it should go.\n")
		return "", "", "", false
	}
	a.CompleteToolCall(ctx, sid, tcId2, []ToolCallContent{TextContent("Building into " + outDir + "/")})

	targetOpts := specTargetOptions(sess.Cwd, outDir, gTarget, entry)
	tcId3 := a.StartToolCall(ctx, sid, "Build it with what?", "think", nil)
	answer3, err := a.askFormAuto(ctx, sid, tcId3, "Build `"+outDir+"/` with what? Pick one, or type the language and toolkit.", targetOpts, true)
	if err != nil {
		a.FailToolCall(ctx, sid, tcId3, err.Error())
		return "", "", "", false
	}
	target = strings.Trim(strings.TrimSpace(answer3), "`\"")
	done := "Target: " + target
	if target == "" {
		done = "No target stated"
	}
	a.CompleteToolCall(ctx, sid, tcId3, []ToolCallContent{TextContent(done)})
	return specDir, outDir, target, true
}

func specRemovedText(ctx context.Context, cwd string, cfg *specConfig, id string) string {
	led := cfg.Items[id]
	if led.Commit == "" || led.File == "" {
		return ""
	}
	out, err := specGit(ctx, cwd, "show", led.Commit+":"+cfg.SpecDir+"/"+led.File)
	if err != nil {
		return ""
	}
	return clipBytes(specSectionFromText(out, id), specSpecDiffBytes)
}
