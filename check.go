package main

import (
	"context"
	"fmt"
	"log/slog"
	"strings"
	"time"
)

// The plan's check is one command that proves the project works. The planner names it;
// codehalter runs it, so "done" is no longer the executor's own word: a step that says
// done while it fails is sent back, and each state that passes is saved (snapshot.go).

// checkTimeout bounds one run of the check: one that hangs has failed.
var checkTimeout = 10 * time.Minute // a var so tests can lower it

// maxCheckRefusals: after this many "done" answers with a failing check in one step, the
// step is let through as it is. The next plan is told that the check fails.
const maxCheckRefusals = 2

// checkState is what codehalter knows about the plan's check. Guarded by Session.mu.
type checkState struct {
	goodCommit string // the last snapshot that passed
	goodTree   string
	goodAt     time.Time
	goodCmd    string // the check that passed on goodTree
	passes     int
	lastPassed bool   // the latest run's verdict
	lastTail   string // and the end of its output
	ran        bool
	idle       string // set when the latest run was slow and kept one processor busy (idleProcessorsNote)
}

func (s *Session) setCheck(cmd string) bool {
	cmd = strings.TrimSpace(cmd)
	s.mu.Lock()
	defer s.mu.Unlock()
	if cmd == "" || cmd == s.Check || strings.EqualFold(strings.Trim(cmd, "\"'`. "), "none") {
		return false
	}
	s.Check = cmd
	return true
}

func (s *Session) checkCommand() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Check
}

// checkHasPassed: this check passed before, so a failure now is something that broke. One that never
// passed may need the steps still to come: a step sent back because the tests of the next step were
// missing wrote those too, and the next step then found them done.
func (s *Session) checkHasPassed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.check.goodTree != "" && s.check.goodCmd == s.Check
}

// runPlanCheck runs the check and, when it passes, saves the project as it is. It
// returns whether there is a verdict at all, the verdict, and the end of the output.
func (a *agent) runPlanCheck(ctx context.Context, sess *Session, why string) (ran, passed bool, tail string) {
	cmd := sess.checkCommand()
	if cmd == "" {
		return false, false, ""
	}
	// The same check on the same files gives the same answer: a step that says done
	// right after a checkpoint, or again after a refusal changed nothing, need not wait.
	sess.mu.Lock()
	known := sess.check.goodTree != "" && sess.check.goodCmd == cmd && sess.check.lastPassed
	goodTree, n, lastTail := sess.check.goodTree, sess.check.passes, sess.check.lastTail
	sess.mu.Unlock()
	if known {
		if tree, err := snapTree(sess.Cwd); err == nil && tree == goodTree {
			slog.Info("plan check skipped: files unchanged since it passed", "sid", sess.ID, "why", why)
			a.say(ctx, sess.ID, fmt.Sprintf("✔ Check already passed on these files (%s), state %d\n", why, n))
			return true, true, lastTail
		}
	}
	cctx, cancel := context.WithTimeout(ctx, checkTimeout)
	defer cancel()
	passed, tail, wall, cpu := a.runCheckTimed(cctx, sess.ID, sess.Cwd, "Check ("+why+"): "+cmd, cmd)
	took := humanDuration(wall.Milliseconds())
	if ctx.Err() != nil {
		return false, false, ""
	}
	if !passed && cctx.Err() != nil {
		tail += fmt.Sprintf("\n[codehalter stopped the check after %s: it must finish within that time]", humanDuration(checkTimeout.Milliseconds()))
	}
	sess.mu.Lock()
	sess.check.ran, sess.check.lastPassed, sess.check.lastTail = true, passed, tail
	sess.check.idle = idleProcessorsNote(cpu, wall, false)
	sess.mu.Unlock()
	slog.Info("plan check", "sid", sess.ID, "why", why, "passed", passed, "took", took)
	if !passed {
		a.say(ctx, sess.ID, fmt.Sprintf("✗ Check failed (%s, %s): `%s`\n", why, took, truncate(cmd, 120)))
		return true, false, tail
	}
	note := ""
	if n, err := a.saveGoodState(sess, cmd, why); err != nil {
		slog.Warn("plan check: could not save the passing state", "sid", sess.ID, "err", err)
		note = fmt.Sprintf(" (state not saved: %v)", err)
	} else {
		note = fmt.Sprintf(", state %d saved", n)
	}
	a.say(ctx, sess.ID, fmt.Sprintf("✔ Check passed (%s, %s)%s\n", why, took, note))
	return true, true, tail
}

func (a *agent) saveGoodState(sess *Session, cmd, why string) (int, error) {
	tree, err := snapTree(sess.Cwd)
	if err != nil {
		return 0, err
	}
	sess.mu.Lock()
	same, n := tree == sess.check.goodTree, sess.check.passes
	sess.mu.Unlock()
	if same {
		sess.mu.Lock()
		sess.check.goodCmd = cmd
		sess.mu.Unlock()
		return n, nil
	}
	commit, err := snapCommit(sess.Cwd, "good", tree, fmt.Sprintf("check passed (%s)", why))
	if err != nil {
		return 0, err
	}
	sess.mu.Lock()
	defer sess.mu.Unlock()
	sess.check.goodCommit, sess.check.goodTree, sess.check.goodAt, sess.check.goodCmd = commit, tree, time.Now(), cmd
	sess.check.passes++
	return sess.check.passes, nil
}

// checkRefusalText goes back to an executor that said done while the check fails.
func checkRefusalText(cmd, tail string, left int) string {
	last := ""
	if left == 0 {
		last = "\n\nThis is the last time codehalter asks: the next `respond` ends the step as it is."
	}
	// Three cases, each with its own way out. "Call `respond` again only when it passes" stood beside
	// "a failure from before is not yours: call `respond` and name it", and a model went back and forth
	// between the two for a hundred lines, then changed the code it was told to leave alone.
	return fmt.Sprintf("[codehalter] codehalter ran the plan's check itself and it FAILS:\n\n`%s`\n\n%s\n\n"+
		"- Your change causes it: fix that, or put back the version that passed, then call `respond`.\n"+
		"- It failed before your change too and is not part of the task: leave that code alone and call `respond` now, naming the failure. The step then counts as done.\n"+
		"- This step cannot make it pass: call `respond` with `failed` true and say why.%s",
		cmd, strings.TrimSpace(tail), last)
}

// unchangedSince: the files are as they were at tree, so a step that says done again after a
// refusal has said why, and asking once more gets the same answer.
func (s *Session) unchangedSince(tree string) bool {
	now, err := snapTree(s.Cwd)
	return tree != "" && err == nil && now == tree
}

// checkStatusLine tells a planner where the check stands.
func (s *Session) checkStatusLine() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.Check == "" || !s.check.ran {
		return ""
	}
	saved := "No state that passed it is saved yet."
	if s.check.passes > 0 {
		saved = fmt.Sprintf("The last state that passed it was saved %s ago; codehalter puts that state back at the end of the run if the check still fails then.",
			humanDuration(time.Since(s.check.goodAt).Milliseconds()))
	}
	if s.check.lastPassed {
		line := fmt.Sprintf("The check `%s` PASSED when codehalter last ran it.", s.Check)
		if s.check.idle != "" {
			line += s.check.idle + " If you plan more work, name a `check` that does so."
		}
		return line
	}
	return fmt.Sprintf("The check `%s` FAILED when codehalter last ran it. %s Its output ended:\n%s", s.Check, saved, truncate(strings.TrimSpace(s.check.lastTail), 1200))
}

// settleCheck runs when a turn ends, however it ends: if the project changed since the
// last state that passed and the check fails now, that state is put back. The files as
// they were are kept in the snapshot store, and the message says how to get them.
func (a *agent) settleCheck(sid string, cancelled bool) {
	sess := a.getSession(sid)
	if sess == nil || sess.checkCommand() == "" {
		return
	}
	// Someone at the keyboard who interrupts wants the files as they are.
	if cancelled && !a.unattended {
		return
	}
	sess.mu.Lock()
	good, goodTree := sess.check.goodCommit, sess.check.goodTree
	sess.mu.Unlock()
	if good == "" {
		return
	}
	tree, err := snapTree(sess.Cwd)
	if err != nil {
		slog.Warn("settle: cannot read the project state", "sid", sid, "err", err)
		return
	}
	if tree == goodTree {
		return
	}
	ctx := context.Background() // the turn's own context may be cancelled
	if _, passed, _ := a.runPlanCheck(ctx, sess, "end of the run"); passed {
		return
	}
	aside, err := snapCommit(sess.Cwd, "unfinished", tree, "state at the end of the run, check failing")
	if err != nil {
		slog.Warn("settle: cannot keep the unfinished state, so nothing is put back", "sid", sid, "err", err)
		return
	}
	if err := snapRestore(sess.Cwd, good); err != nil {
		slog.Error("settle: restore failed", "sid", sid, "err", err)
		a.say(ctx, sid, fmt.Sprintf("⚠ The check fails and the last passing state could not be put back: %v\n", err))
		return
	}
	a.say(ctx, sid, fmt.Sprintf("↩ The run ended with the check failing, so the last state that passed it is put back. The unfinished files are kept: "+
		"`git --git-dir=.codehalter/%s --work-tree=. checkout %s -- .` brings them back.\n", snapshotDir, aside[:min(12, len(aside))]))
}
