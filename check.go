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
// done while it fails is sent back.

// checkTimeout bounds one run of the check: one that hangs has failed.
var checkTimeout = 10 * time.Minute // a var so tests can lower it

// maxCheckRefusals: after this many "done" answers with a failing check in one step, the
// step is let through as it is. The next plan is told that the check fails.
const maxCheckRefusals = 2

// checkState is what codehalter knows about the plan's check. Guarded by Session.mu.
type checkState struct {
	goodTree   string // the files a run last passed on (snapTree)
	goodCmd    string // and the check that did
	lastPassed bool   // the latest run's verdict
	lastTail   string // and the end of its output
	ran        bool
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

// runPlanCheck runs the check and, when it passes, remembers the files it passed on. It
// returns whether there is a verdict at all, the verdict, and the end of the output.
func (a *agent) runPlanCheck(ctx context.Context, sess *Session, why string) (ran, passed bool, tail string) {
	cmd := sess.checkCommand()
	if cmd == "" {
		return false, false, ""
	}
	// The same check on the same files gives the same answer, so a step that says done need not wait.
	sess.mu.Lock()
	known := sess.check.goodTree != "" && sess.check.goodCmd == cmd && sess.check.lastPassed
	goodTree, lastTail := sess.check.goodTree, sess.check.lastTail
	sess.mu.Unlock()
	if known {
		if tree, err := snapTree(sess.Cwd); err == nil && tree == goodTree {
			slog.Info("plan check skipped: files unchanged since it passed", "sid", sess.ID, "why", why)
			a.say(ctx, sess.ID, fmt.Sprintf("✔ Check already passed on these files (%s)\n", why))
			return true, true, lastTail
		}
	}
	cctx, cancel := context.WithTimeout(ctx, checkTimeout)
	defer cancel()
	passed, tail, took := a.runCheckCommand(cctx, sess.ID, sess.Cwd, "Check ("+why+"): "+cmd, cmd)
	if ctx.Err() != nil {
		return false, false, ""
	}
	if !passed && cctx.Err() != nil {
		tail += fmt.Sprintf("\n[codehalter stopped the check after %s: it must finish within that time]", humanDuration(checkTimeout.Milliseconds()))
	}
	sess.mu.Lock()
	sess.check.ran, sess.check.lastPassed, sess.check.lastTail = true, passed, tail
	sess.mu.Unlock()
	slog.Info("plan check", "sid", sess.ID, "why", why, "passed", passed, "took", took)
	if !passed {
		a.say(ctx, sess.ID, fmt.Sprintf("✗ Check failed (%s, %s): `%s`\n", why, took, truncate(cmd, 120)))
		return true, false, tail
	}
	if err := sess.rememberPassed(cmd); err != nil {
		slog.Warn("plan check: cannot read the project state", "sid", sess.ID, "err", err)
	}
	a.say(ctx, sess.ID, fmt.Sprintf("✔ Check passed (%s, %s)\n", why, took))
	return true, true, tail
}

// rememberPassed: cmd passes on the files as they are now.
func (s *Session) rememberPassed(cmd string) error {
	tree, err := snapTree(s.Cwd)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.check.goodTree, s.check.goodCmd = tree, cmd
	return nil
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
	if s.check.lastPassed {
		return fmt.Sprintf("The check `%s` PASSED when codehalter last ran it.", s.Check)
	}
	return fmt.Sprintf("The check `%s` FAILED when codehalter last ran it. Its output ended:\n%s", s.Check, truncate(strings.TrimSpace(s.check.lastTail), 1200))
}
