package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestIdleProcessorsNote(t *testing.T) {
	defer func(f func() int) { processors = f }(processors)
	for _, tc := range []struct {
		name      string
		cores     int
		cpu, wall time.Duration
		want      bool
	}{
		{"one file after the other", 32, 33 * time.Second, 34 * time.Second, true},
		{"already side by side", 32, 90 * time.Second, 12 * time.Second, false},
		{"waits for something else", 32, 2 * time.Second, 40 * time.Second, false},
		{"short", 32, 4 * time.Second, 4 * time.Second, false},
		{"nothing is free", 1, 34 * time.Second, 34 * time.Second, false},
		{"CPU time unknown", 32, 0, 34 * time.Second, false},
	} {
		processors = func() int { return tc.cores }
		got := idleProcessorsNote(tc.cpu, tc.wall, false)
		if (got != "") != tc.want {
			t.Errorf("%s: note = %q, want one: %v", tc.name, got, tc.want)
		}
		if tc.want && !strings.Contains(got, "1 of 32 processors, the other 31 were free") {
			t.Errorf("%s: note = %q, want the numbers", tc.name, got)
		}
	}
}

func TestShellTimes(t *testing.T) {
	for in, want := range map[string]time.Duration{
		"0m0.003s 0m0.002s\n1m2.500s 0m1.000s\n": 63505 * time.Millisecond,
		"0m0,003s 0m0,002s\n0m1,500s 0m0,000s\n": 1505 * time.Millisecond, // a locale with a decimal comma
		"":                                       0,
		"not times":                              0,
	} {
		if got := shellTimes(in); got != want {
			t.Errorf("shellTimes(%q) = %v, want %v", in, got, want)
		}
	}
}

// Real commands: the CPU time comes from the wrapper's `times` when the command ended, from /proc while it runs.
func TestSlowCommandHearsOfFreeProcessors(t *testing.T) {
	defer func(f func() int, d, w time.Duration) { processors, slowCommand, cmdHandoverWait = f, d, w }(processors, slowCommand, cmdHandoverWait)
	processors, slowCommand = func() int { return 32 }, 300*time.Millisecond
	const busy = `busy() { local end=$(( $(date +%s%N) + 600000000 )); while [ $(date +%s%N) -lt $end ]; do for i in {1..3000}; do :; done; done; }; `
	const note = "used 1 of 32 processors"
	run := func(cmd string) (string, *terminalHarness) {
		t.Helper()
		h := newTerminalHarness(t)
		h.sess.ctl.held.Lock() // a turn is running, so a job's note queues
		t.Cleanup(func() { h.agent.shutdownBackground(); h.sess.ctl.held.Unlock() })
		args, _ := json.Marshal(map[string]string{"command": cmd})
		out, _ := runCmdExecute(t.Context(), h.agent, h.sess.ID, string(args))
		return out, h
	}
	if out, _ := run(busy + "busy"); !strings.Contains(out, "this took") || !strings.Contains(out, note) {
		t.Errorf("a slow command on one processor got no note: %s", out)
	}
	if out, _ := run("sleep 0.6; echo waited"); strings.Contains(out, note) {
		t.Errorf("a command that only waits got the note: %s", out)
	}
	cmdHandoverWait = 500 * time.Millisecond
	out, h := run(busy + "busy; busy")
	if !strings.Contains(out, "this has run for") || !strings.Contains(out, note) {
		t.Errorf("a command handed over while it used one processor got no note: %s", out)
	}
	for deadline := time.Now().Add(5 * time.Second); !h.sess.hasPending(); time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the job never reported its exit")
		}
	}
	if end := h.sess.takePending()[0].note.full; strings.Contains(end, note) {
		t.Errorf("told a second time when the job ended: %s", end)
	}
}

func TestSlowCheckIsNamedToThePlanner(t *testing.T) {
	s := &Session{Check: "./all.sh"}
	s.check.ran, s.check.lastPassed = true, true
	if got := s.checkStatusLine(); strings.Contains(got, "plan more work") {
		t.Errorf("a quick check: %q", got)
	}
	s.check.idle = "\n[codehalter: slow]"
	if got := s.checkStatusLine(); !strings.Contains(got, "slow") || !strings.Contains(got, "name a `check`") {
		t.Errorf("a slow check on one processor: %q", got)
	}
}

func TestBaseSkillNamesTheMachine(t *testing.T) {
	defer func(f func() int) { processors = f }(processors)
	processors = func() int { return 7 }
	if got := skillBody(t.TempDir(), "SKILL-base.md"); !strings.Contains(got, "The machine: 7 processors") || strings.Contains(got, "{{machine}}") {
		t.Errorf("the base skill does not name the machine:\n%s", got[:400])
	}
}
