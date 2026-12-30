package main

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// codehalter's own test run gets a fresh $TMPDIR: what the run writes there is its own,
// what it writes into the project or at a fixed temp path is named and handed to the next
// item round, which is not this round's failure; the round that was asked clears it, unless its
// run wrote them again. A virtual display's lock file is the suite's display pool, not a leak.
func TestSpecTestRunMustStayInItsTempDir(t *testing.T) {
	sandbox := t.TempDir()
	t.Setenv("TMPDIR", sandbox) // the system temp dir, as the run sees it
	a, sess := newTestAgent(t)
	idx, err := scanSpec(writeSpecFixture(t), defaultSpecIDPatterns, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	writeTree(t, sess.Cwd, map[string]string{".gitignore": ".codehalter/\nrust/fixtures/out.mp4\n", "rust/src/lib.rs": "// v1\n", "rust/fixtures/demo.txt": "fixture\n"})
	gitInit(t, sess.Cwd)
	leaky := fmt.Sprintf(`echo scratch > "$TMPDIR/scratch.txt" && echo out > fixtures/out.mp4 && echo sock > %s/fixed.sock && echo 1 > %s/.X123-lock`, sandbox, sandbox)
	cfg := &specConfig{SpecDir: "spec", OutDir: "rust", TestCmd: leaky, LintCmd: "off", Items: map[string]specLedger{}}
	r := &specRun{a: a, sid: sess.ID, sess: sess, cfg: cfg, idx: idx, outAbs: filepath.Join(sess.Cwd, "rust"), reasons: map[string]string{}}

	writeTree(t, sess.Cwd, map[string]string{"rust/tests/switch.rs": "#[test]\nfn f0_1_switches() {}\n"})
	if done, _, err := r.finishRound(t.Context(), specWork{Item: "F0.1"}, nil, sess.toolMark(), time.Now(), nil); err != nil || !done {
		t.Fatalf("done=%v err=%v reason=%q: a leaky run is no failure of this round", done, err, r.reasons["F0.1"])
	}
	if !strings.Contains(cfg.Isolation, "rust/fixtures/out.mp4") || !strings.Contains(cfg.Isolation, filepath.Join(sandbox, "fixed.sock")) || strings.Contains(cfg.Isolation, "scratch.txt") || strings.Contains(cfg.Isolation, ".X123-lock") {
		t.Errorf("isolation = %q, want the project file and the fixed temp path, not the run's own TMPDIR nor a display's lock", cfg.Isolation)
	}

	// The next round is asked to isolate them. Its own green run does not say whether it did, and
	// the same file at the same fixed path is as bad as the first time.
	defer sess.startToolLog()()
	asked := func(change string) {
		t.Helper()
		writeTree(t, sess.Cwd, map[string]string{"rust/tests/switch.rs": "#[test]\nfn f0_1_switches() { " + change + " }\n"})
		cfg.reopen([]string{"F0.1"})
		mark, started := sess.toolMark(), time.Now()
		args, _ := json.Marshal(map[string]string{"command": "cd rust && " + cfg.TestCmd})
		tc := toolCall{ID: change}
		tc.Function.Name, tc.Function.Arguments = "run_command", string(args)
		a.recordToolUse(sess.ID, tc, ToolUse{Output: "exit 0\n", StartedAt: started})
		if done, _, err := r.finishRound(t.Context(), specWork{Item: "F0.1", Redo: true, specFirst: specFirst{Isolation: cfg.Isolation}}, nil, mark, started, nil); err != nil || !done {
			t.Fatalf("done=%v err=%v reason=%q", done, err, r.reasons["F0.1"])
		}
	}
	cfg.TestCmd = fmt.Sprintf(`echo sock > %s/fixed.sock`, sandbox)
	cfg.Isolation = filepath.Join(sandbox, "fixed.sock")
	asked("let _ = 1;")
	if cfg.Isolation != filepath.Join(sandbox, "fixed.sock") {
		t.Errorf("isolation = %q after a run that wrote the fixed path again, want it kept", cfg.Isolation)
	}

	// Once it is through, the notice goes.
	cfg.TestCmd = `echo scratch > "$TMPDIR/scratch.txt"`
	asked("let _ = 2;")
	if cfg.Isolation != "" {
		t.Errorf("isolation = %q after the round that was asked to fix it, and a clean run", cfg.Isolation)
	}
}
