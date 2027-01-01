package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// The /spec mutants run the tests with a change taken out. A codehalter killed there used to
// leave the project without the change.
func TestTakenOutIsPutBackAfterAKill(t *testing.T) {
	a, s := newTestAgent(t)
	path, note := filepath.Join(s.Cwd, "fix.sh"), filepath.Join(s.Cwd, sessionDir, takenOutFile)
	is := func(when, path, want string) {
		t.Helper()
		if got, err := os.ReadFile(path); err != nil || string(got) != want {
			t.Errorf("%s: %s = %q (%v), want %q", when, filepath.Base(path), got, err, want)
		}
	}
	take := func() func() error {
		t.Helper()
		if err := os.WriteFile(path, []byte("fixed\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		putBack, err := takeOut(s.Cwd, time.Minute, takenOutPath{Path: path, With: []byte("fixed\n"), Without: []byte("old\n"), Mode: 0o755})
		if err != nil {
			t.Fatal(err)
		}
		return putBack
	}
	// killed makes the note one of a process that is gone, and lets the next prompt look at it.
	killed := func() {
		t.Helper()
		n := readTakenOut(s.Cwd)
		n.Started = n.Started.Add(-time.Hour)
		data, err := json.Marshal(n)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(note, data, 0o600); err != nil {
			t.Fatal(err)
		}
		a.restoreTakenOut(context.Background(), s.ID, s.Cwd)
		if _, err := os.Stat(note); !os.IsNotExist(err) {
			t.Errorf("the note is left behind: %v", err)
		}
	}

	putBack := take()
	is("taken out", path, "old\n")
	a.restoreTakenOut(context.Background(), s.ID, s.Cwd)
	is("while the check still runs", path, "old\n")
	if _, err := takeOut(s.Cwd, time.Minute, takenOutPath{Path: path}); err == nil {
		t.Error("a second check took a change out over the first one's note")
	}
	if err := putBack(); err != nil {
		t.Fatal(err)
	}
	is("after the check", path, "fixed\n")

	take()
	killed()
	is("after a kill", path, "fixed\n")
	if info, err := os.Stat(path); err != nil || info.Mode().Perm() != 0o755 {
		t.Errorf("it lost its mode: %v %v", info, err)
	}

	kept := filepath.Join(s.Cwd, sessionDir, "taken-out-fix.sh")
	for when, change := range map[string]func() error{
		"edited after a kill":  func() error { return os.WriteFile(path, []byte("mine\n"), 0o755) },
		"deleted after a kill": func() error { return os.Remove(path) },
	} {
		take()
		if err := change(); err != nil {
			t.Fatal(err)
		}
		killed()
		is(when, kept, "fixed\n")
		if got, _ := os.ReadFile(path); string(got) == "fixed\n" {
			t.Errorf("%s: the user's change was overwritten", when)
		}
		os.Remove(kept)
	}
}
