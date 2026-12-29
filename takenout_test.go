package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Red before green and the /spec mutants run the tests with a change taken out. A codehalter
// killed there used to leave the project without the change.
func TestTakenOutIsPutBackAfterAKill(t *testing.T) {
	a, s := newTestAgent(t)
	p := func(name string) string { return filepath.Join(s.Cwd, name) }
	read := func(name string) string {
		b, err := os.ReadFile(p(name))
		if err != nil {
			return "none"
		}
		return string(b)
	}
	is := func(when string, want map[string]string) {
		t.Helper()
		for name, w := range want {
			if got := read(name); got != w {
				t.Errorf("%s: %s = %q, want %q", when, name, got, w)
			}
		}
	}
	with := map[string]string{"fix.go": "fixed\n", "new.sh": "exit 0\n", "gone.go": "none", "empty.go": "", "edited.go": "fixed\n"}
	without := map[string]string{"fix.go": "old\n", "new.sh": "none", "gone.go": "old\n", "empty.go": "old\n", "edited.go": "old\n"}
	note := filepath.Join(sessionDir, takenOutFile)
	take := func() func() error {
		t.Helper()
		states := func(m map[string]string) map[string]*fileState {
			out := map[string]*fileState{}
			for name, text := range m {
				if text == "none" {
					out[p(name)] = &fileState{}
					continue
				}
				writeTree(t, s.Cwd, map[string]string{name: text})
				if name == "new.sh" {
					if err := os.Chmod(p(name), 0o755); err != nil {
						t.Fatal(err)
					}
				}
				out[p(name)] = readState(p(name))
			}
			return out
		}
		before := states(without)
		putBack, err := takeOut(s.Cwd, time.Minute, states(with), before)
		if err != nil {
			t.Fatal(err)
		}
		return putBack
	}
	// killed makes the note one of a process that is gone.
	killed := func() {
		t.Helper()
		n := readTakenOut(s.Cwd)
		n.Started = n.Started.Add(-time.Hour)
		data, err := json.Marshal(n)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p(note), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}

	putBack := take()
	is("taken out", without)
	a.restoreTakenOut(context.Background(), s.ID, s.Cwd)
	is("while the check still runs", without)
	if _, err := takeOut(s.Cwd, time.Minute, nil, nil); err == nil {
		t.Error("a second check took a change out over the first one's note")
	}
	if err := putBack(); err != nil {
		t.Fatal(err)
	}
	is("after the check", with)

	take()
	killed()
	writeTree(t, s.Cwd, map[string]string{"edited.go": "mine\n"})
	a.restoreTakenOut(context.Background(), s.ID, s.Cwd)
	with["edited.go"] = "mine\n"
	is("after a kill", with)
	is("after a kill", map[string]string{note: "none", filepath.Join(sessionDir, "taken-out-edited.go"): "fixed\n"})
	if info, err := os.Stat(p("new.sh")); err != nil || info.Mode().Perm() != 0o755 {
		t.Errorf("new.sh lost its mode: %v %v", info, err)
	}
}
