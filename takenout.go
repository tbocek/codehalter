package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"time"
)

// takenOutFile notes the files a check has taken a change out of (red before green, the /spec
// mutants), so that a codehalter killed meanwhile does not leave the project without the change:
// the next prompt puts it back.
const takenOutFile = "taken-out.json"

type takenOut struct {
	PID     int            `json:"pid"`
	Started time.Time      `json:"started"` // a restarted container hands out the same pid again
	Until   time.Time      `json:"until"`   // no check runs longer: whoever has the pid then is another program
	Files   []takenOutPath `json:"files"`
}

// Nil content is a file that is not there.
type takenOutPath struct {
	Path    string      `json:"path"`
	With    []byte      `json:"with"`
	Without []byte      `json:"without"`
	Mode    os.FileMode `json:"mode,omitempty"`
}

var processStarted = time.Now().Round(0)

func (t *takenOut) running() bool {
	if t.PID == os.Getpid() {
		return t.Started.Equal(processStarted)
	}
	return processAlive(t.PID) && time.Now().Before(t.Until)
}

func readTakenOut(cwd string) *takenOut {
	data, err := os.ReadFile(filepath.Join(cwd, sessionDir, takenOutFile))
	if err != nil {
		return nil
	}
	var t takenOut
	if err := json.Unmarshal(data, &t); err != nil {
		slog.Warn("taken out: unreadable note", "err", err)
		return nil
	}
	return &t
}

// takeOut writes the files as they are in without, for a check of at most limit. The returned
// function puts them back as they are in with.
func takeOut(cwd string, limit time.Duration, with, without map[string]*fileState) (putBack func() error, err error) {
	if t := readTakenOut(cwd); t != nil {
		return nil, errors.New("another check has a change taken out")
	}
	bytesOf := func(st *fileState) []byte {
		if !st.exists {
			return nil
		}
		return append([]byte{}, st.data...)
	}
	t := takenOut{PID: os.Getpid(), Started: processStarted, Until: time.Now().Add(limit + time.Minute)}
	for _, path := range slices.Sorted(maps.Keys(with)) {
		t.Files = append(t.Files, takenOutPath{Path: path, With: bytesOf(with[path]), Without: bytesOf(without[path]), Mode: with[path].mode})
	}
	data, err := json.Marshal(t)
	if err != nil {
		return nil, err
	}
	note := filepath.Join(cwd, sessionDir, takenOutFile)
	if err := os.MkdirAll(filepath.Dir(note), 0o755); err != nil {
		return nil, err
	}
	if err := os.WriteFile(note, data, 0o600); err != nil {
		return nil, err
	}
	putBack = func() error {
		var errs []error
		for path, st := range with {
			errs = append(errs, putState(path, st))
		}
		if err := errors.Join(errs...); err != nil {
			return err // the note stays: the next prompt tries again
		}
		if err := os.Remove(note); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	for path, st := range without {
		if err := putState(path, st); err != nil {
			return nil, errors.Join(err, putBack())
		}
	}
	return putBack, nil
}

// restoreTakenOut puts back what a killed codehalter had taken out. A file that was edited since
// stays as it is, and the version with the change is kept beside the note.
func (a *agent) restoreTakenOut(ctx context.Context, sid, cwd string) {
	t := readTakenOut(cwd)
	if t == nil || t.running() {
		return
	}
	for _, f := range t.Files {
		now := readState(f.Path)
		is := func(b []byte) bool { return now != nil && now.exists == (b != nil) && bytes.Equal(now.data, b) }
		switch {
		case is(f.With):
		case is(f.Without):
			if err := putState(f.Path, &fileState{data: f.With, exists: f.With != nil, mode: f.Mode}); err != nil {
				a.say(ctx, sid, fmt.Sprintf("⚠ could not put back `%s`, which a stopped check had changed: %v\n", f.Path, err))
				return
			}
			a.say(ctx, sid, fmt.Sprintf("🧪 put back `%s`: codehalter was stopped while a check had a change taken out of it\n", f.Path))
		case f.With == nil: // the change had deleted it, and it was edited since: it stays
		default:
			kept := filepath.Join(cwd, sessionDir, "taken-out-"+filepath.Base(f.Path))
			if err := os.WriteFile(kept, f.With, cmp.Or(f.Mode, 0o644)); err != nil {
				a.say(ctx, sid, fmt.Sprintf("⚠ could not keep the earlier version of `%s`: %v\n", f.Path, err))
				return
			}
			a.say(ctx, sid, fmt.Sprintf("⚠ codehalter was stopped while a check had a change taken out of `%s`, and the file was edited since: left as it is. The version with the change is in `%s`\n", f.Path, kept))
		}
	}
	if err := os.Remove(filepath.Join(cwd, sessionDir, takenOutFile)); err != nil {
		slog.Warn("taken out: removing the note", "err", err)
	}
}
