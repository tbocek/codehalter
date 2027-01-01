package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"time"
)

// takenOutFile notes the file a check has taken a change out of (the /spec
// mutants), so that a codehalter killed meanwhile does not leave the project without the change:
// the next prompt puts it back.
const takenOutFile = "taken-out.json"

type takenOut struct {
	PID     int            `json:"pid"`
	Started time.Time      `json:"started"` // a restarted container hands out the same pid again
	Until   time.Time      `json:"until"`   // no check runs longer: whoever has the pid then is another program
	Files   []takenOutPath `json:"files"`
}

type takenOutPath struct {
	Path    string      `json:"path"`
	With    []byte      `json:"with"`
	Without []byte      `json:"without"`
	Mode    os.FileMode `json:"mode"`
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

// takeOut writes the file f.Path as it is in f.Without, for a check of at most limit. The
// returned function puts it back as it is in f.With.
func takeOut(cwd string, limit time.Duration, f takenOutPath) (putBack func() error, err error) {
	if t := readTakenOut(cwd); t != nil {
		return nil, errors.New("another check has a change taken out")
	}
	data, err := json.Marshal(takenOut{PID: os.Getpid(), Started: processStarted, Until: time.Now().Add(limit + time.Minute), Files: []takenOutPath{f}})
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
		if err := os.WriteFile(f.Path, f.With, f.Mode); err != nil {
			return err // the note stays: the next prompt tries again
		}
		return os.Remove(note)
	}
	if err := os.WriteFile(f.Path, f.Without, f.Mode); err != nil {
		return nil, errors.Join(err, putBack())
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
		now, err := os.ReadFile(f.Path)
		switch {
		case err == nil && bytes.Equal(now, f.With):
		case err == nil && bytes.Equal(now, f.Without):
			if err := os.WriteFile(f.Path, f.With, f.Mode); err != nil {
				a.say(ctx, sid, fmt.Sprintf("⚠ could not put back `%s`, which a stopped check had changed: %v\n", f.Path, err))
				return
			}
			a.say(ctx, sid, fmt.Sprintf("🧪 put back `%s`: codehalter was stopped while a check had a change taken out of it\n", f.Path))
		default:
			kept := filepath.Join(cwd, sessionDir, "taken-out-"+filepath.Base(f.Path))
			if err := os.WriteFile(kept, f.With, f.Mode); err != nil {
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
