package main

import (
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

// specStrayShown caps the paths named; the rest is a count.
const specStrayShown = 20

// xDisplayFileRe: an X server's lock file and its socket directory.
var xDisplayFileRe = regexp.MustCompile(`^\.X\d+-lock$|^\.X11-unix$`)

type fileStamp struct {
	size int64
	mod  time.Time
}

// writeWatch tells what a test run wrote outside its own temporary directory: the project's
// files (build and dot directories aside, as everywhere) and the names at the top of the
// system's temp directory. A test that writes a fixed path collides with the same test run
// beside it: two suites at once into one tree once failed 196 test files.
type writeWatch struct {
	root, fresh string
	files       map[string]fileStamp
	tmpNames    map[string]bool
}

// watchWrites takes the state before the run; fresh is the run's own $TMPDIR.
func watchWrites(root, fresh string) *writeWatch {
	return &writeWatch{root: root, fresh: fresh, files: projectStamps(root), tmpNames: tmpNames(filepath.Dir(fresh))}
}

// strays lists what the run wrote outside fresh: project paths relative to the project,
// temp entries absolute, at most specStrayShown and a count of the rest.
func (w *writeWatch) strays() []string {
	var out []string
	for rel, now := range projectStamps(w.root) {
		if before, ok := w.files[rel]; !ok || before != now {
			out = append(out, rel)
		}
	}
	tmp := filepath.Dir(w.fresh)
	for name := range tmpNames(tmp) {
		// codehalter's own pid and log files live there too, and so do the lock files of virtual
		// displays a suite starts for its GUI tests: a display pool is no test writing a fixed path.
		if !w.tmpNames[name] && name != filepath.Base(w.fresh) && !strings.HasPrefix(name, "codehalter-") && !xDisplayFileRe.MatchString(name) {
			out = append(out, filepath.Join(tmp, name))
		}
	}
	slices.Sort(out)
	if len(out) > specStrayShown {
		out = append(out[:specStrayShown], fmt.Sprintf("and %d more", len(out)-specStrayShown))
	}
	return out
}

func projectStamps(root string) map[string]fileStamp {
	stamps := map[string]fileStamp{}
	walkFiles(root, func(_, rel string, d fs.DirEntry) bool {
		if info, err := d.Info(); err == nil {
			stamps[rel] = fileStamp{info.Size(), info.ModTime()}
		}
		return true
	})
	return stamps
}

func tmpNames(dir string) map[string]bool {
	names := map[string]bool{}
	entries, err := os.ReadDir(dir)
	if err != nil {
		slog.Debug("spec: write watch temp dir", "dir", dir, "err", err)
		return names
	}
	for _, e := range entries {
		names[e.Name()] = true
	}
	return names
}
