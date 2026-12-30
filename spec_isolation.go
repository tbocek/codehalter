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
	// noted holds the temp entries an earlier run left: they exist already, so only a change shows
	// that this run wrote them again.
	noted map[string]fileStamp
}

// watchWrites takes the state before the run; fresh is the run's own $TMPDIR, noted what an
// earlier run was found to write (specFirst.Isolation).
func watchWrites(root, fresh, noted string) *writeWatch {
	w := &writeWatch{root: root, fresh: fresh, files: projectStamps(root), tmpNames: tmpNames(filepath.Dir(fresh)), noted: map[string]fileStamp{}}
	for _, path := range strings.Split(noted, "\n") {
		if filepath.Dir(path) == filepath.Dir(fresh) && w.tmpNames[filepath.Base(path)] {
			w.noted[path] = treeStamp(path)
		}
	}
	return w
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
	for path, before := range w.noted {
		if now := treeStamp(path); now != before && now != (fileStamp{}) {
			out = append(out, path)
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

// treeStamp is the total size and the latest change of a file or of all a directory holds; zero when it is gone.
func treeStamp(path string) fileStamp {
	var stamp fileStamp
	_ = filepath.WalkDir(path, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil // gone or unreadable: the rest still counts
		}
		if info, err := d.Info(); err == nil {
			stamp.size += info.Size()
			if info.ModTime().After(stamp.mod) {
				stamp.mod = info.ModTime()
			}
		}
		return nil
	})
	return stamp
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
