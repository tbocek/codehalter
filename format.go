package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

// Every formatter runs as a stdin/stdout filter, never on the path: over ACP the
// file may be a pending Zed edit not yet flushed to disk.
func formatterCmd(path, cwd string) []string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".go":
		return lookCmd("gofmt")
	case ".rs":
		return lookCmd("rustfmt", "--emit", "stdout", "--quiet")
	case ".py":
		return lookCmd("ruff", "format", "-")
	case ".zig":
		return lookCmd("zig", "fmt", "--stdin")
	case ".sh", ".bash":
		return lookCmd("shfmt")
	case ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".java", ".proto":
		return lookCmd("clang-format", "--assume-filename="+path)
	case ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json", ".jsonc",
		".css", ".scss", ".less", ".html", ".vue", ".md", ".mdx",
		".yaml", ".yml", ".graphql":
		if bin := prettierBin(cwd); bin != "" {
			return []string{bin, "--stdin-filepath", path}
		}
	}
	return nil
}

func lookCmd(bin string, args ...string) []string {
	if _, err := exec.LookPath(bin); err != nil {
		return nil
	}
	return append([]string{bin}, args...)
}

// npx is deliberately not used: its cold start would tax every edit.
func prettierBin(cwd string) string {
	if cwd != "" {
		local := filepath.Join(cwd, "node_modules", ".bin", "prettier")
		if st, err := os.Stat(local); err == nil && !st.IsDir() {
			return local
		}
	}
	if p, err := exec.LookPath("prettier"); err == nil {
		return p
	}
	return ""
}

// formatResult is one formatter run. parsed says the formatter accepted the source:
// a formatter that exits non-zero on stdin reports either style it cannot fix or a
// syntax error, and detail carries its first complaint for either case.
type formatResult struct {
	text   string
	parsed bool
	detail string
}

// formatted is the text in the formatter's layout; not ok without a formatter, or when it cannot
// read the text.
func formatted(path, cwd, text string) (string, bool) {
	argv := formatterCmd(path, cwd)
	if argv == nil {
		return "", false
	}
	res := runFilter(argv, text, filepath.Dir(path))
	return res.text, res.parsed
}

// formatLater marks a file the model is about to change for the formatter at the end of the turn: a
// new one, or one already in the formatter's layout. In any other the real change would drown in a
// noisy diff. The mark is made at the first change and outlives a cancelled turn, since the model's
// own layout would count as unformatted from then on.
func (a *agent) formatLater(sess *Session, path, old string) {
	if formatterCmd(path, sess.Cwd) == nil || a.scratch(sess.ID, path) {
		return
	}
	sess.rt.mu.Lock()
	_, known := sess.rt.toFormat[path]
	sess.rt.mu.Unlock()
	if known {
		return
	}
	clean := old == ""
	if !clean {
		out, ok := formatted(path, sess.Cwd, old)
		clean = ok && out == old
	}
	sess.rt.mu.Lock()
	defer sess.rt.mu.Unlock()
	if sess.rt.toFormat == nil {
		sess.rt.toFormat = map[string]bool{}
	}
	sess.rt.toFormat[path] = clean
}

// formatPending puts the files the model changed into the formatter's layout: when the turn ends,
// and before the model commits. Not after each edit: the formatter changed 22 of 28 files a model
// had just written, unknown to it, so 6 of 19 failed edits quoted text that was right when written.
func (a *agent) formatPending(ctx context.Context, sess *Session) {
	sess.rt.mu.Lock()
	marks := sess.rt.toFormat
	sess.rt.toFormat = nil
	sess.rt.mu.Unlock()
	var paths []string
	for path, clean := range marks {
		if clean {
			paths = append(paths, path)
		}
	}
	if len(paths) == 0 {
		return
	}
	slices.Sort(paths)
	sess.mu.Lock()
	cmd, tree := sess.check.goodCmd, sess.check.goodTree
	sess.mu.Unlock()
	passed, wrote := tree != "" && sess.unchangedSince(tree), false
	for _, path := range paths {
		text, err := fsRead(a, ctx, sess.ID, path)
		if err != nil {
			slog.Debug("format: not read, so left as it is", "path", path, "err", err)
			continue
		}
		out, ok := formatted(path, sess.Cwd, text)
		if !ok {
			sess.rt.mu.Lock() // half-finished code: once it parses again
			if sess.rt.toFormat == nil {
				sess.rt.toFormat = map[string]bool{}
			}
			sess.rt.toFormat[path] = true
			sess.rt.mu.Unlock()
			continue
		}
		if out == text {
			continue
		}
		v := a.view(sess, path, text)
		before, _ := os.Stat(path)
		tcId := a.StartToolCall(ctx, sess.ID, "Formatting: "+path, "edit", []ToolCallLocation{{Path: path}})
		if err := fsWrite(a, ctx, sess.ID, path, out); err != nil {
			a.FailToolCall(ctx, sess.ID, tcId, err.Error())
			continue
		}
		wrote = true
		a.CompleteToolCall(ctx, sess.ID, tcId, []ToolCallContent{DiffContent(path, &text, out)})
		if v.seen == text {
			v.seen = out
		} else if seen, ok := formatted(path, sess.Cwd, v.seen); ok {
			v.seen = seen // what came from outside stays unseen
		}
		sess.setView(path, v)
		if after, err := os.Stat(path); err == nil && before != nil {
			sess.rt.mu.Lock()
			if sess.rt.laidOut == nil {
				sess.rt.laidOut = map[string]layoutOnly{}
			}
			sess.rt.laidOut[path] = layoutOnly{was: before.ModTime(), is: after.ModTime()}
			sess.rt.mu.Unlock()
		}
	}
	// The same code still passes: the next turn need not run the check again to know.
	if passed && wrote {
		if err := sess.rememberPassed(cmd); err != nil {
			slog.Warn("format: cannot read the project state", "sid", sess.ID, "err", err)
		}
	}
}

// layoutOnly: the formatter wrote the file at is, and its code is from was.
type layoutOnly struct{ was, is time.Time }

// codeTime is when the file's code last changed, whatever the formatter did to it since.
func (s *Session) codeTime(path string, mod time.Time) time.Time {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	if l, ok := s.rt.laidOut[path]; ok && l.is.Equal(mod) {
		return l.was
	}
	return mod
}

// gitRecordRe is a command that puts the files as they are into git.
var gitRecordRe = regexp.MustCompile(`\bgit\s+(?:-\S+\s+(?:[^-\s]\S*\s+)?)*(?:add|commit|stage)\b`)

// parseRefusal is the guard on every edit: content that no longer parses must
// not reach the disk. It refuses only when the file parsed BEFORE this write, so a
// source that was already broken is never blamed for staying as it is. An empty return
// means write it.
func (a *agent) parseRefusal(sid, path, oldContent, newContent string) string {
	// A file that is not on disk yet cannot have been broken by this write: a brand new
	// unparsable file is written like any other, and the next edit to it is judged.
	// Over ACP the editor may hold an unsaved buffer, so its view counts as existence.
	if _, err := os.Stat(path); err != nil && !a.clientCan("write") {
		return ""
	}
	parse := a.parserFor(sid, path)
	if parse == nil {
		return ""
	}
	now := parse(newContent)
	if now.parsed || !parse(oldContent).parsed {
		return ""
	}
	return refuseUnparsable(path, now.detail)
}

// parserFor is the language's own parser, else the project's formatter, which parses too; nil
// when nothing here can tell.
func (a *agent) parserFor(sid, path string) func(content string) formatResult {
	if argv := syntaxProbe(path); argv != nil {
		return func(content string) formatResult { return runProbe(argv, path, content) }
	}
	cwd := ""
	if sess := a.getSession(sid); sess != nil {
		cwd = sess.Cwd
	}
	argv := formatterCmd(path, cwd)
	if argv == nil {
		return nil
	}
	return func(content string) formatResult {
		res := runFilter(argv, content, filepath.Dir(path))
		res.detail = firstLine(res.detail)
		return res
	}
}

func refuseUnparsable(path, detail string) string {
	if detail != "" {
		return fmt.Sprintf("refused: %s does not parse after this edit, so NOTHING was written. %s Re-read that region and redo the edit; the file on disk is unchanged.", path, detail)
	}
	return fmt.Sprintf("refused: %s does not parse after this edit, so NOTHING was written. The file on disk is unchanged: re-read that region and redo the edit.", path)
}
