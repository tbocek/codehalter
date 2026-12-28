package main

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	// readMaxChars is the one limit on what a call serves: about 3k tokens, counted in
	// characters and ended at a line, since 80 lines can be 2 KB or 60.
	readMaxChars    = 12 * 1024
	readContext     = 3    // lines around a match
	readLongLine    = 1000 // a match in a longer line comes as the text around it
	readAround      = 160  // that much of it
	readMaxHits     = 40
	readMaxFileSize = 2 << 20
)

// readTool searches and reads in one call: `grep -n` and the `sed -n` after it. Nothing it
// serves is numbered line by line, which would cost 2-3 tokens a line; each part is headed by
// its range.
var readTool = Tool{Def: map[string]any{
	"type": "function",
	"function": map[string]any{
		"name":        "read_file",
		"description": "Read or search project files, one form per call:\n(1) To find something, search; do not read the whole file for it. {\"path\": \"src\", \"search\": \"wire_zoom(\"}: every match in a file or directory; a definition comes back whole, so no second call is needed.\n(2) {\"path\": \"src/cut.rs\", \"from\": 120, \"to\": 180}: those lines.\n(3) {\"path\": \"src/cut.rs\"}: the whole file, or the outline of a long one.\nText is exact and headed by its line range. A long answer stops at a line end and says where to go on.",
		"parameters": map[string]any{
			"type":     "object",
			"required": []string{"path"},
			"properties": map[string]any{
				"path":   map[string]any{"type": "string", "description": "File, or a directory to list or search (`.` for the project)."},
				"search": map[string]any{"type": "string", "description": "Plain text; a regular expression when the text itself is nowhere."},
				"from":   map[string]any{"type": "integer"},
				"to":     map[string]any{"type": "integer"},
			},
		},
	},
}, Execute: func(ctx context.Context, a *agent, sid string, rawArgs string) (string, bool) {
	args := parseArgs(rawArgs)
	search := args.str("search")
	given := args.str("path")
	if given == "" {
		if search == "" {
			return "error: `path` is missing.", true
		}
		given = "."
	}
	path, err := a.resolvePath(sid, given)
	if err != nil {
		return "error: " + err.Error() + "; read_file serves project files only, use run_command for others.", true
	}
	info, err := os.Stat(path)
	if err != nil {
		return "error: " + given + " does not exist. List files with `git ls-files`.", true
	}
	title := "Reading: " + given
	if search != "" {
		title = fmt.Sprintf("Searching %s: %s", given, truncate(search, 80))
	}
	tcId := a.StartToolCall(ctx, sid, title, "read", []ToolCallLocation{{Path: path}})
	var out string
	switch {
	case info.IsDir() && search == "":
		out = listDir(path, given)
	case info.IsDir():
		out = searchFiles(path, given, search)
	default:
		content, err := fsRead(a, ctx, sid, path, nil, nil)
		if err != nil {
			a.FailToolCall(ctx, sid, tcId, err.Error())
			return "error reading file: " + err.Error(), true
		}
		// Two compiled programs read as text were 26k tokens, sent again in 106 requests.
		if looksBinary([]byte(content)) {
			msg := fmt.Sprintf("error: %s is a binary file of %d bytes, not text. Use `file` or `xxd <file> | head` with run_command.", given, len(content))
			a.FailToolCall(ctx, sid, tcId, msg)
			return msg, true
		}
		from, _ := args.num("from")
		to, _ := args.num("to")
		switch {
		case search != "":
			out = searchFiles(path, given, search, content)
		case from > 0 || to > 0:
			out = readRange(given, content, from, to)
		default:
			out = readWhole(given, content)
		}
	}
	a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent(out)})
	return out, false
}}

// readMaxList is what a list of files may take; a larger directory comes one level deep.
const readMaxList = 4 * 1024

// listDir answers a read of a directory: the files below it with their size. It was an error
// before, and one run in eight started with it.
func listDir(root, name string) string {
	var all, top strings.Builder
	n, below := 0, map[string]int{}
	var order []string
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || p == root {
			return nil
		}
		if d.IsDir() {
			if skipWalkDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		size := int64(0)
		if info, err := d.Info(); err == nil {
			size = info.Size()
		}
		rel, _ := filepath.Rel(root, p)
		line := fmt.Sprintf("%s (%s bytes)\n", rel, humanCount(int(size)))
		n++
		all.WriteString(line)
		if dir, _, ok := strings.Cut(rel, string(filepath.Separator)); !ok {
			top.WriteString(line)
		} else if below[dir]++; below[dir] == 1 {
			order = append(order, dir)
		}
		return nil
	})
	if all.Len() <= readMaxList {
		return strings.TrimSuffix(fmt.Sprintf("%s is a directory, %d files:\n%s", name, n, all.String()), "\n")
	}
	for _, dir := range order {
		fmt.Fprintf(&top, "%s/ (%d files)\n", dir, below[dir])
	}
	out := top.String()
	if len(out) > readMaxChars {
		out = out[:strings.LastIndexByte(out[:readMaxChars], '\n')+1] + "[more; `search` for what you need]"
	}
	return strings.TrimSuffix(fmt.Sprintf("%s is a directory with %d files in all; its first level:\n%s", name, n, out), "\n")
}

func fileLines(content string) []string {
	return strings.Split(strings.TrimSuffix(content, "\n"), "\n")
}

// fitLines is how many of the lines fit in max characters, never less than one: a line is served
// whole or not at all, so what the model reads can be copied into old_text.
func fitLines(lines []string, max int) int {
	n := 0
	for i, l := range lines {
		if n += len(l) + 1; n > max && i > 0 {
			return i
		}
	}
	return len(lines)
}

func readRange(name, content string, from, to int) string {
	lines := fileLines(content)
	from = max(from, 1)
	if from > len(lines) {
		return fmt.Sprintf("%s has only %d lines.", name, len(lines))
	}
	if to < from {
		to = len(lines)
	}
	to = min(to, len(lines))
	more := ""
	if n := fitLines(lines[from-1:to], readMaxChars); from+n-1 < to {
		to = from + n - 1
		more = fmt.Sprintf("\n[stopped after line %d, at %d characters. Go on with from %d, or `search` for what you need]", to, readMaxChars, to+1)
	}
	return fmt.Sprintf("%s lines %d-%d of %d:\n%s%s", name, from, to, len(lines), strings.Join(lines[from-1:to], "\n"), more)
}

func readWhole(name, content string) string {
	lines := fileLines(content)
	if len(content) <= readMaxChars {
		return fmt.Sprintf("%s, all %d lines:\n%s", name, len(lines), strings.Join(lines, "\n"))
	}
	if ext := strings.ToLower(filepath.Ext(name)); ext == ".md" || ext == ".markdown" {
		if out := headings(lines); out != "" {
			return fmt.Sprintf("%s has %d lines; its headings. Read a part with `search` or `from` and `to`:\n%s", name, len(lines), out)
		}
	}
	var b strings.Builder
	n := 0
	for i := 0; i < len(lines); i++ {
		if !definitionRe.MatchString(lines[i]) || len(leadingWS(lines[i])) > 8 {
			continue
		}
		e, _, ok := blockEnd(lines, i)
		// A nested one-liner (`let x = ...`) is no landmark.
		if !ok && len(leadingWS(lines[i])) > 0 || ok && e-i < 2 && len(leadingWS(lines[i])) > 0 {
			continue
		}
		if n++; b.Len() >= readMaxChars {
			fmt.Fprintf(&b, "[outline stopped before line %d; `search` for the rest]\n", i+1)
			break
		}
		fmt.Fprintf(&b, "%d-%d %s\n", i+1, max(e, i)+1, truncate(strings.TrimRight(lines[i], " \t{"), readAround))
	}
	if n == 0 {
		return readRange(name, content, 1, len(lines))
	}
	return fmt.Sprintf("%s has %d lines; its outline. Read a part with `search` (its name) or `from` and `to`:\n%s", name, len(lines), b.String())
}

// headings outlines a Markdown file: each heading with the lines up to the next one.
func headings(lines []string) string {
	var at []int
	fenced := false
	for i, l := range lines {
		if strings.HasPrefix(strings.TrimSpace(l), "```") {
			fenced = !fenced
		} else if !fenced && mdHeadingRe.MatchString(l) {
			at = append(at, i)
		}
	}
	var b strings.Builder
	for k, i := range at {
		if b.Len() >= readMaxChars {
			fmt.Fprintf(&b, "[headings stopped before line %d; `search` for the rest]\n", i+1)
			break
		}
		end := len(lines)
		if k+1 < len(at) {
			end = at[k+1]
		}
		fmt.Fprintf(&b, "%d-%d %s\n", i+1, end, truncate(lines[i], readAround))
	}
	return b.String()
}

var mdHeadingRe = regexp.MustCompile(`^#{1,6} `)

// around is the text next to a match, exact so it can be copied into old_text.
func around(line string, at []int) string {
	line = strings.TrimRight(line, " \t\r")
	lo, hi := max(at[0]-readAround/2, 0), min(max(at[1], at[0]+readAround/2)+readAround/2, len(line))
	if len(line) <= 2*readAround {
		lo, hi = 0, len(line)
	}
	for lo > 0 && !utf8.RuneStart(line[lo]) {
		lo--
	}
	for hi < len(line) && !utf8.RuneStart(line[hi]) {
		hi++
	}
	out := line[lo:hi]
	if lo > 0 {
		out = "[...]" + out
	}
	if hi < len(line) {
		out += "[...]"
	}
	return out
}

// definitionRe: a line that defines something, in the common languages.
var definitionRe = regexp.MustCompile(`^\s*(?:(?:pub(?:\([^)]*\))?|export|default|public|private|protected|internal|static|final|abstract|async|unsafe|extern|override|inline|virtual)\s+)*(?:func|fn|def|class|struct|type|interface|impl|enum|trait|function|mod|module|namespace|macro_rules!|const|static|var|let)\b`)

// span is a run of lines, 0-based and inclusive.
type span struct{ from, to int }

// searchFiles: with content, root is that one file. A definition is served as its block, another
// match with its neighbours in one file, or as `path:line: text` across a directory.
func searchFiles(root, name, search string, content ...string) string {
	type file struct {
		name  string
		lines []string
	}
	var files []file
	if len(content) > 0 {
		files = []file{{name, fileLines(content[0])}}
	} else {
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				if p != root && skipWalkDir(d.Name()) {
					return filepath.SkipDir
				}
				return nil
			}
			info, err := d.Info()
			if err != nil || !info.Mode().IsRegular() || info.Size() > readMaxFileSize {
				return nil
			}
			b, err := os.ReadFile(p)
			if err != nil || looksBinary(b) {
				return nil
			}
			rel, _ := filepath.Rel(root, p)
			files = append(files, file{filepath.Join(name, rel), fileLines(string(b))})
			return nil
		})
	}
	match := func(l string) []int {
		if i := strings.Index(l, search); i >= 0 {
			return []int{i, i + len(search)}
		}
		return nil
	}
	find := func() (hits [][]int, total int) {
		hits = make([][]int, len(files))
		for i, f := range files {
			for j, l := range f.lines {
				if match(l) != nil {
					hits[i] = append(hits[i], j)
					total++
				}
			}
		}
		return hits, total
	}
	hits, total := find()
	if total == 0 {
		if re, err := regexp.Compile(search); err == nil {
			match = re.FindStringIndex
			hits, total = find()
		}
	}
	if total == 0 {
		return fmt.Sprintf("no match for %q in %s (%d files searched)", search, name, len(files))
	}
	single := len(content) > 0
	var b strings.Builder
	shown := 0
	for i, f := range files {
		last := -1 // the last line served of this file
		for k := 0; k < len(hits[i]); k++ {
			h := hits[i][k]
			if h <= last {
				shown++ // inside what was just served
				continue
			}
			if shown >= readMaxHits || b.Len() >= readMaxChars {
				break
			}
			shown++
			sp, block := span{h, h}, false
			if definitionRe.MatchString(f.lines[h]) {
				if e, _, ok := blockEnd(f.lines, h); ok {
					sp.to, block = e, true
				}
			}
			if !block {
				if !single || len(f.lines[h]) > readLongLine {
					fmt.Fprintf(&b, "%s:%d: %s\n", f.name, h+1, around(f.lines[h], match(f.lines[h])))
					continue
				}
				// Neighbouring matches share one part; a long line is no neighbour.
				grow := func(to int) {
					for sp.to < min(to, len(f.lines)-1) && len(f.lines[sp.to+1]) <= readLongLine {
						sp.to++
					}
				}
				for sp.from > max(h-readContext, last+1) && len(f.lines[sp.from-1]) <= readLongLine {
					sp.from--
				}
				grow(h + readContext)
				for n := k + 1; n < len(hits[i]) && hits[i][n] <= sp.to+readContext && !definitionRe.MatchString(f.lines[hits[i][n]]) && len(f.lines[hits[i][n]]) <= readLongLine; n++ {
					grow(hits[i][n] + readContext)
				}
			}
			more := ""
			if n := fitLines(f.lines[sp.from:sp.to+1], readMaxChars-b.Len()); sp.from+n-1 < sp.to {
				more = fmt.Sprintf("[it goes on to line %d; next: from %d]\n", sp.to+1, sp.from+n+1)
				sp.to = sp.from + n - 1
			}
			fmt.Fprintf(&b, "%s lines %d-%d of %d:\n%s\n%s", f.name, sp.from+1, sp.to+1, len(f.lines), strings.Join(f.lines[sp.from:sp.to+1], "\n"), more)
			last = sp.to
		}
	}
	if shown < total {
		fmt.Fprintf(&b, "[%d of %d matches shown; narrow `path` or `search`]\n", shown, total)
	}
	return strings.TrimSuffix(b.String(), "\n")
}
