package main

import (
	"context"
	"encoding/json"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func needGofmt(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("gofmt"); err != nil {
		t.Skip("gofmt not available")
	}
}

func callFileTool(t *testing.T, a *agent, sid, name string, args map[string]any) (string, bool) {
	t.Helper()
	raw, _ := json.Marshal(args)
	for _, tool := range append(append([]Tool{}, fileTools...), readTool) {
		if tool.Def["function"].(map[string]any)["name"] == name {
			return tool.Execute(context.Background(), a, sid, string(raw))
		}
	}
	t.Fatalf("no tool %s", name)
	return "", false
}

func fileText(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

const ownStyle = "package main\n\nfunc main() {\n    x := 1\n    y:=2\n    println( x,y )\n}\n"

func TestFormatsOnlyAtTheEndAndFindsTheModelsText(t *testing.T) {
	needGofmt(t)
	a, s := newTestAgent(t)
	path := filepath.Join(s.Cwd, "main.go")
	callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": ownStyle})
	if got := fileText(t, path); got != ownStyle {
		t.Fatalf("formatted while the model works:\n%s", got)
	}
	a.formatPending(context.Background(), s)
	if got := fileText(t, path); !strings.Contains(got, "\ty := 2\n\tprintln(x, y)\n") {
		t.Fatalf("not formatted at the end:\n%s", got)
	}
	// Quoted as the model wrote it, not as the file has it.
	out, failed := callFileTool(t, a, s.ID, "edit_file", map[string]any{"path": path, "old_text": "y:=2\n    println( x,y )", "new_text": "y:=3\n    println( y,x )"})
	if failed || !strings.HasPrefix(out, "file written") {
		t.Fatalf("edit of the model's own text refused: %s", out)
	}
	a.formatPending(context.Background(), s)
	want := "package main\n\nfunc main() {\n\tx := 1\n\ty := 3\n\tprintln(y, x)\n}\n"
	if got := fileText(t, path); got != want {
		t.Errorf("got:\n%s", got)
	}
}

func TestLeavesUnformattedFilesAlone(t *testing.T) {
	needGofmt(t)
	a, s := newTestAgent(t)
	path := filepath.Join(s.Cwd, "main.go")
	if err := os.WriteFile(path, []byte(ownStyle), 0o644); err != nil {
		t.Fatal(err)
	}
	callFileTool(t, a, s.ID, "edit_file", map[string]any{"path": path, "old_text": "x := 1", "new_text": "x := 7"})
	a.formatPending(context.Background(), s)
	if got, want := fileText(t, path), strings.Replace(ownStyle, "x := 1", "x := 7", 1); got != want {
		t.Errorf("got:\n%s", got)
	}
}

// Code that does not parse yet waits for the formatter, as do the files of a cancelled turn.
func TestFormatMarkOutlivesBrokenCode(t *testing.T) {
	needGofmt(t)
	a, s := newTestAgent(t)
	path := filepath.Join(s.Cwd, "main.go")
	callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": "package main\n\nfunc main() {\n    x := 1\n"})
	a.formatPending(context.Background(), s)
	callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": ownStyle})
	a.formatPending(context.Background(), s)
	if got := fileText(t, path); !strings.Contains(got, "\tx := 1\n") {
		t.Errorf("not formatted once it parses:\n%s", got)
	}
}

func TestOutsideChangeIsKept(t *testing.T) {
	needGofmt(t)
	a, s := newTestAgent(t)
	path := filepath.Join(s.Cwd, "main.go")
	base := "package main\n\nfunc one() {\n\tprintln(1)\n}\n\nfunc two() {\n\tprintln(2)\n}\n"
	change := func(from, to string) {
		if err := os.WriteFile(path, []byte(strings.Replace(fileText(t, path), from, to, 1)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": base})
	change("println(2)", "println(22)")

	// Elsewhere in the file: the edit goes in and the change stays.
	if out, failed := callFileTool(t, a, s.ID, "edit_file", map[string]any{"path": path, "old_text": "println(1)", "new_text": "println(11)"}); failed {
		t.Fatalf("an edit beside the change was refused: %s", out)
	}
	if got := fileText(t, path); !strings.Contains(got, "println(11)") || !strings.Contains(got, "println(22)") {
		t.Fatalf("got:\n%s", got)
	}
	for name, args := range map[string]map[string]any{
		"start/end": {"path": path, "start": "func two()", "end": "}", "new_text": "func two() {\n\tprintln(3)\n}"},
		"old_text":  {"path": path, "old_text": "println(2)", "new_text": "println(3)"},
	} {
		t.Run(name, func(t *testing.T) {
			before := fileText(t, path)
			s.setView(path, fileView{strings.Replace(before, "22", "2", 1), strings.Replace(before, "22", "2", 1)})
			out, failed := callFileTool(t, a, s.ID, "edit_file", args)
			if !failed || !strings.Contains(out, "changed since you last saw") || !strings.Contains(out, "println(22)") {
				t.Fatalf("want a refusal that shows the lines, got: %s", out)
			}
			if fileText(t, path) != before {
				t.Error("something was written")
			}
		})
	}
	// Shown, so known: the same edit by its lines now goes in.
	s.setView(path, fileView{base, base})
	args := map[string]any{"path": path, "start": "func two()", "end": "}", "new_text": "func two() {\n\tprintln(4)\n}"}
	callFileTool(t, a, s.ID, "edit_file", args)
	if out, failed := callFileTool(t, a, s.ID, "edit_file", args); failed {
		t.Errorf("refused again after the lines were shown: %s", out)
	}
	// A whole rewrite would undo the change too.
	change("println(4)", "println(44)")
	if out, failed := callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": base}); !failed || !strings.Contains(out, "println(44)") {
		t.Errorf("write_file: want a refusal, got %s", out)
	}
	if out, failed := callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": base}); failed {
		t.Errorf("write_file refused twice: %s", out)
	}
	// Read in between: known.
	change("println(2)", "println(5)")
	callFileTool(t, a, s.ID, "read_file", map[string]any{"path": path, "from": 7, "to": 9})
	if out, failed := callFileTool(t, a, s.ID, "edit_file", args); failed {
		t.Errorf("refused although the change was read: %s", out)
	}
	// A new layout is no change.
	change("\tprintln(1)", "\t\tprintln( 1 )")
	if out, failed := callFileTool(t, a, s.ID, "edit_file", map[string]any{"path": path, "start": "func one()", "end": "}", "new_text": "func one() {}"}); failed {
		t.Errorf("a new layout counted as a change: %s", out)
	}
}

func TestForgottenAfterCompaction(t *testing.T) {
	a, s := newTestAgent(t)
	s.setView("/x", fileView{"a", "a"})
	s.forgetViews()
	if v := a.view(s, "/x", "b"); v.seen != "b" || v.mine != "b" {
		t.Errorf("got %+v", v)
	}
}

func TestGitRecordRe(t *testing.T) {
	for cmd, want := range map[string]bool{
		"git add -A && git commit -m x": true, "cd app && git -C . commit -F msg": true, "git -c user.name=x commit": true,
		"git status": false, "git log --grep add": false, "git diff": false,
	} {
		if gitRecordRe.MatchString(cmd) != want {
			t.Errorf("%q: want %v", cmd, want)
		}
	}
}

func TestFormattingIsNoNewCode(t *testing.T) {
	needGofmt(t)
	a, s := newTestAgent(t)
	path := filepath.Join(s.Cwd, "main.go")
	callFileTool(t, a, s.ID, "write_file", map[string]any{"path": path, "content": ownStyle})
	written := time.Now().Add(-time.Hour)
	if err := os.Chtimes(path, written, written); err != nil {
		t.Fatal(err)
	}
	a.formatPending(context.Background(), s)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := s.codeTime(path, info.ModTime()); !got.Before(time.Now().Add(-time.Minute)) {
		t.Errorf("a run of the tests before the formatting no longer counts: %v", got)
	}
	if later := info.ModTime().Add(time.Second); !s.codeTime(path, later).Equal(later) {
		t.Error("a later write counts as formatting")
	}
}

// Random edits of the package's own source, quoted from a badly laid out copy: the file must
// become what the same edit makes of that copy, formatted.
func TestEditsThroughTheModelsLayout(t *testing.T) {
	needGofmt(t)
	a, s := newTestAgent(t)
	files, _ := filepath.Glob("*.go")
	rnd := rand.New(rand.NewSource(3))
	done, through := 0, 0
	for _, i := range rnd.Perm(len(files))[:12] {
		text := fileText(t, files[i])
		if strings.Contains(text, "`") {
			text = "package main\n\nfunc f(a, b int) int {\n\tif a > b {\n\t\treturn a\n\t}\n\n\tc := a + b\n\treturn c * 2\n}\n"
		}
		lines := strings.Split(text, "\n")
		for j, l := range lines { // another indentation and spacing here and there
			if rnd.Intn(3) == 0 && !strings.Contains(l, `"`) && !strings.Contains(l, "//") && !strings.Contains(l, "'") {
				lines[j] = strings.ReplaceAll(strings.ReplaceAll(l, "\t", "    "), " := ", ":=")
			}
		}
		mine := strings.Join(lines, "\n")
		path := filepath.Join(s.Cwd, "f.go")
		file, ok := formatted(path, s.Cwd, mine)
		if !ok {
			t.Fatalf("%s: the changed layout does not parse", files[i])
		}
		for range 6 {
			from := rnd.Intn(len(lines) - 4)
			old := strings.Join(lines[from:from+1+rnd.Intn(3)], "\n")
			// Blank lines at the edges are matched loosely, so the result may differ by one.
			if old != strings.Trim(old, "\n") || strings.TrimSpace(old) == "" || strings.Count(mine, old) != 1 {
				continue
			}
			e := editSpec{oldText: old, newText: leadingWS(old) + "// changed\n" + old}
			want, ok := formatted(path, s.Cwd, strings.Replace(mine, old, e.newText, 1))
			if !ok {
				continue
			}
			next, view, _, _, msg := a.editAll(s, path, file, fileView{mine, file}, []editSpec{e})
			if msg != "" {
				t.Errorf("%s line %d refused: %s", files[i], from+1, firstLine(msg))
				continue
			}
			if got, _ := formatted(path, s.Cwd, next); got != want {
				t.Errorf("%s line %d: other code than the edit means", files[i], from+1)
			}
			if done++; !strings.Contains(file, old) {
				through++
				if !strings.Contains(view.mine, e.newText) {
					t.Errorf("%s line %d: the model's copy lost its own text", files[i], from+1)
				}
			}
		}
	}
	if done < 20 || through < 5 {
		t.Errorf("only %d edits, %d through the model's copy: the test proves nothing", done, through)
	}
}

// Two edits in one stretch the layouts write differently: the second must not undo the first.
func TestCarryTwoChangesInOneStretch(t *testing.T) {
	x := "a\nf( 1,\n 2,\n 3 )\nz"
	y := "a\nf(1, 2, 3)\nz"
	if got, want := carry(x, "a\nf( 9,\n 2,\n 8 )\nz", y), "a\nf( 9,\n 2,\n 8 )\nz"; got != want {
		t.Errorf("got %q", got)
	}
	if got, want := carry("a\nb\nc", "a\nn\nb\nc", "a\n\nb\nC"), "a\nn\n\nb\nC"; got != want {
		t.Errorf("insertion: got %q", got)
	}
}
