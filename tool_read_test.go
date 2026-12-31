package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestReadFile(t *testing.T) {
	a, s := newTestAgent(t)
	small := "package p\n\n// One is one.\nfunc One() int {\n\treturn 1\n}\n\nfunc Two() int {\n\treturn One() + One()\n}\n"
	var big strings.Builder
	big.WriteString("package p\n\n")
	for i := range 400 {
		fmt.Fprintf(&big, "func F%d() int {\n\tx := %d\n\treturn x\n}\n\n", i, i)
	}
	for name, text := range map[string]string{"long.md": "# One\n" + strings.Repeat("x", 9000) + " needle " + strings.Repeat("y", 1000) + "\n## Two\n" + strings.Repeat("z", 9000) + "\nlast\n", "wide.txt": strings.Repeat("w", 20000) + "\nSECOND\n", "small.go": small, "sub/big.go": big.String(), ".hidden/h.go": small, "bin.dat": "One\x00\x01"} {
		p := filepath.Join(s.Cwd, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		name, args string
		want, not  []string
		failed     bool
	}{
		{"a definition comes whole, with its range", `{"path":"small.go","search":"func One("}`, []string{"small.go lines 4-6 of 10:\nfunc One() int {\n\treturn 1\n}"}, []string{"Two"}, false},
		{"a use comes with its neighbours", `{"path":"small.go","search":"One() + One()"}`, []string{"lines 6-10 of 10:", "return One() + One()"}, []string{"package p"}, false},
		{"a directory: the block, and uses as one line each", `{"path":".","search":"One("}`, []string{"small.go lines 4-6 of 10:", "small.go:9: \treturn One() + One()"}, []string{".hidden", "bin.dat"}, false},
		{"path may be left out of a search", `{"search":"func F7("}`, []string{"sub/big.go lines 38-41 of"}, []string{"F70"}, false},
		{"a regular expression", `{"path":"sub","search":"func F(3|4)\\("}`, []string{"func F3()", "func F4()"}, []string{"func F5"}, false},
		{"lines", `{"path":"sub/big.go","from":3,"to":"6"}`, []string{"sub/big.go lines 3-6 of 2002:\nfunc F0() int {", "\n}"}, []string{"F1"}, false},
		{"a binary file is named, not shown", `{"path":"bin.dat"}`, []string{"bin.dat is a binary file of 5 bytes"}, []string{"One"}, true},
		{"nor searched", `{"path":"bin.dat","search":"One"}`, []string{"is a binary file"}, []string{"lines"}, true},
		{"a short file whole", `{"path":"small.go"}`, []string{"all 10 lines:\n" + strings.TrimSuffix(small, "\n")}, nil, false},
		{"a long file as its outline", `{"path":"sub/big.go"}`, []string{"has 2002 lines", "3-6 func F0() int\n", "1998-2001 func F399() int\n"}, []string{"return x"}, false},
		{"many matches are capped and counted", `{"path":"sub","search":"return x"}`, []string{"[40 of 400 matches shown"}, nil, false},
		{"no match", `{"path":".","search":"nowhere(("}`, []string{"no match for"}, nil, false},
		{"long lines count by their characters and stay whole", `{"path":"long.md","from":1,"to":5}`, []string{"long.md lines 1-3 of 5:", strings.Repeat("y", 1000) + "\n## Two\n[stopped after line 3", "Go on with from 4"}, []string{"zzz"}, false},
		{"a line over the limit still comes whole", `{"path":"wide.txt","from":1}`, []string{strings.Repeat("w", 20000) + "\n[stopped after line 1"}, []string{"SECOND"}, false},
		{"a match in a long line is the text around it", `{"path":"long.md","search":"needle"}`, []string{"long.md:2: [...]xxx", "x needle y", "yyy[...]"}, []string{strings.Repeat("x", 200), "Two"}, false},
		{"a long Markdown file as its headings", `{"path":"long.md"}`, []string{"1-2 # One\n3-5 ## Two"}, []string{"xxx"}, false},
		{"past the end", `{"path":"small.go","from":900}`, []string{"has only 10 lines"}, nil, false},
		{"missing", `{"path":"nope.go"}`, []string{"does not exist"}, nil, true},
		{"a directory as its files", `{"path":"."}`, []string{". is a directory, 5 files:", "small.go (", "sub/big.go ("}, []string{".hidden"}, false},
		{"outside the project", `{"path":"/etc/passwd"}`, []string{"outside project directory", "run_command"}, nil, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tu := callTool(t, a, s.ID, "read_file", tc.args)
			if tu.Failed != tc.failed {
				t.Errorf("failed = %v", tu.Failed)
			}
			for _, w := range tc.want {
				if !strings.Contains(tu.Output, w) {
					t.Errorf("missing %q in:\n%s", w, tu.Output)
				}
			}
			for _, n := range tc.not {
				if strings.Contains(tu.Output, n) {
					t.Errorf("unwanted %q in:\n%s", n, tu.Output)
				}
			}
		})
	}
}

// A directory too large for a list comes one level deep, so the model picks where to look.
func TestReadFileLargeDirectory(t *testing.T) {
	a, s := newTestAgent(t)
	if err := os.MkdirAll(filepath.Join(s.Cwd, "many", "d"), 0o755); err != nil {
		t.Fatal(err)
	}
	for i := range 300 {
		if err := os.WriteFile(filepath.Join(s.Cwd, "many", "d", fmt.Sprintf("f%d.txt", i)), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(s.Cwd, "many", "top.txt"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := callTool(t, a, s.ID, "read_file", `{"path":"many"}`).Output
	if want := "many is a directory with 301 files in all; its first level:\ntop.txt (5 bytes)\nd/ (300 files)"; got != want {
		t.Errorf("got:\n%s\nwant:\n%s", got, want)
	}
}

// A skill the base skill only names is read on demand, though no project holds the file.
func TestReadServesShippedSkill(t *testing.T) {
	a, s := newTestAgent(t)
	read := func(path string) (string, bool) {
		return readTool.Execute(t.Context(), a, s.ID, `{"path": "`+path+`"}`)
	}
	named := regexp.MustCompile("SKILL-[a-z]+\\.md")
	entries, err := resMD.ReadDir("res")
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		data, _ := resMD.ReadFile("res/" + e.Name())
		for _, name := range named.FindAllString(string(data), -1) {
			if out, failed := read(name); failed || out != skillBody(s.Cwd, name) || out == "" {
				t.Errorf("%s names %s, but read_file answers: %s", e.Name(), name, truncate(out, 200))
			}
		}
	}
	if out, failed := read("SKILL-nothing.md"); !failed {
		t.Errorf("a skill that does not exist was served: %s", out)
	}
	if err := os.WriteFile(filepath.Join(s.Cwd, sessionDir, "SKILL-gui.md"), []byte("our own\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, _ := read("SKILL-gui.md"); out != "our own\n" {
		t.Errorf("the project's override was not served: %s", truncate(out, 200))
	}
}

func TestReadRangeTakesASmallerToAsLines(t *testing.T) {
	content := strings.Repeat("x\n", 500)
	for _, tc := range []struct {
		from, to int
		want     string
	}{{120, 180, "lines 120-180 of 500"}, {250, 200, "lines 250-449 of 500"}, {450, 200, "lines 450-500 of 500"}, {100, 0, "lines 100-500 of 500"}, {7, 7, "lines 7-7 of 500"}, {0, 20, "lines 1-20 of 500"}} {
		if got := readRange("a", content, tc.from, tc.to); !strings.Contains(got, tc.want) {
			t.Errorf("%d to %d: %q, want %q", tc.from, tc.to, firstLine(got), tc.want)
		}
	}
}
