package main

import (
	"encoding/json"
	"strings"
	"testing"
)

// planArgs has a pipe in a command, a newline in a description and a verify list per subtask.
const planArgs = `{"clear":true,"subtasks":[` +
	`{"description":"Add humanBytes to prompt.go","verify":["go build ./...","gofmt -l ."]},` +
	`{"description":"Count rows with grep -c x | wc -l","verify":["go vet ./..."]},` +
	`{"description":"Wrap up\nsecond line","verify":[]}` +
	`],"report_only":false}`

func TestPlanTableEscapesCellsSoRowsCannotSplit(t *testing.T) {
	var p planResult
	if err := json.Unmarshal([]byte(planArgs), &p); err != nil {
		t.Fatal(err)
	}
	got := planTableHead
	for _, st := range p.Subtasks {
		got += planRow(st)
	}
	if !strings.Contains(got, `grep -c x \| wc -l`) {
		t.Errorf("pipe not escaped, row would split into phantom columns:\n%s", got)
	}
	if strings.Contains(got, "Wrap up\nsecond") {
		t.Errorf("embedded newline reached the cell, table would end early:\n%s", got)
	}
	if !strings.Contains(got, "Wrap up<br>second line") {
		t.Errorf("newline should survive as a break, not vanish:\n%s", got)
	}
	if !strings.Contains(got, `go build ./...<br>gofmt -l .`) {
		t.Errorf("verify steps should each get their own line:\n%s", got)
	}
	for _, line := range strings.Split(strings.TrimSpace(got), "\n") {
		if n := strings.Count(line, "|") - strings.Count(line, `\|`); n != 3 {
			t.Errorf("line has %d structural pipes, want 3: %q", n, line)
		}
	}
}

func TestRepairJSONClosesOpenStructures(t *testing.T) {
	for _, tc := range []struct{ name, in, want string }{
		{"open object", `{"a":1`, `{"a":1}`},
		{"open array", `{"a":[1,2`, `{"a":[1,2]}`},
		{"open string", `{"a":"hi`, `{"a":"hi"}`},
		{"dangling escape", `{"a":"hi\`, `{"a":"hi\\"}`},
		{"trailing comma", `{"a":[1],`, `{"a":[1]}`},
		{"dangling key", `{"a":`, `{"a":null}`},
		{"brackets in string", `{"a":"x{[", "b":2`, `{"a":"x{[", "b":2}`},
		{"already complete", `{"a":1}`, `{"a":1}`},
	} {
		if got := repairJSON(tc.in); got != tc.want {
			t.Errorf("%s: repairJSON(%q) = %q, want %q", tc.name, tc.in, got, tc.want)
		}
	}
}

func TestPlanCellKeepsLineStructureInsideOneRow(t *testing.T) {
	if got := planCell("first line\nsecond line"); got != "first line<br>second line" {
		t.Errorf("newline not turned into a break: %q", got)
	}
	for _, in := range []string{"a\nb", "a\r\nb", "a\n\n\n\nb", "\n\nlead", "trail\n\n"} {
		if got := planCell(in); strings.ContainsAny(got, "\n\r") {
			t.Errorf("planCell(%q) leaked a line break: %q", in, got)
		}
	}
	if got := planCell("a\n\n\n\nb"); got != "a<br><br>b" {
		t.Errorf("blank run should collapse to one gap: %q", got)
	}
	if got := planCell("\n\nmiddle\n\n"); got != "middle" {
		t.Errorf("blank lines at the edges should go: %q", got)
	}
	if got := planCell("cmd \\\n--flag"); got != `cmd \ <br>--flag` {
		t.Errorf("dangling backslash not defused: %q", got)
	}
	long := strings.Repeat("run the command and check it ", 60)
	if got := planCell(long); got != strings.TrimSpace(long) {
		t.Errorf("cell was altered: %d chars from %d", len(got), len(long))
	}
	// Leading indentation survives; interior runs still collapse.
	if got := planCell("func f() {\n\tif x {\n\t\treturn  y\n"); got != "func f() {<br>    if x {<br>        return y" {
		t.Errorf("indentation not preserved: %q", got)
	}
	if got := planCell("überprüfen die Änderung"); got != "überprüfen die Änderung" {
		t.Errorf("multi-byte text mangled: %q", got)
	}
}
