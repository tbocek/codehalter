package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPassedTest(t *testing.T) {
	run := func(cmd, out string) ToolUse {
		return ToolUse{Name: "run_command", Input: fmt.Sprintf(`{"command":%q}`, cmd), Output: out}
	}
	edit := ToolUse{Name: "edit_file", Output: "file written successfully"}
	for _, tc := range []struct {
		name string
		uses []ToolUse
		want bool
	}{
		{"test after the edit", []ToolUse{edit, run("cd /x && go test ./...", "exit 0\n\nok  \tx\t0.1s")}, true},
		{"test before the edit", []ToolUse{run("go test ./...", "exit 0\n\nok"), edit}, false},
		{"test fails", []ToolUse{edit, run("go test ./...", "exit 1\n\nFAIL")}, false},
		{"passed, then failed", []ToolUse{edit, run("go test ./...", "exit 0"), run("go test -race ./...", "exit 1")}, false},
		{"exit status shown", []ToolUse{edit, run(`go test ./... > /tmp/t.log 2>&1; echo "exit=$?"`, "exit 0\n\nexit=0")}, true},
		{"failure hidden by echo", []ToolUse{edit, run(`go test ./... > /tmp/t.log 2>&1; echo "exit=$?"`, "exit 0\n\nexit=1")}, false},
		{"a pipe that shows nothing", []ToolUse{edit, run("go test ./... | tail -1", "exit 0\n\n")}, false},
		{"the shell's own test", []ToolUse{edit, run(`cd /x && test "$(grep -c a f)" -eq 1 && echo yes`, "exit 0\n\nyes")}, false},
		{"only a log named test", []ToolUse{edit, run("make > /tmp/test.log", "exit 0\n\n")}, false},
		{"a command changed the project", []ToolUse{edit, {Name: "run_command", Input: `{"command":"sed -i s/a/b/ x"}`, Output: "exit 0", Changed: true}, run("go test ./...", "exit 0\n\nok")}, false},
	} {
		if got := passedTest(tc.uses); (got != "") != tc.want {
			t.Errorf("%s: %q, want one: %v", tc.name, got, tc.want)
		}
	}
}

func TestShortCheckText(t *testing.T) {
	uses := []ToolUse{{Name: "edit_file", Output: "file written successfully"}, {Name: "run_command", Input: `{"command":"go test ./..."}`, Output: "exit 0\n\nok"}}
	file := func(n int, x string) string { return "package a\n" + strings.Repeat(x+"\n", n) + "// end\n" }
	for _, tc := range []struct {
		name  string
		edits []fileEdit
		want  bool
	}{
		{"one line", []fileEdit{{"a.go", file(1, "const max = 100"), file(1, "const max = 250")}}, true},
		{"four lines", []fileEdit{{"a.go", file(4, "a"), file(4, "b")}}, true},
		{"five lines", []fileEdit{{"a.go", file(5, "a"), file(5, "b")}}, false},
		{"three and two", []fileEdit{{"a.go", file(3, "a"), file(3, "b")}, {"b.go", file(2, "a"), file(2, "b")}}, false},
		{"a new file", []fileEdit{{"a.go", "", "package a\n"}}, false},
		{"nothing changed", []fileEdit{{"a.go", file(1, "a"), file(1, "a")}}, false},
		{"no edit known", nil, false},
	} {
		s := &Session{}
		s.rt.edits = tc.edits
		got := s.shortCheckText("Change max to 250.", uses)
		if (got != "") != tc.want {
			t.Errorf("%s: %q, want one: %v", tc.name, got, tc.want)
		}
		if tc.name == "one line" && (!strings.HasPrefix(got, completionCheckMark) || !strings.Contains(got, "Change max to 250.") || !strings.Contains(got, "\na.go\n- const max = 100\n+ const max = 250\n")) {
			t.Errorf("the short check lacks the request or the change:\n%s", got)
		}
		if got != "" && strings.Contains(got, "<request>") {
			t.Error("a later full check would take the short one for the full text and only point to it")
		}
	}
}

// The whole way: a small tested edit gets the short check, and work it finds gets the full one.
func TestSmallChangeGetsTheShortCheck(t *testing.T) {
	bash := func(id, cmd string) string {
		return sseToolCall(id, "run_command", fmt.Sprintf(`{"command":%q}`, cmd))
	}
	a, s, mock := planPhaseAgent(t,
		sseToolCall("e1", "edit_file", `{"path":"a.txt","old_text":"max 100","new_text":"max 250"}`),
		bash("t1", "go test ./..."), sseToolCall("r1", respondToolName, `{"message":"done"}`),
		sseToolCall("c1", submitPlanToolName, `{"subtasks":[{"description":"the default too"}],"request_quote":"max and the default"}`),
		sseToolCall("e2", "edit_file", `{"path":"a.txt","old_text":"def 1","new_text":"def 2"}`),
		sseToolCall("r2", respondToolName, `{"message":"done"}`),
		sseToolCall("c2", submitPlanToolName, `{"answer":"done"}`),
		sseText("No documentation change needed."))
	if err := os.WriteFile(filepath.Join(s.Cwd, "a.txt"), []byte("max 100\ndef 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a.tools.add(fakeTool("run_command", func(string) (string, bool) { return "exit 0\n\nok", false }))
	s.AddUser("Raise the max and the default.")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	last := func(i int) string {
		m := mock.request(i)["messages"].([]any)
		return fmt.Sprint(m[len(m)-1])
	}
	if got := last(3); !strings.Contains(got, "the change is small") || !strings.Contains(got, "+ max 250") {
		t.Errorf("a small tested change did not get the short check:\n%s", got)
	}
	if got := last(6); strings.Contains(got, "the change is small") || !strings.Contains(got, "use the result once yourself") {
		t.Errorf("the check after more work is not the full one:\n%s", got)
	}
}
