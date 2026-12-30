package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestParseLineRange(t *testing.T) {
	cases := []struct {
		frag             string
		wantStart, wantE int
	}{
		{"L810-845", 810, 845},
		{"810:845", 810, 845},
		{"810-845", 810, 845},
		{"L810", 810, 810},
		{"", 0, 0},
		{"nodigits", 0, 0},
	}
	for _, c := range cases {
		if s, e := parseLineRange(c.frag); s != c.wantStart || e != c.wantE {
			t.Errorf("parseLineRange(%q) = %d,%d, want %d,%d", c.frag, s, e, c.wantStart, c.wantE)
		}
	}
}

func TestReadLinkedResource(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "f.go")
	if err := os.WriteFile(path, []byte("a\nb\nc\nd\ne\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if snip, label, ok := readLinkedResource(dir, "file://"+path+"#L2-4"); !ok || snip != "b\nc\nd" || label != "f.go:2-4" {
		t.Errorf("range read = %q,%q,%v", snip, label, ok)
	}
	if snip, label, ok := readLinkedResource(dir, "file://"+path); !ok || snip != "a\nb\nc\nd\ne\n" || label != "f.go" {
		t.Errorf("full read = %q,%q,%v", snip, label, ok)
	}
	if _, _, ok := readLinkedResource(dir, "file:///etc/passwd"); ok {
		t.Errorf("expected refusal for path outside workspace")
	}
	if _, _, ok := readLinkedResource(dir, "file://"+filepath.Join(dir, "nope.go")); ok {
		t.Errorf("expected refusal for missing file")
	}
	// A symlink pointing out of the project passes a prefix test and must be refused.
	outside := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(outside, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "link.txt")
	if err := os.Symlink(outside, link); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	if snip, _, ok := readLinkedResource(dir, "file://"+link); ok {
		t.Errorf("a symlink out of the project was inlined: %q", snip)
	}
}

func TestParseResourceURI(t *testing.T) {
	cases := map[string][2]string{
		"file:///workspaces/codehalter/llm.go":          {"/workspaces/codehalter/llm.go", ""},
		"file:///workspaces/codehalter/llm.go#L801-836": {"/workspaces/codehalter/llm.go", "L801-836"},
		"file:///a%20b/c.go":                            {"/a b/c.go", ""},
		"/plain/path.go":                                {"/plain/path.go", ""},
		"https://example.com/x":                         {"https://example.com/x", ""},
		"":                                              {"", ""},
	}
	for uri, want := range cases {
		if path, frag := parseResourceURI(uri); path != want[0] || frag != want[1] {
			t.Errorf("parseResourceURI(%q) = %q, %q, want %q, %q", uri, path, frag, want[0], want[1])
		}
	}
}

// Pins that an outside linked file is named, not read, and an image becomes a reference, not bytes.
func TestPromptContent(t *testing.T) {
	dir := t.TempDir()
	text, images := promptContent(dir, []ContentBlock{
		{Type: "text", Text: "why do we need this?"},
		{Type: "resource", Resource: &EmbeddedResource{URI: "file:///x/llm.go#L801-836", Text: "func f() {}"}},
		{Type: "resource_link", URI: "file:///etc/passwd", Name: "passwd"},
		{Type: "image", MimeType: "image/png", Data: "aGVsbG8="},
	})
	for _, want := range []string{
		"why do we need this?",
		"[Attached context from /x/llm.go (L801-836)]",
		"func f() {}",
		"[Referenced file: passwd (/etc/passwd)]",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("text is missing %q; got:\n%s", want, text)
		}
	}
	if strings.Contains(text, "root:") {
		t.Error("a file outside the project was inlined")
	}
	if len(images) != 1 || !strings.HasPrefix(images[0].ID, "img_") || images[0].MimeType != "image/png" {
		t.Errorf("images = %+v, want one content-addressed png", images)
	}
	_, again := promptContent(dir, []ContentBlock{{Type: "image", MimeType: "image/png", Data: "aGVsbG8="}})
	if len(again) != 1 || again[0].ID != images[0].ID {
		t.Errorf("re-pasting the same image gave %+v, want id %s", again, images[0].ID)
	}
}

func TestHumanFormatters(t *testing.T) {
	for _, c := range []struct {
		n    int
		want string
	}{
		{0, "0"}, {543, "543"}, {1234, "1.2k"}, {12000, "12k"},
		{543490, "543k"}, {1_500_000, "1.5m"}, {2_000_000_000, "2g"},
	} {
		if got := humanCount(c.n); got != c.want {
			t.Errorf("humanCount(%d)=%q want %q", c.n, got, c.want)
		}
	}
	for _, c := range []struct {
		ms   int64
		want string
	}{
		{5500, "5.5s"}, {61000, "1m1s"}, {3661000, "1h1m1s"}, {120000, "2m0s"},
	} {
		if got := humanDuration(c.ms); got != c.want {
			t.Errorf("humanDuration(%d)=%q want %q", c.ms, got, c.want)
		}
	}
	if got := humanRate(200, 500); got != "400" {
		t.Errorf("humanRate(200,500)=%q want 400", got)
	}
}

// Phase guidance must live in the cached prefix, not be re-sent per turn.
func TestSystemPromptCarriesPhaseGuidance(t *testing.T) {
	a, s := newTestAgent(t)
	dir := filepath.Join(s.Cwd, ".codehalter")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{
		"PLAN.md":    "PLAN_SENTINEL planning guidance",
		"EXECUTE.md": "EXEC_SENTINEL execution guidance",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	sp, err := a.systemPrompt(s.ID)
	if err != nil {
		t.Fatalf("systemPrompt: %v", err)
	}
	for _, want := range []string{"PLAN_SENTINEL", "EXEC_SENTINEL"} {
		if !strings.Contains(sp, want) {
			t.Errorf("system prompt missing %q: phase guidance not carried in the prefix", want)
		}
	}
	// Every request starts in the execution phase, so its guidance comes first.
	if strings.Index(sp, "EXEC_SENTINEL") > strings.Index(sp, "PLAN_SENTINEL") {
		t.Error("PLAN.md comes before EXECUTE.md in the system prompt")
	}
}

// Pins project-root only, AGENTS.md first, trimmed, whitespace-only skipped.
func TestLoadAgentsFile(t *testing.T) {
	dir := t.TempDir()
	if name, content := loadAgentsFile(dir); name != "" || content != "" {
		t.Errorf("no agents file → empty, got %q / %q", name, content)
	}

	if err := os.WriteFile(filepath.Join(dir, "agent.md"), []byte("\n  be concise  \n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if name, content := loadAgentsFile(dir); name != "agent.md" || content != "be concise" {
		t.Errorf("agent.md should be found+trimmed, got %q / %q", name, content)
	}

	if err := os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte("canonical conventions"), 0o644); err != nil {
		t.Fatal(err)
	}
	if name, content := loadAgentsFile(dir); name != "AGENTS.md" || content != "canonical conventions" {
		t.Errorf("AGENTS.md should win priority, got %q / %q", name, content)
	}

	empty := t.TempDir()
	if err := os.WriteFile(filepath.Join(empty, "AGENTS.md"), []byte("   \n\t\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if name, _ := loadAgentsFile(empty); name != "" {
		t.Errorf("whitespace-only AGENTS.md should be skipped, got %q", name)
	}
}

func TestSystemPromptIncludesAgentsFile(t *testing.T) {
	a, s := newTestAgent(t)
	if err := os.WriteFile(filepath.Join(s.Cwd, "AGENTS.md"), []byte("Always use tabs."), 0o644); err != nil {
		t.Fatal(err)
	}
	sp, err := a.systemPrompt(s.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sp, "## Project instructions (AGENTS.md)") || !strings.Contains(sp, "Always use tabs.") {
		t.Errorf("system prompt should fold in AGENTS.md:\n%s", sp)
	}
	if !strings.Contains(sp, "It is a brief, not a log") || strings.Contains(sp, "over its") {
		t.Errorf("a short brief must carry the brief rule and no size flag:\n%s", sp)
	}
	long := strings.Repeat("- a line of notes about what some round built\n", 400)
	if err := os.WriteFile(filepath.Join(s.Cwd, "AGENTS.md"), []byte(long), 0o644); err != nil {
		t.Fatal(err)
	}
	if sp, _ = a.systemPrompt(s.ID); !strings.Contains(sp, "KB now, over its 12 KB budget") {
		t.Error("an oversized brief was not flagged")
	}
}

func TestDeriveTitle(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want string
	}{
		{"short prompt is used as-is", "Fix the login bug", "Fix the login bug"},
		{"leading blank lines skipped", "\n\n  Add a healthcheck  ", "Add a healthcheck"},
		{"only the first line", "Update the parser\n\nIt panics on empty input.", "Update the parser"},
		{"runs of whitespace collapse", "Add   a\ttest", "Add a test"},
		{"macro name survives", "/commit", "/commit"},
		{"no text at all", "\n  \n", ""},
		{
			"long prompt cut on a word boundary",
			"Please refactor the terminal watchdog so that it polls the client instead of streaming",
			"Please refactor the terminal watchdog so that it polls the…",
		},
		{
			"unbreakable token is cut mid-token rather than vanishing",
			strings.Repeat("x", 100),
			strings.Repeat("x", sessionTitleMax) + "…",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := deriveTitle(tc.in); got != tc.want {
				t.Errorf("deriveTitle(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestSetSessionTitleAnnouncesOnce(t *testing.T) {
	h := newTerminalHarness(t)

	h.agent.setSessionTitle(context.Background(), h.sess, "Wire up the MCP import")
	u := h.waitForKind("session_info_update")
	if u == nil {
		t.Fatalf("no session_info_update sent; got %v", h.sentUpdates())
	}
	if u["title"] != "Wire up the MCP import" {
		t.Errorf("title = %v, want the first line of the prompt", u["title"])
	}
	if h.sess.Title != "Wire up the MCP import" {
		t.Errorf("sess.Title = %q, want it persisted on the session", h.sess.Title)
	}

	h.agent.setSessionTitle(context.Background(), h.sess, "Wire up the MCP import")
	h.waitFor(func() bool { return len(h.updatesOfKind("session_info_update")) > 1 })
	if n := len(h.updatesOfKind("session_info_update")); n != 1 {
		t.Errorf("sent %d session_info_updates, want 1: the title didn't change", n)
	}
}

func TestSpecStopIsAnInstructionNotSteer(t *testing.T) {
	a, s := newTestAgent(t)
	ctx, release, ok := a.holdTurn(context.Background(), s, true)
	if !ok {
		t.Fatal("could not hold the turn")
	}
	defer release()
	_ = ctx
	prompt := func(text string) {
		t.Helper()
		if _, err := a.Prompt(context.Background(), PromptRequest{SessionId: s.ID, Content: []ContentBlock{{Type: "text", Text: text}}}); err != nil {
			t.Fatalf("Prompt(%q): %v", text, err)
		}
	}

	prompt("/spec stop") // no loop running
	if s.takeSpecStop() {
		t.Error("a stop was requested with no loop running")
	}
	if q := s.takePending(); len(q) != 0 {
		t.Errorf("/spec stop was queued as steer text: %v", q)
	}

	s.setSpecFence(filepath.Join(s.Cwd, "spec"))
	defer s.setSpecFence("")
	prompt("/spec stop")
	if !s.takeSpecStop() {
		t.Error("the running loop did not get the stop request")
	}
	if q := s.takePending(); len(q) != 0 {
		t.Errorf("/spec stop was queued as steer text: %v", q)
	}
	prompt("also update the README")
	if q := s.takePending(); len(q) != 1 {
		t.Errorf("an ordinary message during the loop must still steer: %v", q)
	}
}

// A replan is told what the failed subtask spent its calls on, counted in code.
func TestReplanCarriesFailureDigest(t *testing.T) {
	read := sseToolCall("r", "read_file", `{"path":"a.rs"}`)
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"change a.rs"}]}`),
		read, read, read,
		sseText("done, I think"), sseText("still done"), // no respond: the subtask fails
		sseToolCall("p2", respondToolName, `{"message":"nothing more to do"}`),
		sseToolCall("p3", submitPlanToolName, `{"answer":"same"}`),
	)
	a.tools.add(fakeTool("read_file", func(string) (string, bool) { return "fn a() {}", false }))
	s.AddUser("change a.rs")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	replan := fmt.Sprint(mock.request(mock.callCount() - 1)["messages"])
	for _, want := range []string{"REPLAN: prior subtask failed", "3 tool calls, 3 of them reads", "It changed no file.", "`read_file {\"path\":\"a.rs\"}` 3 times"} {
		if !strings.Contains(replan, want) {
			t.Errorf("the replan request lacks %q", want)
		}
	}
}

func TestFailureDigest(t *testing.T) {
	read := ToolUse{Name: "read_file", Input: `{"path":"a.rs"}`, Output: "fn a() {}"}
	edit := ToolUse{Name: "edit_file", Input: `{"path":"src/a.rs"}`, Output: "file written successfully"}
	refused := ToolUse{Name: "edit_file", Input: `{"path":"src/b.rs"}`, Output: "error: old_text not found in src/b.rs"}
	build := ToolUse{Name: "run_command", Input: `{"command":"cargo build"}`, Output: "exit 0\n\nFinished the dev profile in 2.3 seconds"}
	sedI := ToolUse{Name: "run_command", Input: `{"command":"sed -i s/a/b/ x.rs"}`, Output: "exit 0", Changed: true}
	label := func(l string) ToolUse {
		return ToolUse{Name: "run_command", Input: fmt.Sprintf(`{"command":"echo %s; grep -n prompt spec.md"}`, l),
			Output: "exit 0\n\n" + l + "\n12:the prompt is assembled from the spec slice"}
	}
	var hunt []ToolUse
	for i := range 20 {
		hunt = append(hunt, ToolUse{Name: "read_file", Input: fmt.Sprintf(`{"path":"f%d.rs"}`, i), Output: fmt.Sprintf("file %d", i)})
	}
	for _, tc := range []struct {
		name      string
		uses      []ToolUse
		want, not []string
	}{
		{"reads only", []ToolUse{read, read, read},
			[]string{"3 tool calls, 3 of them reads or searches, 0 edits, 0 commands run.", "It changed no file.", "Repeated: `read_file {\"path\":\"a.rs\"}` 3 times."}, nil},
		{"a refused edit is no edit", []ToolUse{edit, refused, build},
			[]string{"3 tool calls, 0 of them reads or searches, 1 edits, 1 commands run.", "Files changed through edits: src/a.rs."}, []string{"src/b.rs", "Repeated"}},
		{"a shell write is an edit and a run", []ToolUse{sedI},
			[]string{"1 edits, 1 commands run."}, []string{"It changed no file.", "Files changed"}},
		{"the same answer under new labels", []ToolUse{label("one"), label("two"), label("three")},
			[]string{"Repeated: `echo one; grep -n prompt spec.md` 3 times."}, nil},
		{"a long hunt", hunt, []string{"It kept looking things up"}, []string{"Repeated"}},
		// Every edit that worked answers alike; only the same edit again is a repeat.
		{"different edits that worked", []ToolUse{edit, {Name: "edit_file", Input: `{"path":"src/c.rs"}`, Output: edit.Output}, {Name: "edit_file", Input: `{"path":"src/d.rs"}`, Output: edit.Output}},
			[]string{"3 edits"}, []string{"Repeated"}},
		{"the same edit again", []ToolUse{edit, edit, edit}, []string{"Repeated: `edit_file {\"path\":\"src/a.rs\"}` 3 times."}, nil},
	} {
		got := failureDigest(tc.uses)
		for _, w := range tc.want {
			if !strings.Contains(got, w) {
				t.Errorf("%s: digest lacks %q:\n%s", tc.name, w, got)
			}
		}
		for _, n := range tc.not {
			if strings.Contains(got, n) {
				t.Errorf("%s: digest has %q:\n%s", tc.name, n, got)
			}
		}
	}
}

// The same failure again tells the replan to change approach; at maxReplans the
// turn stops without another planner call.
func TestOrchestrateRepeatedFailureAndReplanBudget(t *testing.T) {
	plan := sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"change a.rs"}]}`)
	// An executor revising the plan to nothing fails its subtask in one call, the same way each time.
	fail := sseToolCall("e", submitPlanToolName, `{"clear":true,"subtasks":[]}`)
	var resp []string
	for range maxSameFailure {
		resp = append(resp, plan, fail)
	}
	a, s, mock := planPhaseAgent(t, resp...)
	s.AddUser("change a.rs")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 2*maxSameFailure {
		t.Errorf("%d model calls, want %d: the third same failure ends it", got, 2*maxSameFailure)
	}
	if first := fmt.Sprint(mock.request(2)["messages"]); !strings.Contains(first, "REPLAN: prior subtask failed: executor called submit_plan with no usable subtasks") || strings.Contains(first, "Same failure") {
		t.Errorf("the first replan should carry the failure and no repeat note")
	}
	if second := fmt.Sprint(mock.request(4)["messages"]); !strings.Contains(second, "Same failure has surfaced 2 times") {
		t.Errorf("the second replan of the same failure lacks the repeat note")
	}
}

// Inside a /spec round the documenter does not run: the round plans its own docs step.
func TestSpecRoundSkipsTheDocumenter(t *testing.T) {
	for _, fenced := range []bool{false, true} {
		resp := []string{
			sseToolCall("p1", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"change a.rs"}]}`),
			sseToolCall("w1", "write_file", `{"path":"a.rs","content":"fn main() {}\n"}`),
			sseToolCall("e1", respondToolName, `{"message":"changed"}`),
		}
		if !fenced { // the completion check, then the documenter
			resp = append(resp, sseToolCall("c1", submitPlanToolName, `{"answer":"done"}`), sseText("nothing to document"))
		}
		a, s, mock := planPhaseAgent(t, resp...)
		if fenced {
			s.setSpecFence(filepath.Join(s.Cwd, "spec"))
		}
		s.AddUser("make main empty")
		if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
			t.Fatal(err)
		}
		if want := map[bool]int{false: 5, true: 3}[fenced]; mock.callCount() != want {
			t.Errorf("fenced=%v: %d model calls, want %d", fenced, mock.callCount(), want)
		}
	}
}

// A prompt during startup waits for it, unless startup is asking the user
// something; `--cli -p` prompts at once and was refused every time.
func TestPromptDuringStartup(t *testing.T) {
	a, s := newTestAgent(t)
	req := PromptRequest{SessionId: s.ID, Content: []ContentBlock{{Type: "text", Text: "what does Shout do?"}}}

	a.indexDone = make(chan struct{})
	a.asking.Add(1)
	if _, err := a.Prompt(context.Background(), req); err == nil || !strings.Contains(err.Error(), "answer the pending question") {
		t.Errorf("a prompt while startup asks: err = %v, want the refusal", err)
	}
	a.asking.Add(-1)

	done := make(chan error, 1)
	go func() {
		_, err := a.Prompt(context.Background(), req)
		done <- err
	}()
	select {
	case err := <-done:
		t.Fatalf("the prompt did not wait for startup: %v", err)
	case <-time.After(100 * time.Millisecond):
	}
	// Startup ends on a problem: the waiting prompt reports it.
	a.mu.Lock()
	a.abortReason = "setup failed: no LLM"
	a.mu.Unlock()
	close(a.indexDone)
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "setup failed: no LLM") {
			t.Errorf("after startup: err = %v, want startup's problem", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the prompt still waits after startup ended")
	}
}

// `--cli -p` prompts before startup has found its fix cards. The prompt used to take the
// turn and then wait for startup, which waited for the turn to offer the cards: neither
// moved. Startup now hands the cards to the waiting prompt, which offers them after its turn,
// each once even when its own checks find the same problem.
func TestStartupHandsFixCardsToAWaitingPrompt(t *testing.T) {
	a, s := newTestAgent(t)
	a.indexDone = make(chan struct{})
	done := make(chan error, 1)
	go func() {
		_, err := a.Prompt(context.Background(), PromptRequest{SessionId: s.ID, Content: []ContentBlock{{Type: "text", Text: "build it"}}})
		done <- err
	}()
	for deadline := time.Now().Add(3 * time.Second); a.awaitingStartup.Load() == 0; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the prompt never waited for startup")
		}
	}
	fixes := []fixProblem{{desc: "🟡 No AGENT.md", prompt: "write it"}}
	offered := make(chan struct{})
	go func() {
		a.offerStartupFixes(context.Background(), s, fixes)
		close(offered)
	}()
	select {
	case <-offered:
	case <-time.After(3 * time.Second):
		t.Fatal("startup waits on the prompt that waits on it")
	}
	if got := s.takeFixes([]fixProblem{{desc: "🟡 No AGENT.md"}, {desc: "🟡 install gopls"}}); len(got) != 2 {
		t.Errorf("merged cards = %v, want the two distinct ones", got)
	}
	// End startup on a problem, so the prompt returns without a model.
	a.mu.Lock()
	a.abortReason = "setup failed: no LLM"
	a.mu.Unlock()
	close(a.indexDone)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the prompt still waits after startup ended")
	}
}

// Stop while a prompt waits for startup ends that prompt. It holds no turn then, and Stop
// also cancels startup, whose end used to let the prompt through.
func TestStopReachesAPromptWaitingForStartup(t *testing.T) {
	a, s := newTestAgent(t)
	a.indexDone = make(chan struct{})
	done := make(chan PromptResponse, 1)
	go func() {
		resp, _ := a.Prompt(context.Background(), PromptRequest{SessionId: s.ID, Content: []ContentBlock{{Type: "text", Text: "build it"}}})
		done <- resp
	}()
	for deadline := time.Now().Add(3 * time.Second); a.awaitingStartup.Load() == 0; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the prompt never waited for startup")
		}
	}
	a.Cancel(context.Background(), CancelNotification{SessionId: s.ID})
	close(a.indexDone) // what the cancelled startup does next
	select {
	case resp := <-done:
		if resp.StopReason != "cancelled" {
			t.Errorf("stop reason = %q, want cancelled", resp.StopReason)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Stop did not reach the waiting prompt")
	}
	if len(s.Messages) != 0 {
		t.Errorf("the stopped prompt still ran: %d messages", len(s.Messages))
	}
}

// In the CLI a line typed while a question is open answers it, so a prompt arriving while
// startup asks is a `-p` one, sent before anyone could answer: it waits rather than fail.
func TestStandalonePromptWaitsWhileStartupAsks(t *testing.T) {
	a, s := newTestAgent(t)
	a.standalone = true
	a.indexDone = make(chan struct{})
	a.asking.Add(1)
	done := make(chan error, 1)
	go func() {
		_, err := a.Prompt(context.Background(), PromptRequest{SessionId: s.ID, Content: []ContentBlock{{Type: "text", Text: "build it"}}})
		done <- err
	}()
	select {
	case err := <-done:
		t.Fatalf("refused while startup asks: %v", err)
	case <-time.After(100 * time.Millisecond):
	}
	a.asking.Add(-1)
	a.mu.Lock()
	a.abortReason = "setup failed: no LLM"
	a.mu.Unlock()
	close(a.indexDone)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the prompt still waits after startup ended")
	}
}

// The phase in progress tells Zed what the CLI's status row tells: the phase, the time, what
// runs now and the last speeds, refreshed every second while the phase lasts; its _meta gives
// the CLI the parts. A running tool is no part of it: its card shows it.
func TestPhaseStatus(t *testing.T) {
	h := newTerminalHarness(t)
	a, s := h.agent, h.sess
	s.startTurn(time.Now().Add(-90 * time.Second))
	inProgress := func() (string, map[string]any) {
		ups := h.updatesOfKind("plan")
		if len(ups) == 0 {
			return "", nil
		}
		entries, _ := ups[len(ups)-1]["entries"].([]any)
		for _, e := range entries {
			if em, _ := e.(map[string]any); em["status"] == "in_progress" {
				meta, _ := em["_meta"].(map[string]any)
				return em["content"].(string), meta
			}
		}
		return "", nil
	}
	shows := func(what string) {
		t.Helper()
		if !h.waitFor(func() bool { c, _ := inProgress(); return strings.Contains(c, what) }) {
			c, _ := inProgress()
			t.Fatalf("status %q never showed %q", c, what)
		}
	}

	a.sendPhase(context.Background(), s.ID, 1, false)
	shows("Executing · 1m3")
	a.setStatus(context.Background(), s.ID, "queued")
	shows(" · queued")
	if c, meta := inProgress(); !strings.HasSuffix(c, " · queued") || meta["codehalter.phase"] != "Executing" || meta["codehalter.meter"] != "queued" {
		t.Errorf("queued: %q %v", c, meta)
	}
	stop := a.startStatusMeter(context.Background(), s.ID, func() string { return "llm[0] ↑426kb ↓37 tok" })
	s.phaseMu.Lock()
	s.pp, s.tg = 812.4, 51.2
	s.phaseMu.Unlock()
	shows("llm[0] ↑426kb ↓37 tok · 812 pp/s · 51 tg/s") // picked up by the ticker
	stop()
	a.setStatus(context.Background(), s.ID, "")

	a.sendPhase(context.Background(), s.ID, 1, true)
	if !h.waitFor(func() bool { s.phaseMu.Lock(); defer s.phaseMu.Unlock(); return !s.phaseTicking }) {
		t.Error("the ticker outlived the phase")
	}
	if c, meta := inProgress(); c != "" || meta != nil {
		t.Errorf("after the phase: %q %v", c, meta)
	}
}

// The Done line reads as the turn went: ◷ its time, ⚙ the part a tool took, ↑ and ↓ the tokens,
// ≡ the model's replies, and ⌨ only when the user typed something: a typed prompt counts, a round
// a /spec loop starts does not.
func TestDoneLineShowsTimeToolsCallsAndInputs(t *testing.T) {
	plan := sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"do it"}]}`)
	rig := newSpecLoopRig(t, map[string]string{
		"spec/01.md":              "# 01 Things\n\n### F0.1 Do it\n\nS1 do the thing.\n",
		"app/src/lib.rs":          "// the program\n",
		".codehalter/DOCUMENT.md": "", // no document phase: the replies below are the whole turn
	}, func(string) bool { return true },
		plan, sseToolCall("s1", "slow_tool", `{}`), sseToolCall("r1", respondToolName, `{"message":"did it"}`),
		plan, sseToolCall("r2", respondToolName, `{"message":"did it again"}`))
	rig.h.agent.tools.add(Tool{Def: map[string]any{"type": "function", "function": map[string]any{"name": "slow_tool", "parameters": map[string]any{"type": "object"}}},
		Execute: func(ctx context.Context, a *agent, sid string, rawArgs string) (string, bool) {
			time.Sleep(1100 * time.Millisecond) // long enough to show as a second of tool time
			return "done", false
		}})
	done := func(said string) string {
		t.Helper()
		i := strings.LastIndex(said, "✅ Done")
		if i < 0 {
			t.Fatalf("no Done line:\n%s", said)
		}
		line, _, _ := strings.Cut(said[i:], "\n")
		return line
	}

	if _, err := rig.h.agent.Prompt(t.Context(), PromptRequest{SessionId: rig.h.sess.ID, Content: []ContentBlock{{Type: "text", Text: "do the thing"}}}); err != nil {
		t.Fatal(err)
	}
	typed := done(rig.said(t))
	for _, want := range []string{"✅ Done · ◷ ", " · ⚙ 1.", " · ↓ ", " · ≡ 3", " · ⌨ 1"} {
		if !strings.Contains(typed, want) {
			t.Errorf("typed turn: %q lacks %q", typed, want)
		}
	}

	if err := rig.h.agent.runPromptTurn(t.Context(), rig.h.sess, "a round the loop wrote"); err != nil {
		t.Fatal(err)
	}
	round := done(rig.said(t))
	if strings.Contains(round, "⌨") || strings.Contains(round, "⚙") || !strings.Contains(round, " · ≡ 2") {
		t.Errorf("a turn nobody typed and no tool ran: %q, want ≡ 2 and neither ⌨ nor ⚙", round)
	}
}

// Different failures run into the budget, and a turn that changed nothing gets no documenter.
// Running out of calls is the same sentence for every step, so it is not "the same
// failure": three steps that ran long still get a fourth attempt. Seen live: the third
// had round-trip passing when the turn gave up.
func TestOrchestrateOutOfCallsIsNotTheSameFailure(t *testing.T) {
	plan := sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"change a.rs"}]}`)
	var resp []string
	for round := range maxSameFailure {
		resp = append(resp, plan)
		for i := range maxToolLoopIterations {
			resp = append(resp, sseToolCall(fmt.Sprintf("c%d_%d", round, i), "run_command", fmt.Sprintf(`{"command":"cargo build --bin b%d_%d"}`, round, i)))
		}
	}
	resp = append(resp, plan, sseToolCall("ok", respondToolName, `{"message":"done"}`))
	a, s, mock := planPhaseAgent(t, resp...)
	a.tools.add(fakeTool("run_command", func(args string) (string, bool) { return "exit 0\n\nbuilt " + args, false }))
	s.AddUser("change a.rs")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got, want := mock.callCount(), len(resp); got != want {
		t.Errorf("%d model calls, want %d: out of calls %d times must not end the turn", got, want, maxSameFailure)
	}
}

func TestOrchestrateReplanBudget(t *testing.T) {
	plan := sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"change a.rs"}]}`)
	var resp []string
	for _, words := range []string{"alpha bravo", "charlie delta", "echo foxtrot", "golf hotel", "india juliet"} {
		resp = append(resp, plan, sseToolCall("e", respondToolName, `{"message":"`+words+`","failed":true}`))
	}
	a, s, mock := planPhaseAgent(t, resp...)
	s.AddUser("change a.rs")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 2*maxReplans {
		t.Errorf("%d model calls, want %d", got, 2*maxReplans)
	}
}

func TestDocumenterRunsOnlyAfterAChange(t *testing.T) {
	for _, wrote := range []bool{false, true} {
		resp := []string{sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"x"}]}`)}
		if wrote {
			resp = append(resp, sseToolCall("w", "write_file", `{"path":"a.txt","content":"x"}`))
		}
		resp = append(resp, sseToolCall("r", respondToolName, `{"message":"done"}`))
		want := len(resp)
		if wrote { // the completion check, then the documenter
			want += 2
			resp = append(resp, sseToolCall("c", submitPlanToolName, `{"answer":"done"}`), sseText("No documentation change needed."))
		}
		a, s, mock := planPhaseAgent(t, resp...)
		s.AddUser("x")
		if wrote {
			a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
		}
		if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
			t.Fatal(err)
		}
		if got := mock.callCount(); got != want {
			t.Errorf("wrote %v: %d model calls, want %d", wrote, got, want)
		}
	}
}

// After a long failed attempt, the replan sees it, and the next executor does not:
// it gets a note in its place, and the original stays in an archive.
func TestOrchestrateFoldsALongFailedAttempt(t *testing.T) {
	defer func(n int) { foldFailedMinCalls = n }(foldFailedMinCalls)
	foldFailedMinCalls = 2
	plan := sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"change a.rs"}]}`)
	a, s, mock := planPhaseAgent(t,
		plan,
		sseToolCall("x1", "probe", `{"n":1}`), sseToolCall("x2", "probe", `{"n":2}`),
		sseToolCall("f", respondToolName, `{"message":"toggled the flag back and forth","failed":true}`),
		plan,
		sseToolCall("ok", respondToolName, `{"message":"done"}`))
	a.tools.add(fakeTool("probe", func(args string) (string, bool) { return "probe output " + args, false }))
	s.AddUser("change a.rs")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 6 {
		t.Fatalf("%d model calls, want 6", got)
	}
	wire := func(i int) string { b, _ := json.Marshal(mock.request(i)["messages"]); return string(b) }
	if replan := wire(4); !strings.Contains(replan, `probe output {\"n\":2}`) {
		t.Errorf("the replan did not see the failed attempt:\n%s", replan)
	}
	exec := wire(5)
	if strings.Contains(exec, "probe output") || !strings.Contains(exec, "This attempt made 3 tool calls and failed") {
		t.Errorf("the next executor still sees the failed attempt, or lacks the note:\n%s", exec)
	}
	if archives, _ := filepath.Glob(filepath.Join(s.Cwd, sessionDir, "session_archive_*")); len(archives) == 0 {
		if archives, _ = filepath.Glob(filepath.Join(s.Cwd, sessionDir, "*archive*")); len(archives) == 0 {
			t.Errorf("no archive of the folded history")
		}
	}
}

// A long step that passed leaves its result for the next step, not its transcript. Only
// the tail goes: every byte before the step stays as it was sent, so the prefix cache holds.
func TestOrchestrateFoldsALongFinishedStep(t *testing.T) {
	defer func(n int) { foldFailedMinCalls = n }(foldFailedMinCalls)
	foldFailedMinCalls = 2
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"clear":true,"check":"none","subtasks":[{"description":"write the coder"},{"description":"tune it"}]}`),
		sseToolCall("x1", "probe", `{"n":1}`), sseToolCall("x2", "probe", `{"n":2}`),
		sseToolCall("r1", respondToolName, `{"message":"coder written, round trip passes"}`),
		sseToolCall("r2", respondToolName, `{"message":"tuned"}`))
	a.tools.add(fakeTool("probe", func(args string) (string, bool) { return "probe output " + args, false }))
	s.AddUser("write and tune the coder")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 5 {
		t.Fatalf("%d model calls, want 5", got)
	}
	wire := func(i int) []any { return mock.request(i)["messages"].([]any) }
	text := func(m any) string { b, _ := json.Marshal(m); return string(b) }
	first, next := wire(1), wire(4)
	if got := text(next); strings.Contains(got, "probe output") || !strings.Contains(got, "it took 3 tool calls") || !strings.Contains(got, "coder written, round trip passes") {
		t.Errorf("the next step still sees the transcript, or lacks the result:\n%s", got)
	}
	if len(next) < len(first) {
		t.Fatalf("the next step's context has %d messages, the first step started with %d", len(next), len(first))
	}
	for i := range first {
		if text(first[i]) != text(next[i]) {
			t.Errorf("message %d changed, so the cached prefix is lost from there:\n was %s\n now %s", i, text(first[i]), text(next[i]))
		}
	}
}

// A step whose transcript has grown long continues from notes the model writes itself.
// The request for the notes is the step's own prompt plus one message, and what follows
// keeps every byte before the step: a caching server reads only what is new.
func TestLongStepContinuesFromItsOwnNotes(t *testing.T) {
	const notes = "Goal: write the coder. Failed: order-3 hashing. Next: run the round trip."
	t.Run("through respond", func(t *testing.T) { longStepContinues(t, sseToolCall("n", respondToolName, `{"message":"`+notes+`"}`)) })
	t.Run("as text", func(t *testing.T) { longStepContinues(t, sseText(notes)) })
}

func longStepContinues(t *testing.T, notes string) {
	defer func(n int) { checkpointTokens = n }(checkpointTokens)
	checkpointTokens = 0
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"write the coder"}]}`),
		sseToolCallUsing("x1", "probe", `{"n":1}`, 10),
		notes,
		sseToolCall("r", respondToolName, `{"message":"coder written"}`))
	a.tools.add(fakeTool("probe", func(args string) (string, bool) { return "probe output " + args, false }))
	s.AddUser("write the coder")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 4 {
		t.Fatalf("%d model calls, want 4", got)
	}
	wire := func(i int) []any { return mock.request(i)["messages"].([]any) }
	text := func(m any) string { b, _ := json.Marshal(m); return string(b) }
	step, ask, next := wire(1), wire(2), wire(3)
	samePrefix := func(name string, got []any) {
		t.Helper()
		if len(got) <= len(step) {
			t.Fatalf("%s has %d messages, the step started with %d", name, len(got), len(step))
		}
		for i := range step {
			if text(step[i]) != text(got[i]) {
				t.Errorf("%s: message %d changed, so the cached prefix is lost from there:\n was %s\n now %s", name, i, text(step[i]), text(got[i]))
			}
		}
	}
	samePrefix("the request for notes", ask)
	if got := text(ask); !strings.Contains(got, "probe output") || !strings.Contains(got, "replaced by your notes") {
		t.Errorf("the request for notes lacks the transcript or the question:\n%s", got)
	}
	if !reflect.DeepEqual(mock.request(1)["tools"], mock.request(2)["tools"]) {
		t.Error("the request for notes sent other tools: the prompt starts with them, so nothing of it is cached")
	}
	samePrefix("the call after the notes", next)
	if got := text(next); strings.Contains(got, "probe output") || !strings.Contains(got, "Failed: order-3 hashing") {
		t.Errorf("the step did not continue from its notes alone:\n%s", got)
	}
}

// "Done" used to follow the last passed subtask, whatever the request: a plan that arrived
// with one of its five subtasks ended a turn on "Next step (not yet done)". The planner is
// now asked first, and what it names as missing runs.
func TestCompletionCheckRunsWhatIsMissing(t *testing.T) {
	write := func(id string) string {
		return sseToolCall(id, "write_file", `{"path":"a.txt","content":"x"}`)
	}
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"subtasks":[{"description":"baseline"}]}`),
		write("w1"), sseToolCall("r1", respondToolName, `{"message":"Baseline done. Next step (not yet done): the codec."}`),
		sseToolCall("c1", submitPlanToolName, `{"subtasks":[{"description":"the codec"}],"request_quote":"build the codec"}`),
		write("w2"), sseToolCall("r2", respondToolName, `{"message":"codec done"}`),
		sseToolCall("c2", submitPlanToolName, `{"answer":"done"}`),
		sseText("No documentation change needed."))
	a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
	s.AddUser("build the codec")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 8 {
		t.Errorf("%d model calls, want 8", got)
	}
	check := fmt.Sprint(mock.request(3)["messages"])
	if !strings.Contains(check, completionCheckMark) || !strings.Contains(check, "Next step (not yet done)") {
		t.Errorf("the check does not carry its question and the executor's report")
	}
	// "done" is not an answer to check: no answer-check round trip followed it.
	if last := fmt.Sprint(mock.request(7)["messages"]); strings.Contains(last, "so nothing will run and the turn ends now") {
		t.Errorf("the completion check's answer went through the answer check")
	}
}

func TestSaysDone(t *testing.T) {
	for answer, want := range map[string]bool{
		"done": true, "Done.": true, "\"done\"": true, "done: all parts work": true,
		"done\n\nI tried an empty file as well.": true,
		"":                                       false, "donee": false, "not done": false, "Let me look first": false,
	} {
		if got := saysDone(answer); got != want {
			t.Errorf("saysDone(%q) = %v, want %v", answer, got, want)
		}
	}
}

// No count ends the asking. What ends it: the planner names the work an earlier check
// already named, names work with no words of the request behind it, or the last round
// of remaining work changed no file.
func TestCompletionCheckEndsOnRepeatsPolishAndIdleRounds(t *testing.T) {
	first := sseToolCall("p", submitPlanToolName, `{"subtasks":[{"description":"write the baseline copy program"}]}`)
	write := sseToolCall("w", "write_file", `{"path":"a.txt","content":"x"}`)
	ok := sseToolCall("r", respondToolName, `{"message":"ok"}`)
	doc := sseText("No documentation change needed.")
	more := func(desc, quote string) string {
		args, _ := json.Marshal(map[string]any{"subtasks": []map[string]string{{"description": desc}}, "request_quote": quote})
		return sseToolCall("c", submitPlanToolName, string(args))
	}
	const request = "Build a compressor that compresses as well as possible."
	cases := []struct {
		name  string
		resps []string
		said  string
	}{
		{"different work each round goes on, the same work again ends it", []string{first, write, ok,
			more("add an order-2 context model to src/cm.c", "as well as possible"), write, ok,
			more("add a match model for long repeats in src/match.c", "as well as possible"), write, ok,
			more("add a match model for long repeats in src/match.c", "as well as possible"), doc},
			"the same remaining work"},
		{"the same goal with new numbers is not the same work", []string{first, write, ok,
			more("improve the encoder in src/enc.c beyond the current 797238 bytes", "as well as possible"), write, ok,
			more("improve the encoder in src/enc.c beyond the current 679914 bytes", "as well as possible"), write, ok,
			sseToolCall("d", submitPlanToolName, `{"answer":"done"}`), doc},
			""},
		{"a quote that is not in the request gets one corrective, then the work is not run", []string{first, write, ok,
			more("add a README and tidy the Makefile", "document the project"),
			more("add a README and tidy the Makefile", "keep it tidy"), doc},
			"no words of the request"},
		{"a corrected quote runs the work", []string{first, write, ok,
			more("add an order-2 context model", "compress better"),
			more("add an order-2 context model", "compresses as well as possible"), write, ok,
			sseToolCall("d", submitPlanToolName, `{"answer":"done"}`), doc},
			""},
		{"one round that changed no file goes on, two in a row end it", []string{first, write, ok,
			more("measure against gzip and xz", "as well as possible"), ok,
			more("try a four-byte hash in a scratch copy", "as well as possible"), ok, doc},
			"changed no file"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a, s, mock := planPhaseAgent(t, c.resps...)
			a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
			s.AddUser(request)
			if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
				t.Fatal(err)
			}
			if got := mock.callCount(); got != len(c.resps) {
				t.Errorf("%d model calls, want %d", got, len(c.resps))
			}
			log, _ := os.ReadFile(sessionPath(s.Cwd, s.ID, "log"))
			if c.said != "" && !strings.Contains(string(log), c.said) {
				t.Errorf("the turn did not say why it ended (%q)", c.said)
			}
			if check := fmt.Sprint(mock.request(3)["messages"]); !strings.Contains(check, "<request>\n"+request) {
				t.Errorf("the check does not quote the request")
			}
		})
	}
}

// A turn of many small rounds stays small: the request is quoted once, and in a large
// context a finished step leaves its result, however short it was.
func TestManyRoundsDoNotGrowTheContext(t *testing.T) {
	defer func(n int) { checkpointTokens = n }(checkpointTokens)
	checkpointTokens = 0
	round := func(desc string) []string {
		args, _ := json.Marshal(map[string]any{"subtasks": []map[string]string{{"description": desc}}, "request_quote": "as small as possible"})
		return []string{sseToolCall("p", submitPlanToolName, string(args)), sseToolCall("w", "write_file", `{"path":"a.txt","content":"x"}`),
			sseToolCall("r", respondToolName, `{"message":"result of `+desc+`"}`)}
	}
	resps := slices.Concat(round("alpha"), round("beta"), round("gamma"),
		[]string{sseToolCall("d", submitPlanToolName, `{"answer":"done"}`), sseText("No documentation change needed.")})
	a, s, mock := planPhaseAgent(t, resps...)
	a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
	s.AddUser("Make it as small as possible.")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != len(resps) {
		t.Fatalf("%d model calls, want %d", got, len(resps))
	}
	last := fmt.Sprint(mock.request(9)["messages"])
	if n := strings.Count(last, "<request>\nMake it"); n != 1 {
		t.Errorf("the request is quoted %d times, want once", n)
	}
	for _, want := range []string{"result of alpha", "result of beta", "result of gamma", "every subtask of this round passed"} {
		if !strings.Contains(last, want) {
			t.Errorf("the last check lacks %q", want)
		}
	}
	if strings.Contains(last, "file written successfully") {
		t.Errorf("a finished step's transcript is still in the context")
	}
}

// A step that ends by revising the plan is finished too: what it said and the new plan
// stay, its transcript goes.
func TestARevisedPlanFoldsItsStep(t *testing.T) {
	defer func(n int) { checkpointTokens = n }(checkpointTokens)
	checkpointTokens = 0
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"check":"none","subtasks":[{"description":"try a delta filter"}]}`),
		sseToolCall("x", "probe", `{"n":1}`),
		sseToolCall("u", submitPlanToolName, `{"subtasks":[{"description":"store the delta distance in the header"}]}`),
		sseToolCall("r", respondToolName, `{"message":"stored"}`))
	a.tools.add(fakeTool("probe", func(args string) (string, bool) { return "probe output " + args, false }))
	s.AddUser("try a delta filter")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 4 {
		t.Fatalf("%d model calls, want 4", got)
	}
	next := fmt.Sprint(mock.request(3)["messages"])
	if strings.Contains(next, "probe output") || !strings.Contains(next, "The plan from here on: ") || !strings.Contains(next, "store the delta distance in the header") {
		t.Errorf("the next step still sees the transcript, or lacks the plan:\n%s", next)
	}
}

// Failures of an earlier round are solved history: each round of remaining work gets
// the full replan allowance.
func TestCompletionCheckRoundGetsItsOwnReplans(t *testing.T) {
	write := sseToolCall("w", "write_file", `{"path":"a.txt","content":"x"}`)
	ok := sseToolCall("r", respondToolName, `{"message":"ok"}`)
	fail := func(why string) string {
		args, _ := json.Marshal(map[string]any{"message": why, "failed": true})
		return sseToolCall("f", respondToolName, string(args))
	}
	plan := func(desc string) string {
		args, _ := json.Marshal(map[string]any{"subtasks": []map[string]string{{"description": desc}}, "request_quote": "as well as possible"})
		return sseToolCall("p", submitPlanToolName, string(args))
	}
	resps := []string{plan("write the baseline")}
	// Round one: maxReplans-1 different failures, then it passes.
	for i := 0; i < maxReplans-1; i++ {
		why := []string{"undefined reference to crc32 while linking", "the header stdint.h was not found by gcc",
			"round trip differs on the empty input file", "timeout after sixty seconds on big.bin", "permission denied writing /app/compress"}[i%5]
		resps = append(resps, fail(why), plan(fmt.Sprintf("baseline attempt %d", i)))
	}
	resps = append(resps, write, ok, plan("add a context model"))
	// Round two fails once more: with a turn-wide count this would be one too many.
	resps = append(resps, fail("segfault in the mixer"), plan("fix the mixer"), write, ok,
		sseToolCall("d", submitPlanToolName, `{"answer":"done"}`), sseText("No documentation change needed."))
	a, s, mock := planPhaseAgent(t, resps...)
	a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
	s.AddUser("Build a compressor that compresses as well as possible.")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != len(resps) {
		t.Errorf("%d model calls, want %d: the second round was cut short", got, len(resps))
	}
}

// A note in `answer` is not a verdict: the planner wrote "Let me inspect the directory
// first" there, with the work plainly unfinished, and the turn ended as done.
func TestCompletionCheckAsksAgainForAVerdict(t *testing.T) {
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"subtasks":[{"description":"write the baseline"}]}`),
		sseToolCall("w", "write_file", `{"path":"a.txt","content":"x"}`), sseToolCall("r", respondToolName, `{"message":"baseline only"}`),
		sseToolCall("c1", submitPlanToolName, `{"answer":"Let me inspect the current directory state before planning."}`),
		sseToolCall("c2", submitPlanToolName, `{"subtasks":[{"description":"build the codec"}],"request_quote":"as well as possible"}`),
		sseToolCall("w", "write_file", `{"path":"a.txt","content":"y"}`), sseToolCall("r", respondToolName, `{"message":"codec built"}`),
		sseToolCall("c3", submitPlanToolName, `{"answer":"Done."}`),
		sseText("No documentation change needed."))
	a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
	s.AddUser("Build a compressor that compresses as well as possible.")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != 9 {
		t.Errorf("%d model calls, want 9", got)
	}
}

func TestQuoteInRequest(t *testing.T) {
	const request = "Build a lossless compressor that compresses as well as\npossible. Provide two executables."
	for quote, want := range map[string]bool{
		"compresses as well as possible":        true,
		"\"Compresses  as well\nas possible.\"": true,
		"as well as possible":                   true,
		"compress as good as possible":          false,
		"possible":                              false, // fewer than three words prove nothing
		"":                                      false,
		"document the project":                  false,
	} {
		if got := quoteInRequest(request, quote); got != want {
			t.Errorf("quoteInRequest(%q) = %v, want %v", quote, got, want)
		}
	}
	if !quoteInRequest("fix it", "fix it") {
		t.Error("a request shorter than three words cannot be quoted at all")
	}
}

// The plan names a check, and codehalter runs it itself: a step that says done while it
// fails is sent back with the output, a state that passes is saved, and a run that ends
// with the check failing gets the saved state back.
func TestPlanCheckDecidesDoneAndRestoresTheLastPassingState(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not installed")
	}
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"clear":true,"check":"grep -q good out.txt","subtasks":[{"description":"write out.txt"}]}`),
		sseToolCall("r1", respondToolName, `{"message":"written"}`),
		sseToolCall("x1", "fix", `{}`),
		sseToolCall("r2", respondToolName, `{"message":"written, check passes"}`),
		sseToolCall("c", submitPlanToolName, `{"answer":"done"}`),
		sseText("nothing to document"))
	a.unattended = true
	out := filepath.Join(s.Cwd, "out.txt")
	if err := os.WriteFile(out, []byte("bad\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a.tools.add(fakeTool("fix", func(string) (string, bool) {
		return "fixed", os.WriteFile(out, []byte("good\n"), 0o644) != nil
	}))
	s.AddUser("write out.txt")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got < 4 {
		t.Fatalf("%d model calls, want at least 4: the first done was not sent back", got)
	}
	b, _ := json.Marshal(mock.request(2)["messages"])
	if got := string(b); !strings.Contains(got, "it FAILS") || !strings.Contains(got, "grep -q good out.txt") {
		t.Errorf("the executor was not told that the check fails:\n%s", got)
	}
	if s.check.passes != 1 || s.check.goodCommit == "" {
		t.Fatalf("the passing state was not saved: %+v", s.check)
	}

	// Later work breaks it and the run ends: the passing state comes back, the broken one is kept.
	if err := os.WriteFile(out, []byte("broken\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a.settleCheck(s.ID, true)
	if body, _ := os.ReadFile(out); string(body) != "good\n" {
		t.Errorf("out.txt is %q after the run ended with the check failing, want the passing state", body)
	}
	if kept, err := snapGit(s.Cwd, "show", "unfinished:out.txt"); err != nil || kept != "broken" {
		t.Errorf("the unfinished file was not kept: %q, %v", kept, err)
	}
}

// With a check to decide it, a closing text ends the step as `respond` does: a pass is done, a
// failure goes back with its output. The same files again after that end the step, since the
// failure can be older than the change.
func TestClosingTextIsJudgedByThePlanCheck(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not installed")
	}
	for name, c := range map[string]struct {
		content string
		replies []string
		calls   int
	}{
		"passes":               {"good\n", []string{sseText("written")}, 2},
		"fails, then the same": {"bad\n", []string{sseText("written"), sseText("that failure is older")}, 3},
	} {
		t.Run(name, func(t *testing.T) {
			replies := append([]string{sseToolCall("p", submitPlanToolName, `{"clear":true,"check":"grep -q good out.txt","subtasks":[{"description":"write out.txt"}]}`)}, c.replies...)
			// No edit in the turn, so neither the completion check nor the documentation runs.
			a, s, mock := planPhaseAgent(t, append(replies,
				sseToolCall("c", submitPlanToolName, `{"answer":"done"}`),
				sseText("nothing to document"))...)
			if err := os.WriteFile(filepath.Join(s.Cwd, "out.txt"), []byte(c.content), 0o644); err != nil {
				t.Fatal(err)
			}
			s.AddUser("write out.txt")
			if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
				t.Fatal(err)
			}
			if got := mock.callCount(); got != c.calls {
				t.Errorf("%d model calls, want %d", got, c.calls)
			}
			b, _ := json.Marshal(s.Messages)
			if strings.Contains(string(b), "ended without a tool call") {
				t.Error("asked for a tool call although the check decides")
			}
			if got := strings.Contains(string(b), "it FAILS"); got != (c.content == "bad\n") {
				t.Errorf("sent back: %v", got)
			}
		})
	}
}

// The first step gets the request itself: an answer or a small change needs no plan, and work of
// several parts is planned by its submit_plan.
func TestOrchestrateDecidesTheSizeFirst(t *testing.T) {
	step := func(s *Session) (out []string) {
		for _, m := range s.Messages {
			if m.Role == "user" && (strings.HasPrefix(m.Content, "EXECUTION phase") || strings.HasPrefix(m.Content, "User chose")) {
				out = append(out, firstLine(m.Content))
			}
		}
		return out
	}
	first := "EXECUTION phase: the request above. Decide first how big it is."
	for _, tc := range []struct {
		name    string
		replies []string
		steps   []string
		text    string
	}{
		{"a question is answered in one call", []string{sseToolCall("r", respondToolName, `{"message":"It is 42."}`)}, []string{first}, "It is 42."},
		{"also when the answer comes as plain text", []string{sseText("It is 42.")}, []string{first}, "It is 42."},
		{"a text that only announces is asked to go on", []string{sseText("Let me look:"), sseToolCall("r", respondToolName, `{"message":"It is 42."}`)}, []string{first}, "It is 42."},
		{"also when the answer comes as a plan without work", []string{sseToolCall("p", submitPlanToolName, `{"answer":"It is 42."}`)}, []string{first}, "It is 42."},
		{"a question back to the user", []string{sseToolCall("p", submitPlanToolName, `{"question":"Which one?"}`)}, []string{first}, "Which one?"},
		{"with choices it is a card, and the step goes on with the answer", []string{sseToolCall("p", submitPlanToolName, `{"question":"Which one?","choices":["a","b"]}`),
			sseToolCall("r", respondToolName, `{"message":"a it is"}`)}, []string{first, "User chose: a"}, "a it is"},
		{"unattended, the choices end the turn as text", []string{sseToolCall("p", submitPlanToolName, `{"question":"Which one?","choices":["a","b"]}`)}, []string{first}, "Which one?\n- a\n- b"},
		{"several parts are planned, then done one by one", []string{
			sseToolCall("p", submitPlanToolName, `{"check":"true","subtasks":[{"description":"part one"},{"description":"part two"}]}`),
			sseToolCall("r1", respondToolName, `{"message":"one"}`), sseToolCall("r2", respondToolName, `{"message":"two"}`)},
			[]string{first, "EXECUTION phase: Task 1/2", "EXECUTION phase: Task 2/2"}, "two"},
		{"a part that ends as a plan without work is done, not failed", []string{
			sseToolCall("p", submitPlanToolName, `{"check":"true","subtasks":[{"description":"part one"},{"description":"part two"}]}`),
			sseToolCall("r1", submitPlanToolName, `{"answer":"done","request_quote":"what is it"}`), sseToolCall("r2", respondToolName, `{"message":"two"}`)},
			[]string{first, "EXECUTION phase: Task 1/2", "EXECUTION phase: Task 2/2"}, "two"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, s, mock := planPhaseAgent(t, tc.replies...)
			answerFirstOption(t, a)
			a.unattended = strings.HasPrefix(tc.name, "unattended")
			s.AddUser("what is it")
			res, err := a.orchestrate(context.Background(), s.ID)
			if err != nil {
				t.Fatal(err)
			}
			if res.Text != tc.text || mock.callCount() != len(tc.replies) {
				t.Errorf("text %q after %d calls, want %q after %d", res.Text, mock.callCount(), tc.text, len(tc.replies))
			}
			if got := step(s); !slices.Equal(got, tc.steps) {
				t.Errorf("steps %q, want %q", got, tc.steps)
			}
		})
	}
}

// A check that never passed may need the steps still to come, so only the last step is held to
// it; once it has passed, an earlier step that breaks it is sent back too.
func TestPlanCheckWaitsForLaterSteps(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not installed")
	}
	const plan = `{"clear":true,"check":"grep -q good out.txt","subtasks":[{"description":"step one"},{"description":"step two"}]}`
	for _, tc := range []struct {
		name  string
		first string // what step one leaves in out.txt before it says done
		sent  int    // refusals
	}{
		{"never passed: step one goes through, step two is held to it", "", 1},
		{"passed, then broken in step one: sent back there", "good", 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var replies []string
			replies = append(replies, sseToolCall("p", submitPlanToolName, plan))
			if tc.first != "" {
				replies = append(replies, sseToolCall("b", "breakit", `{}`), sseToolCall("r0", respondToolName, `{"message":"one"}`))
			}
			replies = append(replies,
				sseToolCall("r1", respondToolName, `{"message":"one"}`), sseToolCall("r2", respondToolName, `{"message":"two"}`),
				sseToolCall("r3", respondToolName, `{"message":"two, still failing"}`), sseToolCall("c", submitPlanToolName, `{"answer":"done"}`),
				sseText("nothing to document"))
			a, s, _ := planPhaseAgent(t, replies...)
			out := filepath.Join(s.Cwd, "out.txt")
			if err := os.WriteFile(out, []byte("good\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			if tc.first == "" {
				if err := os.WriteFile(out, []byte("bad\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			} else {
				s.setCheck("grep -q good out.txt")
				if _, passed, _ := a.runPlanCheck(context.Background(), s, "test"); !passed {
					t.Fatal("the check should pass at first")
				}
			}
			a.tools.add(fakeTool("breakit", func(string) (string, bool) {
				return "broken", os.WriteFile(out, []byte("bad\n"), 0o644) != nil
			}))
			s.AddUser("write out.txt")
			if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
				t.Fatal(err)
			}
			sent := 0
			for _, m := range s.Messages {
				if m.Role == "user" && strings.Contains(m.Content, "it FAILS") {
					sent++
				}
			}
			if sent != tc.sent {
				t.Errorf("%d refusals, want %d", sent, tc.sent)
			}
		})
	}
}

func TestRequestNamingTheEditedFileNeedsNoDocumentation(t *testing.T) {
	uses := []ToolUse{
		{Name: "edit_file", Input: `{"path":"src/net.py"}`, Output: "file written successfully"},
		{Name: "edit_file", Input: `{"path":"src/other.py"}`, Output: "old_text not found"},
	}
	for request, want := range map[string]bool{
		"Set TIMEOUT in src/net.py to 30":   true,
		"net.py: set TIMEOUT to 30.":        true,
		"Set the timeout to 30":             false,
		"Set TIMEOUT in src/other.py to 30": false, // that edit did not happen
		"Set TIMEOUT in subnet.py to 30":    false,
	} {
		if got := namesEditedFile(request, uses); got != want {
			t.Errorf("namesEditedFile(%q) = %v, want %v", request, got, want)
		}
	}
	for request, calls := range map[string]int{"write out.txt": 4, "write the greeting": 5} {
		a, s, mock := planPhaseAgent(t,
			sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"write out.txt"}]}`),
			sseToolCall("w", "write_file", `{"path":"out.txt","content":"hello"}`),
			sseToolCall("r", respondToolName, `{"message":"written"}`),
			sseToolCall("c", submitPlanToolName, `{"answer":"done"}`),
			sseText("No documentation change needed."))
		a.tools.add(fakeTool("write_file", func(string) (string, bool) { return "file written successfully", false }))
		s.AddUser(request)
		if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
			t.Fatal(err)
		}
		if got := mock.callCount(); got != calls {
			t.Errorf("%q: %d model calls, want %d", request, got, calls)
		}
	}
}

func TestPlanCheckIsNotRunAgainOnUnchangedFiles(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not installed")
	}
	a, s, _ := planPhaseAgent(t)
	count := filepath.Join(t.TempDir(), "count") // outside the project: not part of its state
	s.setCheck("echo run >> " + count)
	runs := func() int {
		b, _ := os.ReadFile(count)
		return strings.Count(string(b), "run")
	}
	for i := range 2 {
		if ran, passed, _ := a.runPlanCheck(context.Background(), s, "step says done"); !ran || !passed {
			t.Fatalf("call %d: ran=%v passed=%v, want a pass", i, ran, passed)
		}
	}
	if got := runs(); got != 1 || s.check.passes != 1 {
		t.Fatalf("the check ran %d times with %d states for unchanged files, want 1 and 1", got, s.check.passes)
	}
	if err := os.WriteFile(filepath.Join(s.Cwd, "new.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	a.runPlanCheck(context.Background(), s, "step says done")
	if got := runs(); got != 2 || s.check.passes != 2 {
		t.Fatalf("after a file changed the check ran %d times with %d states, want 2 and 2", got, s.check.passes)
	}
}
