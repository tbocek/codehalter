package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestThrottledStream(t *testing.T) {
	var emits []string
	sink, flush := throttledStream(func(chunk string) { emits = append(emits, chunk) })

	sink("a") // first token: lastSent is zero, so it emits right away
	if len(emits) != 1 || emits[0] != "a" {
		t.Fatalf("first token should emit immediately: %v", emits)
	}
	sink("b") // within the interval → batched, not emitted
	sink("c")
	if len(emits) != 1 {
		t.Errorf("tokens within the interval should batch, got %v", emits)
	}
	flush() // emit the tail
	if len(emits) != 2 || emits[1] != "bc" {
		t.Errorf("flush should emit the batched tail: %v", emits)
	}
	flush() // nothing buffered → no emit
	if len(emits) != 2 {
		t.Errorf("empty flush should not emit: %v", emits)
	}
}

// fakeTool is a test tool with an object schema; run answers each call.
func fakeTool(name string, run func(args string) (string, bool)) Tool {
	return Tool{Def: map[string]any{"type": "function", "function": map[string]any{
		"name": name, "description": "test tool", "parameters": map[string]any{"type": "object"}}},
		Execute: func(ctx context.Context, a *agent, sid string, args string) (string, bool) { return run(args) }}
}

// The contract between PLAN.md and runExecutePhase, including the shapes planners
// send: subtasks serialised into a string, with a stray brace after it.
func TestPlanResultUnmarshalJSON(t *testing.T) {
	want := []subtask{{Description: "do x", Verify: []string{"just test"}}}
	for _, tc := range []struct {
		name, raw  string
		subtasks   []subtask
		reportOnly bool
		wantErr    bool
	}{
		{"array", `{"clear":true,"subtasks":[{"description":"do x","verify":["just test"]}]}`, want, false, false},
		{"no verify", `{"clear":true,"subtasks":[{"description":"do x"}]}`, []subtask{{Description: "do x"}}, false, false},
		{"stringified", `{"clear":true,"subtasks":"[{\"description\":\"do x\",\"verify\":[\"just test\"]}]"}`, want, false, false},
		{"stringified with a stray brace", `{"clear":true,"subtasks":"[{\"description\":\"do x\",\"verify\":[\"just test\"]}]}"}`, want, false, false},
		{"stringified without its closing bracket", `{"clear":true,"subtasks":"[{\"description\":\"do x\",\"verify\":[\"just test\"]}"}`, want, false, false},
		{"report only, no subtasks", `{"clear":true,"report_only":true}`, nil, true, false},
		{"a string that is not an array", `{"clear":true,"subtasks":"do x"}`, nil, false, true},
	} {
		var p planResult
		err := json.Unmarshal([]byte(tc.raw), &p)
		if (err != nil) != tc.wantErr {
			t.Errorf("%s: err = %v, want error %v", tc.name, err, tc.wantErr)
			continue
		}
		if tc.wantErr {
			continue
		}
		if !reflect.DeepEqual(p.Subtasks, tc.subtasks) {
			t.Errorf("%s: got %+v, want subtasks %+v", tc.name, p, tc.subtasks)
		}
	}
}

// A cap hit retries with a be-concise nudge; the discarded partial never reaches the result.
func TestCapHitLadder(t *testing.T) {
	mock := newMockLLM(t,
		sseTruncatedContent("way too long", 1000, defaultMaxTokens),
		sseText("done"),
	)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.mainSlotTokens.Store(85248) // ample n_ctx room: these are cap hits, not the ceiling

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0)
	if err != nil {
		t.Fatalf("ladder should recover: %v", err)
	}
	if got := mock.callCount(); got != 2 {
		t.Fatalf("callCount = %d, want 2 (cap, nudged success)", got)
	}
	if res.Text != "done" {
		t.Errorf("res.Text = %q, want the successful reply only (partials discarded)", res.Text)
	}

	req2 := mock.request(1)
	msgs, _ := req2["messages"].([]any)
	if len(msgs) == 0 {
		t.Fatalf("second request has no messages")
	}
	last, _ := msgs[len(msgs)-1].(map[string]any)
	if last["role"] != "user" || !strings.Contains(fmt.Sprint(last["content"]), "output limit") {
		t.Errorf("second request should end with the be-concise nudge, got: %v", last)
	}
	if mt, ok := req2["max_tokens"].(float64); !ok || int(mt) != defaultMaxTokens {
		t.Errorf("second request max_tokens = %v, want unchanged %d", req2["max_tokens"], defaultMaxTokens)
	}
}

// A reply that needs more than the cap (a large file) survives the nudge; one
// retry on a doubled cap gets it through.
func TestCapHitLadderDoubles(t *testing.T) {
	mock := newMockLLM(t,
		sseTruncatedContent("big file", 1000, defaultMaxTokens),
		sseTruncatedContent("big file", 1000, defaultMaxTokens),
		sseText("done"),
	)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.mainSlotTokens.Store(85248)

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0)
	if err != nil {
		t.Fatalf("the doubled cap should recover: %v", err)
	}
	if got := mock.callCount(); got != 3 || res.Text != "done" {
		t.Fatalf("callCount = %d, text = %q; want 3 calls ending in the doubled retry's reply", got, res.Text)
	}
	if mt, _ := mock.request(2)["max_tokens"].(float64); int(mt) != 2*defaultMaxTokens {
		t.Errorf("third request max_tokens = %v, want %d", mock.request(2)["max_tokens"], 2*defaultMaxTokens)
	}
	if mt, _ := mock.request(1)["max_tokens"].(float64); int(mt) != defaultMaxTokens {
		t.Errorf("the nudged request max_tokens = %v, want the unchanged %d", mock.request(1)["max_tokens"], defaultMaxTokens)
	}
}

func TestCapHitLadderExhausted(t *testing.T) {
	mock := newMockLLM(t,
		sseTruncatedContent("too long", 1000, defaultMaxTokens),
		sseTruncatedContent("too long", 1000, defaultMaxTokens),
		sseTruncatedContent("too long", 1000, 2*defaultMaxTokens),
	)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.mainSlotTokens.Store(85248)

	_, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0)
	var ce *capHitError
	if !errors.As(err, &ce) {
		t.Fatalf("exhausted ladder should surface the cap error, got: %v", err)
	}
	if got := mock.callCount(); got != 3 {
		t.Errorf("callCount = %d, want 3 (cap, nudge, doubled cap, then give up)", got)
	}
}

// Output differing only in noise (a timestamped failing build) counts as reproduced.
func TestStuckLadderFuzzyOutput(t *testing.T) {
	const toolName = "noisy_probe_test_tool"
	attempt := 0
	probe := fakeTool(toolName, func(string) (string, bool) {
		attempt++
		// Jaccard ≈ 0.93 between outputs: above stuckOutputSimilarity, a new hash every time.
		return fmt.Sprintf("build FAILED: cannot load package example.com/foo/bar: import cycle not allowed in dependency graph involving widget factory manager controller service repository handler adapter transport codec parser lexer scanner tokenizer emitter renderer scheduler dispatcher broker queue worker pool cache index shard replica leader follower quorum consensus journal snapshot compaction segment (elapsed %dms, attempt %d)", 1200+attempt*7, attempt), true
	})

	call := sseToolCall("c1", toolName, `{}`)
	responses := make([]string, 12)
	for i := range responses {
		responses[i] = call
	}
	mock := newMockLLM(t, responses...)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.tools.add(probe)
	a.mainSlotTokens.Store(85248)

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0)
	if err != nil {
		t.Fatalf("stuck bail is a graceful exit, got error: %v", err)
	}
	if res.Terminal != "" {
		t.Errorf("bail must not report a terminal exit")
	}
	// Round 1 is new output; rounds 2-6 are stuck, and the ladder bails.
	if got := mock.callCount(); got != 1+stuckBailRounds {
		t.Errorf("callCount = %d, want %d (bail at stuckBailRounds via fuzzy match)", got, 1+stuckBailRounds)
	}
}

// A step ended for repeating one call hands it on: the turn's next step gets
// that call's output back instead of a run, until it writes something. On one
// /spec item five replanned steps each opened with the grep that ended the one before.
func TestStuckCallIsNotRunAgainInTheSameTurn(t *testing.T) {
	const toolName = "same_probe_test_tool"
	runs := 0
	a, s := newTestAgent(t)
	a.tools.add(fakeTool(toolName, func(string) (string, bool) {
		runs++
		return "13:![The Cut page](img/05-cut.png)", false
	}))
	a.mainSlotTokens.Store(85248)
	call := sseToolCall("c1", toolName, `{}`)
	var step1 []string
	for range 1 + stuckBailRounds {
		step1 = append(step1, call)
	}
	write, _ := json.Marshal(map[string]string{"path": "note.txt", "content": "changed\n"})
	mock := newMockLLM(t, append(step1,
		sseToolCall("v1", toolName, `{"log":"snap73"}`), // varied: runs, and its answer is the stuck one
		call, // the same call again: not run
		sseToolCall("w1", "write_file", string(write)),
		call, // after a write it is a re-check: runs
		sseToolCall("r1", respondToolName, `{"message":"done"}`),
	)...)
	defer mock.Close()
	step := func() toolLoopResult {
		t.Helper()
		res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
			[]llmMessage{{Role: "user", Content: "look at the picture"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", false, 0)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	if res := step(); res.Terminal != "" || runs != 1+stuckBailRounds {
		t.Fatalf("step 1: terminal=%q runs=%d, want ended after %d runs", res.Terminal, runs, 1+stuckBailRounds)
	}
	if res := step(); res.Terminal != respondToolName {
		t.Fatalf("step 2 did not finish: %+v", res)
	}
	if runs != 3+stuckBailRounds {
		t.Errorf("runs = %d, want %d: the varied call ran, the same one was refused once, then ran after the write", runs, 3+stuckBailRounds)
	}
	if got := mock.request(len(step1) + 1); !strings.Contains(fmt.Sprint(got["messages"]), "Changing the command does not change the answer") {
		t.Errorf("the varied call with the stuck answer got no note:\n%v", got["messages"])
	}
	if got := mock.request(len(step1) + 2); !strings.Contains(fmt.Sprint(got["messages"]), "not run: an earlier attempt at this task ran exactly this call") ||
		!strings.Contains(fmt.Sprint(got["messages"]), "img/05-cut.png") {
		t.Errorf("the refused call did not carry the note and the earlier output:\n%v", got["messages"])
	}
}

// A wire-only corrective would drop out of the MIDDLE of history on the next rebuild.
func TestAddCorrectiveSurvivesRebuild(t *testing.T) {
	a, s := newTestAgent(t)
	s.AddUser("do the thing")
	s.AddAssistant("I'll get right on it")

	wire := a.addCorrective(s.ID, a.buildLLMContext(s), "Call a tool. Do not reply in prose.")

	rebuilt := a.buildLLMContext(s)
	if len(rebuilt) != len(wire) {
		t.Fatalf("rebuild has %d messages, wire had %d: the corrective did not persist", len(rebuilt), len(wire))
	}
	for i := range wire {
		if rebuilt[i].Role != wire[i].Role || fmt.Sprint(rebuilt[i].Content) != fmt.Sprint(wire[i].Content) {
			t.Errorf("message %d diverges\n wire: %s %q\nrebuilt: %s %q",
				i, wire[i].Role, wire[i].Content, rebuilt[i].Role, rebuilt[i].Content)
		}
	}
}

func TestPlanRecoversFromMalformedSubmitPlanArguments(t *testing.T) {
	broken := sseToolCall("c1", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"do the thing"`)
	fixed := sseToolCall("c2", submitPlanToolName,
		`{"clear":true,"subtasks":[{"description":"do the thing","verify":["go build ./..."]}],"report_only":false}`)
	a, s, _ := planPhaseAgent(t, broken, fixed)

	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("malformed arguments should recover via the corrective retry, got: %v", err)
	}
	if plan == nil || len(plan.Subtasks) != 1 || plan.Subtasks[0].Description != "do the thing" {
		t.Fatalf("plan = %+v, want the retry's single subtask", plan)
	}
}

// The shapes Qwen3.8 sent six rounds in a row: the plan inside a `plan` key, as
// an object or as JSON text holding a list. They are the plan, with no retry.
func TestPlanUnwrapsAWrappedPlan(t *testing.T) {
	for _, args := range []string{
		`{"plan": {"clear": true, "report_only": false, "subtasks": [{"description": "fix the compile break"}]}}`,
		`{"plan": "[{\"clear\": true, \"report_only\": false, \"subtasks\": [{\"description\": \"fix the compile break\"}]}]"}`,
	} {
		a, s, mock := planPhaseAgent(t, sseToolCall("p1", submitPlanToolName, args))
		plan, err := a.runPlanPhase(context.Background(), s.ID, "")
		if err != nil || plan == nil || len(plan.Subtasks) != 1 || plan.Subtasks[0].Description != "fix the compile break" {
			t.Errorf("%s: plan=%+v err=%v, want the wrapped subtask", args, plan, err)
		}
		if mock.callCount() != 1 {
			t.Errorf("%s: %d calls, want 1 (no retry)", args, mock.callCount())
		}
	}
}

// A plan with nothing in it gets the one retry even without clear set.
func TestPlanRetriesAnEmptyPlan(t *testing.T) {
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, `{"clear": false, "report_only": false}`),
		sseToolCall("p2", submitPlanToolName, `{"clear": true, "subtasks": [{"description": "do it"}]}`),
	)
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil || plan == nil || len(plan.Subtasks) != 1 {
		t.Fatalf("plan=%+v err=%v, want the retry's subtask", plan, err)
	}
	if mock.callCount() != 2 || !strings.Contains(fmt.Sprint(mock.request(1)["messages"]), "not inside another key") {
		t.Errorf("%d calls, want 2 with the corrective", mock.callCount())
	}
}

func planPhaseAgent(t *testing.T, responses ...string) (*agent, *Session, *mockLLM) {
	t.Helper()
	mock := newMockLLM(t, responses...)
	t.Cleanup(mock.Close)
	a, s := newTestAgent(t)
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}
	return a, s, mock
}

// Prose beside subtasks is a preamble and costs no corrective round trip.
func TestPlanPreambleIsNotAnAnswer(t *testing.T) {
	args := `{"clear":true,"report_only":false,"subtasks":[{"description":"delete out/test and rebuild","verify":["go build ./..."]}]}`
	a, s, mock := planPhaseAgent(t, sseContentThenToolCall(
		"The request is clear: delete the out/test build output and recompile the site.",
		"p1", submitPlanToolName, args))

	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("runPlanPhase: %v", err)
	}
	if got := mock.callCount(); got != 1 {
		t.Errorf("a preamble cost %d LLM calls, want 1 (no corrective round trip)", got)
	}
	if plan == nil || len(plan.Subtasks) != 1 || plan.Subtasks[0].Description != "delete out/test and rebuild" {
		t.Fatalf("plan = %+v, want the submitted subtask intact", plan)
	}
}

func TestToolLoopRecordsToolUses(t *testing.T) {
	const testToolName = "test_echo_tool_9d7f"
	echo := fakeTool(testToolName, func(args string) (string, bool) {
		return "echo: " + parseArgs(args).str("msg"), false
	})

	mock := newMockLLM(t,
		sseToolCall("call_1", testToolName, `{"msg":"hello"}`),
		sseText("All done."),
	)
	defer mock.Close()

	dir := t.TempDir()
	s, err := newSession(dir)
	if err != nil {
		t.Fatalf("newSession: %v", err)
	}
	s.AddUser("please echo hello")
	if err := s.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}

	a := &agent{
		sessions: map[string]*Session{s.ID: s},
	}
	withTools(a, echo)

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "please echo hello"}}, phasePolicy{}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}

	if res.Text != "All done." {
		t.Errorf("final text: got %q, want %q", res.Text, "All done.")
	}
	if len(res.ToolUses) != 1 {
		t.Fatalf("ToolUses: got %d, want 1", len(res.ToolUses))
	}
	if res.ToolUses[0].Output != "echo: hello" {
		t.Errorf("ToolUse output: got %q", res.ToolUses[0].Output)
	}

	// Each assistant turn is stored verbatim, never merged: user, tool turn, text turn.
	if got := len(s.Messages); got != 3 {
		t.Fatalf("session messages: got %d, want 3", got)
	}
	if s.Messages[1].Role != "assistant" || len(s.Messages[1].ToolUses) != 1 {
		t.Errorf("msg[1]: want assistant with 1 tool use, got role=%q tools=%d", s.Messages[1].Role, len(s.Messages[1].ToolUses))
	}
	if s.Messages[2].Role != "assistant" || s.Messages[2].Content != "All done." {
		t.Errorf("msg[2]: want assistant content %q, got role=%q content=%q", "All done.", s.Messages[2].Role, s.Messages[2].Content)
	}

	loaded, err := loadSession(dir, s.ID)
	if err != nil {
		t.Fatalf("loadSession: %v", err)
	}
	if got := len(loaded.Messages); got != 3 {
		t.Fatalf("persisted messages: got %d, want 3", got)
	}
	if got := len(loaded.Messages[1].ToolUses); got != 1 {
		t.Fatalf("persisted tool uses: got %d, want 1", got)
	}
	if loaded.Messages[1].ToolUses[0].Output != "echo: hello" {
		t.Errorf("persisted output mismatch")
	}

	if mock.callCount() != 2 {
		t.Errorf("LLM call count: got %d, want 2", mock.callCount())
	}
}

// respond exits on the same iteration, with no second round trip.
func TestToolLoopRespondExits(t *testing.T) {
	mock := newMockLLM(t,
		sseToolCall("call_1", respondToolName, `{"message":"final answer"}`),
	)
	defer mock.Close()

	dir := t.TempDir()
	s, err := newSession(dir)
	if err != nil {
		t.Fatalf("newSession: %v", err)
	}
	s.AddUser("answer me")
	if err := s.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}

	a := &agent{sessions: map[string]*Session{s.ID: s}}

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "answer me"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}

	if res.Text != "final answer" {
		t.Errorf("res.Text: got %q, want %q", res.Text, "final answer")
	}
	if mock.callCount() != 1 {
		t.Errorf("LLM call count: got %d, want 1 (respond should exit on the same iteration)", mock.callCount())
	}
	if len(res.ToolUses) != 1 || res.ToolUses[0].Name != respondToolName {
		t.Errorf("ToolUses: want one respond call, got %+v", res.ToolUses)
	}
}

// A denied tool stays in the array; dispatch rejects it and the loop continues.
func TestRunToolLoopDenyGate(t *testing.T) {
	var execs int
	mock := newMockLLM(t,
		sseToolCall("c1", "mutate", `{}`),
		sseText("ok"),
	)
	defer mock.Close()

	a, s := newTestAgent(t)
	withTools(a, fakeTool("mutate", func(string) (string, bool) {
		execs++
		return "did it", false
	}))
	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}},
		phasePolicy{deny: map[string]bool{"mutate": true}}, "plan", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if execs != 0 {
		t.Errorf("denied tool executed %d times, want 0", execs)
	}
	if len(res.ToolUses) != 1 || !res.ToolUses[0].Failed {
		t.Fatalf("denied call should be a single failed tooluse, got %+v", res.ToolUses)
	}
	if !strings.Contains(res.ToolUses[0].Output, "not available") {
		t.Errorf("deny message missing: %q", res.ToolUses[0].Output)
	}
}

func TestRunToolLoopMultiTerminalUpsert(t *testing.T) {
	planArgs := `{"clear":true,"subtasks":[{"description":"do y"}]}`
	mock := newMockLLM(t, sseToolCall("c1", submitPlanToolName, planArgs))
	defer mock.Close()

	a, s := newTestAgent(t)
	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}},
		phasePolicy{terminals: map[string]bool{respondToolName: true, submitPlanToolName: true}}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if res.Terminal != submitPlanToolName {
		t.Errorf("Terminal: got %q, want %q", res.Terminal, submitPlanToolName)
	}
	if !strings.Contains(res.Text, "do y") {
		t.Errorf("res.Text should carry the upsert plan JSON: %q", res.Text)
	}
}

func TestToolLoopNoTerminalKeepsTextExit(t *testing.T) {
	mock := newMockLLM(t,
		sseText(`{"clear": true, "steps": ["do x"]}`),
	)
	defer mock.Close()

	dir := t.TempDir()
	s, err := newSession(dir)
	if err != nil {
		t.Fatalf("newSession: %v", err)
	}
	s.AddUser("plan something")
	if err := s.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}

	a := &agent{sessions: map[string]*Session{s.ID: s}}

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}},
		phasePolicy{}, "document", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if mock.callCount() != 1 {
		t.Errorf("LLM call count: got %d, want 1 (no nudge when no terminal tool is exposed)", mock.callCount())
	}
	if !strings.Contains(res.Text, "do x") {
		t.Errorf("res.Text missing text content: got %q", res.Text)
	}
}

// The plan lands in res.Text, the prose beside it in res.Content.
func TestPlanSubmitPlanSeparatesAnswer(t *testing.T) {
	planArgs := `{"clear":true,"subtasks":[],"report_only":true}`
	mock := newMockLLM(t, sseContentThenToolCall("Active servers: gopls.", "tc1", submitPlanToolName, planArgs))
	defer mock.Close()

	dir := t.TempDir()
	s, err := newSession(dir)
	if err != nil {
		t.Fatalf("newSession: %v", err)
	}
	a := &agent{sessions: map[string]*Session{s.ID: s}}

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "what servers?"}},
		phasePolicy{terminals: map[string]bool{submitPlanToolName: true, respondToolName: true}}, "plan", false, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if res.Terminal != submitPlanToolName {
		t.Errorf("Terminal: got %q, want submit_plan (the plan terminal)", res.Terminal)
	}
	if !strings.Contains(res.Text, `"report_only":true`) {
		t.Errorf("res.Text should carry the submit_plan args (the plan JSON): got %q", res.Text)
	}
	if !strings.Contains(res.Content, "Active servers: gopls.") {
		t.Errorf("res.Content should carry the prose answer separately: got %q", res.Content)
	}
}

// An execute loop that only reads is nudged and moved to the thinking sampler at
// readStreakEscalate, and ends at readStreakBail with a reason the replan sees.
func TestToolLoopEndsAReadOnlyStreak(t *testing.T) {
	a, s := newTestAgent(t)
	withTools(a, fakeTool("read_file", func(args string) (string, bool) {
		return "the text of " + parseArgs(args).str("path"), false
	}))
	var resp []string
	for i := range readStreakBail + 5 {
		resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), "read_file", fmt.Sprintf(`{"path":"file%c%c.rs"}`, 'a'+i/26, 'a'+i%26)))
	}
	mock := newMockLLM(t, resp...)
	defer mock.Close()
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m",
		Params: map[string]any{"temperature": 1.0}}}}

	_, err := a.runToolLoopSeeded(context.Background(), s.ID, a.llmConn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err == nil || !strings.Contains(err.Error(), "in a row without an edit") {
		t.Fatalf("err = %v, want the read-streak bail", err)
	}
	if got := mock.callCount(); got != readStreakBail {
		t.Errorf("model calls = %d, want %d", got, readStreakBail)
	}
	next := mock.request(readStreakEscalate)
	if fmt.Sprint(next["messages"]) == "" || !strings.Contains(fmt.Sprint(next["messages"]), "You have read for 20 calls") {
		t.Error("the call after the escalate threshold carries no nudge")
	}
}

// A step that goes on for long is asked to step back, at every stepBackCalls calls and not before.
func TestToolLoopAsksALongStepToStepBack(t *testing.T) {
	a, s := newTestAgent(t)
	withTools(a, fakeTool("run_command", func(args string) (string, bool) { return "size after " + args, false }))
	var resp []string
	for i := range 2 * stepBackCalls {
		resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), "run_command", fmt.Sprintf(`{"command":"try %c%c"}`, 'a'+i/26, 'a'+i%26)))
	}
	mock := newMockLLM(t, append(resp, sseToolCall("r", respondToolName, `{"message":"done"}`))...)
	defer mock.Close()
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}
	_, err := a.runToolLoopSeeded(context.Background(), s.ID, a.llmConn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	for calls, want := range map[int]int{stepBackCalls - 1: 0, stepBackCalls: 1, 2*stepBackCalls - 1: 1, 2 * stepBackCalls: 2} {
		if got := strings.Count(fmt.Sprint(mock.request(calls)["messages"]), "stop fixing"); got != want {
			t.Errorf("after %d calls: %d messages to step back, want %d", calls, got, want)
		}
	}
}

// A nudge each stuck round, a graceful bail at stuckBailRounds.
func TestToolLoopRepetitionLadder(t *testing.T) {
	const toolName = "test_probe_a3f"
	var execs int

	var resp []string
	for i := 0; i < 8; i++ {
		resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), toolName, `{}`))
	}
	mock := newMockLLM(t, resp...)
	defer mock.Close()

	a, s := newTestAgent(t)
	withTools(a, fakeTool(toolName, func(string) (string, bool) {
		execs++
		return "same result", false
	}))
	a.settings = Settings{
		LLM: []LLMConnection{{
			Server: mock.ts.URL,
			Model:  "test-model",
			Params: map[string]any{"temperature": 1.0},
		}},
	}
	conn := a.llmConn()
	if conn == nil {
		t.Fatalf("connFor(execute) returned nil")
	}
	conn = conn.withBody("tool_choice", "required")

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, conn,
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: want graceful nil error, got %v", err)
	}
	if res.Terminal != "" {
		t.Errorf("Terminal: got %q, want none (the loop bailed, never called respond)", res.Terminal)
	}
	// Round 1 is productive; the 5th stuck round (round 6) bails.
	if mock.callCount() != 6 {
		t.Errorf("LLM calls: got %d, want 6 (bail at stuckBailRounds)", mock.callCount())
	}
	if execs != 6 {
		t.Errorf("tool execs: got %d, want 6", execs)
	}
	var found bool
	for i := 2; i < mock.callCount(); i++ {
		msgs, _ := mock.request(i)["messages"].([]any)
		for _, m := range msgs {
			mm, _ := m.(map[string]any)
			if mm["role"] == "user" {
				if c, _ := mm["content"].(string); strings.Contains(c, "going in circles") {
					found = true
				}
			}
		}
	}
	if !found {
		t.Errorf("no repeat-corrective user message found in the stuck rounds")
	}
}

// A green re-run after an edit is a re-verify, never a repeat.
func TestRepetitionLadderExemptsSuccessfulRunCommand(t *testing.T) {
	var execs, edits int
	a, s := newTestAgent(t)
	withTools(a, fakeTool("run_command", func(string) (string, bool) {
		execs++
		return "go build -o codehalter .", false // identical green output, success
	}), fakeTool("edit_file", func(string) (string, bool) {
		// A real change on disk: codehalter looks, it does not take the tool's word.
		edits++
		if err := os.WriteFile(filepath.Join(s.Cwd, "a.go"), []byte(strings.Repeat("x", edits)), 0o644); err != nil {
			return err.Error(), true
		}
		return "edited", false
	}))

	var resp []string
	for i := 0; i < 6; i++ {
		resp = append(resp, sseToolCall(fmt.Sprintf("e%d", i), "edit_file", fmt.Sprintf(`{"path":"a.go","old_text":"%d","new_text":"%d"}`, i, i+1)))
		resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), "run_command", `{"command":"just build"}`))
	}
	resp = append(resp, sseText("all green, done"))
	mock := newMockLLM(t, resp...)
	defer mock.Close()
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "test-model"}}}
	conn := a.llmConn()
	if conn == nil {
		t.Fatalf("connFor(execute) returned nil")
	}

	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, conn,
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", true, 0); err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if execs != 6 {
		t.Errorf("tool execs: got %d, want 6 (no early bail on successful run_command re-runs)", execs)
	}
	for i := 0; i < mock.callCount(); i++ {
		msgs, _ := mock.request(i)["messages"].([]any)
		for _, m := range msgs {
			mm, _ := m.(map[string]any)
			if c, _ := mm["content"].(string); mm["role"] == "user" && strings.Contains(c, "going in circles") {
				t.Errorf("request %d carried a repeat-corrective for a successful run_command re-run", i)
			}
		}
	}
}

// Fan-out over distinct arguments returns new output each call, so no round is stuck.
func TestToolLoopDoesNotEscalateOnDistinctArgs(t *testing.T) {
	const toolName = "test_grep_q9z"
	var execs int

	mock := newMockLLM(t,
		sseToolCall("c1", toolName, `{"q":"x1"}`),
		sseToolCall("c2", toolName, `{"q":"x2"}`),
		sseToolCall("c3", toolName, `{"q":"x3"}`),
		sseToolCall("c4", toolName, `{"q":"x4"}`),
		sseToolCall("c5", toolName, `{"q":"x5"}`),
		sseText("done."),
	)
	defer mock.Close()

	a, s := newTestAgent(t)
	withTools(a, fakeTool(toolName, func(string) (string, bool) {
		execs++
		return "no match", false
	}))
	a.settings = Settings{
		LLM: []LLMConnection{{
			Server: mock.ts.URL,
			Model:  "test-model",
			Params: map[string]any{"temperature": 1.0},
		}},
	}

	conn := a.llmConn()
	if conn == nil {
		t.Fatalf("connFor(execute) returned nil")
	}
	_, err := a.runToolLoopSeeded(context.Background(), s.ID, conn,
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}

	if execs != 5 {
		t.Errorf("tool execs: got %d, want 5", execs)
	}
	if mock.callCount() != 6 {
		t.Errorf("LLM calls: got %d, want 6", mock.callCount())
	}

	for i := 0; i < mock.callCount(); i++ {
		req := mock.request(i)
		if req == nil {
			t.Fatalf("request %d missing", i)
		}
	}
}

// The phase contract: prose is an exit only where the phase allows it
// (the documenter); elsewhere it gets one nudge naming the terminal, and a
// second prose reply in a row ends the loop without a Terminal.
func TestPhaseContractNudge(t *testing.T) {
	run := func(t *testing.T, policy phasePolicy, responses ...string) (toolLoopResult, *mockLLM, *Session) {
		t.Helper()
		mock := newMockLLM(t, responses...)
		t.Cleanup(mock.Close)
		a, s := newTestAgent(t)
		res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
			[]llmMessage{{Role: "user", Content: "go"}}, policy, "execute", true, 0)
		if err != nil {
			t.Fatalf("runToolLoop: %v", err)
		}
		return res, mock, s
	}
	execPolicy := phasePolicy{terminals: map[string]bool{respondToolName: true}}

	t.Run("documenter prose ends the loop", func(t *testing.T) {
		res, mock, _ := run(t, phasePolicy{terminals: map[string]bool{respondToolName: true}, proseEnds: true},
			sseText("No documentation change needed."))
		if mock.callCount() != 1 || res.Text != "No documentation change needed." {
			t.Errorf("calls %d, res %+v: want one call and the prose", mock.callCount(), res)
		}
	})
	t.Run("prose then respond", func(t *testing.T) {
		res, mock, s := run(t, execPolicy,
			sseText("Done, the file is fixed."),
			sseToolCall("c1", respondToolName, `{"message":"Done."}`))
		if mock.callCount() != 2 || res.Terminal != respondToolName {
			t.Fatalf("calls %d, terminal %q: want the nudge and then respond", mock.callCount(), res.Terminal)
		}
		if got := lastUserMessage(s); !strings.Contains(got, "Call `respond` if the step is done") {
			t.Errorf("stored nudge = %q", got)
		}
	})
	t.Run("prose twice ends the loop", func(t *testing.T) {
		res, mock, _ := run(t, execPolicy, sseText("one"), sseText("two"))
		if mock.callCount() != 2 || res.Terminal != "" {
			t.Errorf("calls %d, terminal %q: want one nudge only, then the loop ends", mock.callCount(), res.Terminal)
		}
	})
}

// Picked up before the next model call as an ordinary, stored user message.
func TestSteeringLandsBetweenRounds(t *testing.T) {
	a, s := newTestAgent(t)
	mock := newMockLLM(t,
		sseToolCall("c1", "probe", `{}`),
		sseToolCall("c2", respondToolName, `{"message":"done"}`),
	)
	defer mock.Close()
	withTools(a, fakeTool("probe", func(string) (string, bool) {
		s.addSteer("also update the README")
		return "probed", false
	}), respondTool)

	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}},
		phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if res.Terminal != respondToolName {
		t.Fatalf("the loop did not finish: %+v", res)
	}
	if mock.callCount() != 2 {
		t.Fatalf("LLM calls: got %d, want 2", mock.callCount())
	}

	msgs, _ := mock.request(1)["messages"].([]any)
	last, _ := msgs[len(msgs)-1].(map[string]any)
	if last["role"] != "user" || last["content"] != "also update the README" {
		t.Errorf("the steer should be the last message of the next round, got %v", last)
	}
	found := false
	for _, m := range s.Messages {
		found = found || (m.Role == "user" && m.Content == "also update the README")
	}
	if !found {
		t.Error("the steer was not stored in the session")
	}
	if q := s.takePending(); len(q) != 0 {
		t.Errorf("the queue should be empty after it was picked up, got %v", q)
	}
}

func TestBackgroundNoteReachesTheLoopMidTurn(t *testing.T) {
	a, s := newTestAgent(t)
	withTools(a, fakeTool("run_command", func(string) (string, bool) {
		// The job finishes while this round's tool is still running.
		s.addBgNote(bgNote{line: "background job 7 `just test` exited with code 0 after 2m20s",
			full: "[codehalter, not the user: background job 7 `just test` exited with code 0 after 2m20s. Last output:]\n\ntest result: ok. 12 passed"})
		return "edited", false
	}))
	mock := newMockLLM(t, sseToolCall("c1", "run_command", `{"command":"sed -i s/a/b/ x.rs"}`), sseText("done"))
	defer mock.Close()
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "test-model"}}}

	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, a.llmConn(),
		[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", true, 0); err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if mock.callCount() != 2 {
		t.Fatalf("calls = %d, want 2", mock.callCount())
	}
	msgs, _ := mock.request(1)["messages"].([]any)
	last, _ := msgs[len(msgs)-1].(map[string]any)
	if c, _ := last["content"].(string); last["role"] != "user" || !strings.Contains(c, "12 passed") {
		t.Fatalf("the finished job's note did not reach the model before its next call; last message: %v", last)
	}
	if s.hasPending() {
		t.Error("the note was delivered but left queued, so the turn end would deliver it again")
	}
}

// The note came first, so it leads: arrival order, not one kind before the other.
func TestSteerAndNoteShareOneMessage(t *testing.T) {
	a, s := newTestAgent(t)
	note := bgNote{line: "background job 7 `just test` exited with code 0 after 2m20s",
		full: "[codehalter, not the user: background job 7 `just test` exited with code 0 after 2m20s. Last output:]\n\ntest result: ok. 12 passed"}
	withTools(a, fakeTool("probe", func(string) (string, bool) {
		s.addBgNote(note)
		s.addSteer("also update the README")
		return "probed", false
	}), respondTool)
	mock := newMockLLM(t,
		sseToolCall("c1", "probe", `{}`),
		sseToolCall("c2", respondToolName, `{"message":"done"}`),
	)
	defer mock.Close()

	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "go"}},
		phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0); err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if mock.callCount() != 2 {
		t.Fatalf("LLM calls: got %d, want 2", mock.callCount())
	}

	want := note.full + "\n\nalso update the README"
	msgs, _ := mock.request(1)["messages"].([]any)
	last, _ := msgs[len(msgs)-1].(map[string]any)
	prev, _ := msgs[len(msgs)-2].(map[string]any)
	if last["role"] != "user" || last["content"] != want {
		t.Errorf("the next round should end on one user message, note then steer; got %v", last)
	}
	if prev["role"] != "tool" {
		t.Errorf("the note and the steer reached the model as separate messages; before the last: %v", prev)
	}
	stored := 0
	for _, m := range s.Messages {
		if m.Role == "user" && m.Content == want {
			stored++
		}
	}
	if stored != 1 {
		t.Errorf("the joined message was stored %d times, want 1", stored)
	}
}

// Once, as a user message; the execute phase never sees it.
func TestPlanRoundNudgeAsksToSubmit(t *testing.T) {
	a, s := newTestAgent(t)
	withTools(a, fakeTool("read_file", func(string) (string, bool) { return "hit", false }))
	var resp []string
	for i := 0; i <= planRoundNudge+1; i++ {
		resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), "read_file", fmt.Sprintf(`{"path":"f%d.rs"}`, i)))
	}
	resp = append(resp, sseText("done"))
	mock := newMockLLM(t, resp...)
	defer mock.Close()
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "test-model"}}}

	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, a.llmConn(),
		[]llmMessage{{Role: "user", Content: "plan"}}, phasePolicy{}, "plan", false, 0); err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	nudges := 0
	for i := 0; i < mock.callCount(); i++ {
		msgs, _ := mock.request(i)["messages"].([]any)
		last, _ := msgs[len(msgs)-1].(map[string]any)
		if c, _ := last["content"].(string); last["role"] == "user" && strings.Contains(c, "Call `submit_plan` NOW") {
			nudges++
			if i != planRoundNudge {
				t.Errorf("nudge arrived before call %d, want before call %d", i, planRoundNudge)
			}
		}
	}
	if nudges != 1 {
		t.Errorf("nudges = %d, want exactly 1", nudges)
	}
}

// User input resumes the parked loop, which may park again; only after the job
// exits does a respond end the turn.
func TestToolLoopParksOnRespondWhileJobRuns(t *testing.T) {
	h := newTerminalHarness(t)
	defer h.agent.shutdownBackground()
	oldWait, oldPoll := cmdHandoverWait, parkPoll
	cmdHandoverWait, parkPoll = 100*time.Millisecond, 20*time.Millisecond
	defer func() { cmdHandoverWait, parkPoll = oldWait, oldPoll }()

	mock := newMockLLM(t,
		sseToolCall("c1", "run_command", `{"command":"sleep 1.2; echo suite-green"}`),
		sseToolCall("c2", respondToolName, `{"message":"Waiting for job 1."}`),
		sseToolCall("c3", respondToolName, `{"message":"Still waiting, as you asked."}`),
		sseToolCall("c4", respondToolName, `{"message":"final: suite green"}`),
	)
	defer mock.Close()
	h.agent.tools.add(Tool{Def: map[string]any{"type": "function", "function": map[string]any{"name": "run_command", "parameters": map[string]any{"type": "object"}}}, Execute: runCmdExecute})

	// The user interjects once the turn is parked.
	go func() {
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			for _, u := range h.updatesOfKind(KindAgentMessage) {
				if c, _ := u["content"].(map[string]any); c != nil && strings.Contains(fmt.Sprint(c["text"]), "⏸ Waiting for job 1") {
					h.sess.addSteer("how is it going?")
					return
				}
			}
			time.Sleep(10 * time.Millisecond)
		}
	}()

	res, err := h.agent.runToolLoopSeeded(context.Background(), h.sess.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "run the suite and report"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err != nil {
		t.Fatalf("runToolLoop: %v", err)
	}
	if res.Text != "final: suite green" {
		t.Errorf("res.Text = %q, want the respond that came after the job reported", res.Text)
	}
	if mock.callCount() != 4 {
		t.Errorf("LLM calls = %d, want 4: run, park, resume on the user's text and park again, resume on the exit", mock.callCount())
	}
	var users []string
	for _, m := range h.sess.Messages {
		if m.Role == "user" {
			users = append(users, m.Content)
		}
	}
	joined := strings.Join(users, "\n")
	for _, want := range []string{"how is it going?", "exited with code 0", "suite-green", "Continue the work that was waiting"} {
		if !strings.Contains(joined, want) {
			t.Errorf("the resumes did not reach the model as user messages; missing %q in:\n%s", want, joined)
		}
	}
	if strings.Index(joined, "how is it going?") > strings.Index(joined, "exited with code 0") {
		t.Error("the user's interjection must arrive before the job's exit, not after")
	}
}

// The completion check started the suite, got it handed over, and said "done" a second later.
// Its verdict waits for the job; a plan with work does not.
func TestAVerdictWaitsForItsJob(t *testing.T) {
	oldWait, oldPoll := cmdHandoverWait, parkPoll
	cmdHandoverWait, parkPoll = 100*time.Millisecond, 20*time.Millisecond
	defer func() { cmdHandoverWait, parkPoll = oldWait, oldPoll }()
	for _, tc := range []struct {
		first string
		calls int
	}{
		{`{"answer":"done"}`, 3},
		{`{"subtasks":[{"description":"fix the red test"}]}`, 2},
	} {
		h := newTerminalHarness(t)
		mock := newMockLLM(t,
			sseToolCall("c1", "run_command", `{"command":"sleep 1; echo suite-red; exit 1"}`),
			sseToolCall("c2", submitPlanToolName, tc.first),
			sseToolCall("c3", submitPlanToolName, `{"subtasks":[{"description":"fix the red test"}]}`),
		)
		h.agent.tools.add(Tool{Def: map[string]any{"type": "function", "function": map[string]any{"name": "run_command", "parameters": map[string]any{"type": "object"}}}, Execute: runCmdExecute})
		res, err := h.agent.runToolLoopSeeded(context.Background(), h.sess.ID, mock.conn(),
			[]llmMessage{{Role: "user", Content: completionCheckMark}}, phasePolicy{terminals: map[string]bool{submitPlanToolName: true}}, "plan", true, 0)
		if err != nil || !strings.Contains(res.Text, "fix the red test") || mock.callCount() != tc.calls {
			t.Errorf("%s: %d calls, text %q, err %v; want %d calls and the plan", tc.first, mock.callCount(), res.Text, err, tc.calls)
		}
		if tc.calls == 3 && mock.callCount() == 3 && !strings.Contains(fmt.Sprint(mock.request(2)["messages"]), "suite-red") {
			t.Error("the job's result did not reach the model")
		}
		h.agent.shutdownBackground()
		mock.Close()
	}
}

// A job in an endless loop never reports: the parked step asks the model after a
// while, which is told how to stop the job, instead of waiting for good.
func TestParkedStepAsksTheModelWhenNothingReports(t *testing.T) {
	h := newTerminalHarness(t)
	defer h.agent.shutdownBackground()
	oldWait, oldPoll, oldCheckIn := cmdHandoverWait, parkPoll, parkCheckIn
	cmdHandoverWait, parkPoll, parkCheckIn = 100*time.Millisecond, 20*time.Millisecond, 300*time.Millisecond
	defer func() { cmdHandoverWait, parkPoll, parkCheckIn = oldWait, oldPoll, oldCheckIn }()

	mock := newMockLLM(t,
		sseToolCall("c1", "run_command", `{"command":"while :; do :; done"}`),
		sseToolCall("c2", respondToolName, `{"message":"All done."}`),
		sseToolCall("c3", "stop_jobs", `{}`),
		sseToolCall("c4", respondToolName, `{"message":"done, the loop is stopped"}`),
	)
	defer mock.Close()
	h.agent.tools.add(Tool{Def: map[string]any{"type": "function", "function": map[string]any{"name": "run_command", "parameters": map[string]any{"type": "object"}}}, Execute: runCmdExecute})
	h.agent.tools.add(fakeTool("stop_jobs", func(string) (string, bool) {
		h.agent.shutdownBackground()
		return "stopped", false
	}))

	res, err := h.agent.runToolLoopSeeded(context.Background(), h.sess.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "try the build"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err != nil || res.Text != "done, the loop is stopped" {
		t.Fatalf("res=%q err=%v, want the respond written after the job was stopped", res.Text, err)
	}
	note := lastUserMessage(h.sess)
	for _, want := range []string{"still waiting", "job 1", "kill -TERM"} {
		if !strings.Contains(note, want) {
			t.Errorf("the check-in is missing %q: %q", want, note)
		}
	}
}

// What arrives while the model writes its respond (a job's exit, the user's text)
// goes to the model before the step ends: the respond was written without it.
func TestToolLoopRespondDoesNotEndOverQueuedInput(t *testing.T) {
	h := newTerminalHarness(t)
	h.sess.ctl.held.Lock()
	defer h.sess.ctl.held.Unlock()
	mock := newMockLLM(t,
		sseToolCall("c1", respondToolName, `{"message":"the suite is still running"}`),
		sseToolCall("c2", respondToolName, `{"message":"the suite passed"}`))
	defer mock.Close()
	arrived := false
	h.agent.tools.add(fakeTool(respondToolName, func(args string) (string, bool) {
		if !arrived {
			arrived = true
			h.sess.addBgNote(bgNote{line: "background job 1 exited with code 0", full: "[codehalter, not the user: background job 1 exited with code 0]"})
		}
		return parseArgs(args).str("message"), false
	}))
	res, err := h.agent.runToolLoopSeeded(context.Background(), h.sess.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "run the suite"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0)
	if err != nil || res.Text != "the suite passed" || mock.callCount() != 2 {
		t.Errorf("res=%q err=%v calls=%d, want the second respond, written after the job's exit", res.Text, err, mock.callCount())
	}
	if !strings.Contains(lastUserMessage(h.sess), "exited with code 0") {
		t.Errorf("the exit note did not reach the model: %q", lastUserMessage(h.sess))
	}
}

// A respond waits for every job the step started, whatever the command looks
// like; one that stays silent while the step waits is stopped, and a job from an
// earlier turn never holds the step.
func TestToolLoopParksForBackgroundJobs(t *testing.T) {
	oldGrace, oldPoll, oldStuck, oldStuckPoll := bgJobGrace, parkPoll, bgStuckAfter, bgStuckPoll
	bgJobGrace, parkPoll, bgStuckAfter, bgStuckPoll = 50*time.Millisecond, 20*time.Millisecond, 400*time.Millisecond, 50*time.Millisecond
	defer func() { bgJobGrace, parkPoll, bgStuckAfter, bgStuckPoll = oldGrace, oldPoll, oldStuck, oldStuckPoll }()
	run := func(t *testing.T, h *terminalHarness, responses ...string) (*mockLLM, string) {
		t.Helper()
		h.sess.ctl.held.Lock() // a turn is running, so a job's note waits for it
		defer h.sess.ctl.held.Unlock()
		mock := newMockLLM(t, responses...)
		defer mock.Close()
		h.agent.tools.add(Tool{Def: map[string]any{"type": "function", "function": map[string]any{"name": "run_background", "parameters": map[string]any{"type": "object"}}}, Execute: runBackgroundExecute})
		if _, err := h.agent.runToolLoopSeeded(context.Background(), h.sess.ID, mock.conn(),
			[]llmMessage{{Role: "user", Content: "run it"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", true, 0); err != nil {
			t.Fatal(err)
		}
		return mock, lastUserMessage(h.sess)
	}
	for _, c := range []struct{ name, cmd, resumedWith string }{
		{"report after the run", `sleep 0.2 > /dev/null 2>&1; echo "exit=$?"`, "exited with code 0"},
		{"a stuck job", "sleep 30", "was stopped as stuck"},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newTerminalHarness(t)
			defer h.agent.shutdownBackground()
			mock, resumed := run(t, h,
				sseToolCall("c1", "run_background", fmt.Sprintf(`{"command":%q}`, c.cmd)),
				sseToolCall("c2", respondToolName, `{"message":"Waiting for job 1."}`),
				sseToolCall("c3", respondToolName, `{"message":"final"}`))
			if mock.callCount() != 3 || !strings.Contains(resumed, c.resumedWith) {
				t.Errorf("%d model calls, resumed with %q; want 3 and %q", mock.callCount(), resumed, c.resumedWith)
			}
		})
	}
	t.Run("a job from an earlier turn", func(t *testing.T) {
		h := newTerminalHarness(t)
		defer h.agent.shutdownBackground()
		if _, failed := runBackgroundExecute(context.Background(), h.agent, h.sess.ID, `{"command":"sleep 30"}`); failed {
			t.Fatal("the earlier job did not start")
		}
		if mock, _ := run(t, h, sseToolCall("c1", respondToolName, `{"message":"done"}`)); mock.callCount() != 1 {
			t.Errorf("%d model calls, want the respond to end the step", mock.callCount())
		}
	})
}

// Needs no message text: a server that forces the tool call returns none.
func TestPlanAnswerInArgument(t *testing.T) {
	a, s, mock := planPhaseAgent(t, sseToolCall("p1", submitPlanToolName,
		`{"clear":true,"report_only":true,"subtasks":[],"answer":"Only the Prepare page builds widgets; Cut, Narrate and Produce are bare."}`),
		sseToolCall("p2", submitPlanToolName, `{"answer":"same"}`))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("runPlanPhase: %v", err)
	}
	if got := mock.callCount(); got != 2 {
		t.Errorf("an answer in the argument cost %d LLM calls, want 2 (the answer and its check)", got)
	}
	if plan == nil || !strings.HasPrefix(plan.answer, "Only the Prepare page") || len(plan.Subtasks) != 0 {
		t.Fatalf("plan = %+v, want the argument as the answer", plan)
	}
}

func TestPlanRedoIsAPlan(t *testing.T) {
	a, s, mock := planPhaseAgent(t, sseToolCall("p1", submitPlanToolName,
		`{"clear":true,"report_only":false,"subtasks":[],"redo":["F0.9","§03-shell#1-screen"]}`))
	s.rt.specAudit.Store(true)
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("runPlanPhase: %v", err)
	}
	if got := mock.callCount(); got != 1 {
		t.Errorf("a redo submission cost %d LLM calls, want 1", got)
	}
	if plan == nil || strings.Join(plan.Redo, ",") != "F0.9,§03-shell#1-screen" {
		t.Fatalf("plan = %+v, want the redo ids", plan)
	}
}

// read A, read B, read B: the first B carries a batching note the second does
// not, and the second must still count as a repeat.
func TestStuckLadderSeesRepeatPastBatchNote(t *testing.T) {
	a, s := newTestAgent(t)
	rt := newRepetitionTracker("", nil)
	for _, name := range []string{"a.toml", "b.toml"} {
		if err := os.WriteFile(filepath.Join(s.Cwd, name), []byte("k = 1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	read := func(path string) bool {
		s.markReplyStart()
		var tc toolCall
		tc.Function.Name = "read_file"
		tc.Function.Arguments = fmt.Sprintf(`{"path":%q}`, path)
		tu, _ := a.runToolCall(context.Background(), s.ID, tc)
		return rt.sawAgain(tc, tu, false)
	}
	read("a.toml")
	read("b.toml")
	if !read("b.toml") {
		t.Error("the first identical re-read after a batching note did not count as a repeat")
	}
}

// Repeats are judged by what came back, so a varied call with the same answer is
// caught with no parsing of the command: a new echo label, a counter or a letter in
// a log name (renders of one screen ran 98, 135 and 93 times that way).
func TestStuckLadderJudgesByTheAnswer(t *testing.T) {
	rt := newRepetitionTracker("", nil)
	run := func(cmd, out string) bool {
		var tc toolCall
		tc.Function.Name = "run_command"
		b, _ := json.Marshal(map[string]string{"command": cmd})
		tc.Function.Arguments = string(b)
		return rt.sawAgain(tc, ToolUse{Name: "run_command", Output: "exit 0\n\n" + out}, false)
	}
	grep := "12:the prompt is assembled from the spec slice"
	run(`echo "=== the prompt ==="; grep -n prompt spec/09.md | head -3`, "=== the prompt ===\n"+grep)
	if !run(`echo "=== system message ==="; grep -n prompt spec/09.md | head -3`, "=== system message ===\n"+grep) {
		t.Error("the same grep under a new echo label did not count as a repeat")
	}
	shot := "exit=0\n-rw-r--r-- 1 dev dev 158790 Sep 29 12:54 shots/07-narrate.png"
	for i, log := range []string{"f47-snap36", "f47-snap37", "snap-fa", "snap-fb"} {
		if got := run("rm -f shots/07-narrate.png; just snapshot 07-narrate > /tmp/"+log+".log 2>&1; echo \"exit=$?\"; ls -la shots/07-narrate.png", shot); got != (i > 0) {
			t.Errorf("render into %s: repeat = %v, want %v", log, got, i > 0)
		}
	}
	run(`sed -n '10,20p' src/a.rs`, "ten to twenty")
	run(`sed -n '30,40p' src/a.rs`, "thirty to forty")
	if !run(`sed -n '10,20p' src/a.rs`, "ten to twenty") {
		t.Error("a range read again after another range did not count as a repeat")
	}
	heredoc := "python3 - <<'EOF'\nprint(open('a.rs').read().count('fn'))\nEOF"
	run(heredoc, "7")
	if !run(heredoc, "7") {
		t.Error("the same short-answered script run twice did not count as a repeat")
	}
	// A short answer shared by different calls says nothing: many probes fail alike.
	run(`echo "hello" | ./parse`, "error: bad input")
	if run(`echo '{"a":1}' | ./parse`, "error: bad input") {
		t.Error("two different inputs with the same short error counted as one call")
	}
}

// A change to the project makes a command's answer new (a re-check), not a read's.
func TestStuckLadderResetsOnAChange(t *testing.T) {
	rt := newRepetitionTracker("", nil)
	mk := func(name, args string) toolCall {
		var tc toolCall
		tc.Function.Name, tc.Function.Arguments = name, args
		return tc
	}
	test := mk("run_command", `{"command":"cargo test"}`)
	red := ToolUse{Name: "run_command", Output: "exit 101\n\ntest a::b ... FAILED: expected 3, got 4"}
	read := mk("read_file", `{"path":"src/b.rs"}`)
	body := ToolUse{Name: "read_file", Output: "fn b() -> u32 { 4 } // the other file, untouched"}
	rt.sawAgain(test, red, false)
	rt.sawAgain(read, body, false)
	if !rt.sawAgain(test, red, false) {
		t.Error("the same red test with nothing changed did not count as a repeat")
	}
	if rt.sawAgain(mk("edit_file", `{"path":"src/a.rs"}`), ToolUse{Name: "edit_file", Output: "file written successfully"}, true) {
		t.Error("a change is never a repeat")
	}
	if rt.sawAgain(test, red, false) {
		t.Error("the test after a change is a re-check, not a repeat")
	}
	if !rt.sawAgain(read, body, false) {
		t.Error("re-reading a file the change did not touch still says nothing new")
	}
	// An edit that fails the same way is only a repeat as the same edit, and a job's
	// launch note only for the same job.
	fail := ToolUse{Name: "edit_file", Output: "error: old_text not found, the file differs from what you remember"}
	rt.sawAgain(mk("edit_file", `{"path":"a.rs","old_text":"x"}`), fail, false)
	if rt.sawAgain(mk("edit_file", `{"path":"a.rs","old_text":"y"}`), fail, false) {
		t.Error("a different edit failing with the same message counted as a repeat")
	}
	if !rt.sawAgain(mk("edit_file", `{"path":"a.rs","old_text":"x"}`), fail, false) {
		t.Error("the same failing edit again did not count as a repeat")
	}
	launch := func(cmd string) bool {
		b, _ := json.Marshal(map[string]string{"command": cmd})
		return rt.sawAgain(mk("run_background", string(b)), ToolUse{Name: "run_background", Output: "background job 7 running (pid 4242). It keeps running across tool calls."}, false)
	}
	launch("just test > /tmp/a.log")
	if launch("just snapshot 05-cut > /tmp/b.log") {
		t.Error("two different jobs counted as one because their launch notes read alike")
	}
}

// The fingerprint goes by content: rewriting the same bytes (a render of the same
// screen) changes nothing, other bytes or a new file do; outside git too.
func TestProjectSig(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("no git")
	}
	for _, withGit := range []bool{true, false} {
		dir := t.TempDir()
		if withGit {
			if out, err := exec.Command("git", "-C", dir, "init", "-q").CombinedOutput(); err != nil {
				t.Fatalf("git init: %v %s", err, out)
			}
		}
		write := func(name, body string) {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		write("shot.png", "pixels")
		before, exact := projectSig(dir)
		if exact != withGit {
			t.Errorf("git=%v: exact = %v", withGit, exact)
		}
		write("shot.png", "pixels")
		if same, _ := projectSig(dir); withGit && same != before {
			t.Errorf("git: the same bytes written again changed the fingerprint")
		}
		write("shot.png", "other pixels")
		changed, _ := projectSig(dir)
		if changed == before {
			t.Errorf("git=%v: new content did not change the fingerprint", withGit)
		}
		write("new.rs", "fn x() {}")
		if again, _ := projectSig(dir); again == changed {
			t.Errorf("git=%v: a new file did not change the fingerprint", withGit)
		}
	}
}

// A step that flips a file to try a variant and flips it back changes the project on
// every call, yet keeps landing in the same two states with the same answers. Seen in
// a log: two such commands alternated 44 times each, byte-identical every time.
func TestStuckLadderSeesAFlipFlop(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("no git")
	}
	for _, withGit := range []bool{true, false} {
		dir := t.TempDir()
		if withGit {
			if out, err := exec.Command("git", "-C", dir, "init", "-q").CombinedOutput(); err != nil {
				t.Fatalf("git init: %v %s", err, out)
			}
		}
		src := filepath.Join(dir, "cm.cpp")
		stamp := time.Now()
		// Explicit mtimes: a coarse clock would give two quick writes the same one.
		write := func(body string) {
			if err := os.WriteFile(src, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
			stamp = stamp.Add(time.Second)
			if err := os.Chtimes(src, stamp, stamp); err != nil {
				t.Fatal(err)
			}
		}
		write("if (n == 0) store();\n")
		rt := newRepetitionTracker(dir, nil)
		call := func(cmd, body, out string) bool {
			write(body)
			var tc toolCall
			tc.Function.Name = "run_command"
			b, _ := json.Marshal(map[string]string{"command": cmd})
			tc.Function.Arguments = string(b)
			tu := ToolUse{Name: "run_command", Output: "exit 0\n\n" + out}
			return rt.sawAgain(tc, tu, rt.changedBy(tc, tu))
		}
		try := func() bool {
			return call("sed -i 's/n == 0/0/' cm.cpp; ./probe", "if (0) store();\n", "lr=32 prose60k=59092\nlr=64 prose60k=59092")
		}
		undo := func() bool {
			return call("sed -i 's/(0)/(n == 0)/' cm.cpp; ./sizes", "if (n == 0) store();\n", "prose.txt 756420 -> 750608\nweb.log 1266323 -> 1250344")
		}
		if try() || undo() {
			t.Fatalf("git=%v: the first try and undo are new", withGit)
		}
		if !try() {
			t.Errorf("git=%v: the same try back in a state already seen did not count as a repeat", withGit)
		}
		if !undo() {
			t.Errorf("git=%v: the same undo back in a state already seen did not count as a repeat", withGit)
		}
		// A real edit to a new state is a re-check again.
		if call("sed -i 's/store/pack/' cm.cpp; ./sizes", "if (n == 0) pack();\n", "prose.txt 756420 -> 750608\nweb.log 1266323 -> 1250344") {
			t.Errorf("git=%v: a command in a state not seen before counted as a repeat", withGit)
		}
	}
}

// A clear submit_plan with neither an answer nor any work gets the one
// planner retry, and the retry's plan is taken.
func TestPlanNeitherAnswerNorWorkRetries(t *testing.T) {
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, `{"clear":true,"report_only":false,"subtasks":[]}`),
		sseToolCall("p2", submitPlanToolName, `{"clear":true,"report_only":false,"subtasks":[{"description":"fix it","verify":["go test ./..."]}]}`))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("runPlanPhase: %v", err)
	}
	if mock.callCount() != 2 || plan == nil || len(plan.Subtasks) != 1 {
		t.Fatalf("calls %d, plan %+v: want the retry's subtask", mock.callCount(), plan)
	}
	if got := lastUserMessage(s); !strings.Contains(got, "neither an answer nor subtasks") {
		t.Errorf("stored corrective = %q", got)
	}
}

// A server that refuses connections is waited for with growing pauses, and the
// call goes through once it listens again; past the patience it is an error.
func TestToolLoopWaitsForARestartingServer(t *testing.T) {
	oldBackoff, oldPatience := transientStreamBackoff, serverDownPatience
	transientStreamBackoff, serverDownPatience = 20*time.Millisecond, 5*time.Second
	defer func() { transientStreamBackoff, serverDownPatience = oldBackoff, oldPatience }()

	mock := newMockLLM(t, sseText("back"))
	defer mock.Close()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ln.Close()
	go func() {
		time.Sleep(150 * time.Millisecond)
		if ln, err := net.Listen("tcp", addr); err == nil {
			go http.Serve(ln, mock.ts.Config.Handler)
			t.Cleanup(func() { ln.Close() })
		}
	}()
	a, s := newTestAgent(t)
	conn := &LLMConnection{Server: "http://" + addr, Model: "m"}
	res, err := a.runToolLoopSeeded(context.Background(), s.ID, conn, []llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0)
	if err != nil || res.Text != "back" {
		t.Fatalf("res=%q err=%v, want the reply once the server listens again", res.Text, err)
	}

	serverDownPatience = 50 * time.Millisecond
	closed, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closed.Close()
	conn.Server = "http://" + closed.Addr().String()
	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, conn, []llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0); err == nil || !strings.Contains(err.Error(), "refused connections") {
		t.Errorf("err = %v, want the give-up after the patience", err)
	}
}

// While the server says it is working, its answer is waited for however long it takes.
// One that reports no work has lost the request, which is then sent again.
func TestToolLoopWaitsWhileTheServerIsBusy(t *testing.T) {
	old, oldBackoff := loadPoll, transientStreamBackoff
	loadPoll, transientStreamBackoff = 20*time.Millisecond, 10*time.Millisecond
	defer func() { loadPoll, transientStreamBackoff = old, oldBackoff }()

	for _, tc := range []struct {
		name, metricsPath string
		working           int
		wantPosts         int32
	}{
		{"busy, behind llama-swap", "/upstream/m/metrics", 2, 1},
		{"busy, asked directly", "/metrics", 2, 1},
		{"idle: the request was lost", "/metrics", 0, 2},
		{"a server that does not tell", "/none", 0, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mock := newMockLLM(t, sseText("here"))
			defer mock.Close()
			var posts atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "POST":
					if posts.Add(1) == 1 {
						io.ReadAll(r.Body)
						select { // ten polls, far past what a quiet server gets
						case <-time.After(10 * loadPoll):
						case <-r.Context().Done():
							return
						}
						r.Body = io.NopCloser(strings.NewReader(`{"messages":[]}`))
					}
					mock.ts.Config.Handler.ServeHTTP(w, r)
				case r.URL.Path == tc.metricsPath:
					fmt.Fprintf(w, "# TYPE llamacpp:requests_processing gauge\nllamacpp:requests_processing %d\nllamacpp:requests_deferred 0\n", tc.working)
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			a, s := newTestAgent(t)
			res, err := a.runToolLoopSeeded(context.Background(), s.ID, &LLMConnection{Server: srv.URL, Model: "m"},
				[]llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0)
			if err != nil || res.Text != "here" {
				t.Fatalf("res=%q err=%v, want the answer", res.Text, err)
			}
			if got := posts.Load(); got != tc.wantPosts {
				t.Errorf("the request was sent %d times, want %d", got, tc.wantPosts)
			}
		})
	}
}

// A step still editing and building at the call cap gets one extension to finish;
// one that did not edit hits the cap as before.
func TestToolLoopExtendsAProductiveStepOnce(t *testing.T) {
	fake := func(name, out string) Tool {
		return fakeTool(name, func(args string) (string, bool) { return out + args, false })
	}
	run := func(editing bool) (toolLoopResult, error, int) {
		var resp []string
		for i := range maxToolLoopIterations {
			switch {
			case editing && i%2 == 0:
				resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), "edit_file", fmt.Sprintf(`{"path":"src/f%d.rs"}`, i)))
			default:
				resp = append(resp, sseToolCall(fmt.Sprintf("c%d", i), "run_command", fmt.Sprintf(`{"command":"cargo build --bin b%d"}`, i)))
			}
		}
		resp = append(resp, sseToolCall("done", respondToolName, `{"message":"page built"}`))
		mock := newMockLLM(t, resp...)
		defer mock.Close()
		a, s := newTestAgent(t)
		withTools(a, fake("edit_file", "file written successfully "), fake("run_command", "exit 0\n\nbuilt "))
		res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(),
			[]llmMessage{{Role: "user", Content: "build the page"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", false, 0)
		return res, err, mock.callCount()
	}
	if res, err, calls := run(true); err != nil || res.Terminal != respondToolName || calls != maxToolLoopIterations+1 {
		t.Errorf("editing step: terminal=%q err=%v calls=%d, want it to finish on the extension", res.Terminal, err, calls)
	}
	if _, err, calls := run(false); err == nil || !strings.Contains(err.Error(), "exceeded") || calls != maxToolLoopIterations {
		t.Errorf("step without edits: err=%v calls=%d, want the cap", err, calls)
	}
}

// A planner that never gets clear is asked at most maxClarifications times; then
// its last plan goes on instead of another round.
func TestPlanClarificationsAreBounded(t *testing.T) {
	unclear := sseToolCall("p", submitPlanToolName, `{"clear":false,"question":"Which one?","choices":["the CLI","the server"]}`)
	var resp []string
	for range maxClarifications + 1 {
		resp = append(resp, unclear)
	}
	a, s, mock := planPhaseAgent(t, resp...)
	answerFirstOption(t, a) // the user picks each clarification's first choice

	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil || plan == nil || plan.Clear {
		t.Fatalf("plan=%+v err=%v, want the last unclear plan", plan, err)
	}
	if got := mock.callCount(); got != maxClarifications+1 {
		t.Errorf("planner calls = %d, want %d", got, maxClarifications+1)
	}
	asked := 0
	for _, m := range s.Messages {
		if m.Role == "user" && m.Content == "User chose: the CLI" {
			asked++
		}
	}
	if asked != maxClarifications {
		t.Errorf("clarifications answered = %d, want %d", asked, maxClarifications)
	}
}

// ctxFull, queued in refusingLLM, answers that call with the server's context-full refusal.
const ctxFull = "\x00context-full"

func refusingLLM(t *testing.T, responses ...string) *mockLLM {
	t.Helper()
	m := &mockLLM{resps: responses, t: t}
	m.ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("refusingLLM: decode request body: %v", err)
		}
		m.mu.Lock()
		m.reqs = append(m.reqs, body)
		m.mu.Unlock()
		switch i := int(m.idx.Add(1)) - 1; {
		case i >= len(m.resps):
			t.Errorf("refusingLLM: unexpected call %d", i+1)
			http.Error(w, "no response queued", http.StatusInternalServerError)
		case m.resps[i] == ctxFull:
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"message":"the request exceeds the available context size","type":"exceed_context_size_error"}}`)
		default:
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, m.resps[i])
		}
	}))
	t.Cleanup(m.ts.Close)
	return m
}

// The server's context-full refusal folds history and retries the call: first
// keeping the turn's recent steps (keepWindowStart), then from the last assistant
// message. Only plan and execute recover; another phase gets the error.
func TestToolLoopFoldsOnContextFull(t *testing.T) {
	setup := func(t *testing.T) (*agent, *Session) {
		a, s := newTestAgent(t)
		s.AddUser("old question")
		s.AddAssistant("old answer")
		s.addNote("Goal: old\nProgress: answered the old question", len(s.Messages))
		s.AddUser("new question")
		s.markTurnStart()
		s.AddAssistant("step one")
		s.AddAssistant("step two")
		// Real prompt sizes, so the first rung keeps both steps.
		s.Messages[3].PromptTokens, s.Messages[4].PromptTokens = 1000, 2000
		return a, s
	}
	assistants := func(req map[string]any) []string {
		var out []string
		msgs, _ := req["messages"].([]any)
		for _, m := range msgs {
			if mm, _ := m.(map[string]any); mm["role"] == "assistant" {
				out = append(out, fmt.Sprint(mm["content"]))
			}
		}
		return out
	}

	a, s := setup(t)
	mock := refusingLLM(t, ctxFull, ctxFull, sseText("done"))
	res, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(), a.buildLLMContext(s), phasePolicy{}, "execute", false, 0)
	if err != nil || res.Text != "done" || mock.callCount() != 3 {
		t.Fatalf("res=%q err=%v calls=%d, want the reply after two folds", res.Text, err, mock.callCount())
	}
	for i, want := range [][]string{{"old answer", "step one", "step two"}, {"step one", "step two"}, {"step two"}} {
		if got := assistants(mock.request(i)); !reflect.DeepEqual(got, want) {
			t.Errorf("call %d sent assistant turns %q, want %q", i, got, want)
		}
	}
	if wire := fmt.Sprint(mock.request(2)["messages"]); !strings.Contains(wire, "answered the old question") || !strings.Contains(wire, "step one") {
		t.Errorf("the retry does not carry the folded turns in its summary:\n%s", wire)
	}

	a, s = setup(t)
	mock = refusingLLM(t, ctxFull)
	_, err = a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(), a.buildLLMContext(s), phasePolicy{}, "document", false, 0)
	if !isContextFull(err) || mock.callCount() != 1 || s.Summary != "" || len(s.Messages) != 5 {
		t.Errorf("document phase: err=%v calls=%d summary=%q messages=%d, want the refusal and no fold", err, mock.callCount(), s.Summary, len(s.Messages))
	}
}

// Red before green: a step that changed a test and code, and ended green, runs its test
// once more without the code change. A test that fails then shows the fault; one that
// still passes fails the step, with the reason the planner gets. The code change is put
// back either way, and a file the user had changed before the step is taken back to the
// user's version, not to git's.
func TestExecutorTestMustFailWithoutTheFix(t *testing.T) {
	for _, tc := range []struct {
		name, test string // the test file the step writes; "" writes none
		reason     string
	}{
		{"the test shows the fault", `test "$(cat src/value.dat)" = 2`, ""},
		{"the test passes without the fix", "true", "red before green failed: `sh tests/check.sh` passes with this step's changes to src/value.dat taken out (its test changes to tests/check.sh kept)"},
		{"no test changed", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			seen := filepath.Join(t.TempDir(), "seen.log")
			writes := map[string]string{"src/value.dat": "2\n"}
			if tc.test != "" {
				writes["tests/check.sh"] = fmt.Sprintf("cat src/value.dat >> %q\n%s\n", seen, tc.test)
			}
			var resp []string
			for path, body := range writes {
				args, _ := json.Marshal(map[string]string{"path": path, "content": body})
				resp = append(resp, sseToolCall("w"+path, "write_file", string(args)))
			}
			resp = append(resp, sseToolCall("t", "run_command", `{"command":"sh tests/check.sh"}`), sseToolCall("r", respondToolName, `{"message":"fixed"}`))
			a, s, _ := planPhaseAgent(t, resp...)
			writeTree(t, s.Cwd, map[string]string{"src/value.dat": "0\n", "tests/check.sh": "true\n", "notes.txt": "mine\n"})
			gitInit(t, s.Cwd)
			writeTree(t, s.Cwd, map[string]string{"src/value.dat": "1\n", "notes.txt": "mine, edited\n"}) // the user's, before the step
			a.tools.add(
				fakeTool("write_file", func(args string) (string, bool) {
					p := parseArgs(args)
					writeTree(t, s.Cwd, map[string]string{p.str("path"): p.str("content")})
					return "written", false
				}),
				fakeTool("run_command", func(string) (string, bool) { return "exit 0\n\nok", false }),
			)

			out := a.runExecutePhase(context.Background(), s.ID, subtask{Description: "make value 2"}, 0, 1)
			if out.Success != (tc.reason == "") || !strings.HasPrefix(out.Reason, tc.reason) {
				t.Errorf("success=%v reason=%q, want reason %q", out.Success, out.Reason, tc.reason)
			}
			for path, want := range map[string]string{"src/value.dat": "2\n", "notes.txt": "mine, edited\n"} {
				if got, _ := os.ReadFile(filepath.Join(s.Cwd, path)); string(got) != want {
					t.Errorf("%s after the step = %q, want %q", path, got, want)
				}
			}
			got, _ := os.ReadFile(seen)
			if want := map[bool]string{true: "1\n", false: ""}[tc.test != ""]; string(got) != want {
				t.Errorf("the check ran the test on value %q, want %q (the user's 1, not git's 0)", got, want)
			}
		})
	}
}

// Only the user starts /spec: a `redo` from an ordinary turn is sent back, and the
// fields that wrote a new spec are gone from the tool.
func TestPlanRedoOutsideTheAuditRetries(t *testing.T) {
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, `{"clear":true,"report_only":false,"redo":["F0.9"],"subtasks":[{"description":"add the mount"}]}`),
		sseToolCall("p2", submitPlanToolName, `{"clear":true,"report_only":false,"subtasks":[{"description":"add the mount"}]}`))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("runPlanPhase: %v", err)
	}
	if mock.callCount() != 2 || plan == nil || len(plan.Redo) != 0 || len(plan.Subtasks) != 1 {
		t.Fatalf("calls %d, plan %+v: want the retry's subtasks", mock.callCount(), plan)
	}
	if got := lastUserMessage(s); !strings.Contains(got, "only inside the /spec redo audit") {
		t.Errorf("stored corrective = %q", got)
	}
	props := submitPlanTool.Def["function"].(map[string]any)["parameters"].(map[string]any)["properties"].(map[string]any)
	for _, gone := range []string{"spec", "spec_dir", "out_dir", "target"} {
		if _, ok := props[gone]; ok {
			t.Errorf("submit_plan still offers %q", gone)
		}
	}
}

// A planner that insists on `redo` in an ordinary turn starts nothing.
func TestOrchestrateIgnoresRedoOutsideTheAudit(t *testing.T) {
	redo := `{"clear":true,"report_only":false,"redo":["F0.9"]}`
	a, s, _ := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, redo),
		sseToolCall("p2", submitPlanToolName, redo),
		sseToolCall("p3", submitPlanToolName, `{"answer":"cannot"}`),
		sseToolCall("p4", submitPlanToolName, `{"answer":"same"}`))
	s.AddUser("make it work")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := s.takeSpecHandoff(); got != "" {
		t.Errorf("handoff = %q, want none", got)
	}
}

func TestOrchestrateAuditHandsOverRedo(t *testing.T) {
	a, s, _ := planPhaseAgent(t, sseToolCall("p1", submitPlanToolName, `{"clear":true,"report_only":false,"redo":["F0.9","F1.2"]}`))
	s.rt.specAudit.Store(true)
	s.AddUser("audit")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := s.takeSpecHandoff(); got != "redo F0.9 F1.2" {
		t.Errorf("handoff = %q", got)
	}
}

// A question asked without buttons still reaches the user, and subtasks beside a
// question are the plan.
func TestPlanQuestionWithoutChoicesReachesTheUser(t *testing.T) {
	const q = "The spec says the mount is read-only; change the spec?"
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, `{"question":"`+q+`"}`),
		sseToolCall("x", respondToolName, `{"message":"must not run"}`))
	s.AddUser("make the mount writable")
	res, err := a.orchestrate(context.Background(), s.ID)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != q {
		t.Errorf("reply = %q, want the question", res.Text)
	}
	if got := mock.callCount(); got != 1 {
		t.Errorf("LLM calls = %d, want the planner's only", got)
	}
}

// /spec verify reports: subtasks are sent back, and if they come again they do not run.
func TestOrchestrateVerifyRunsNoSubtasks(t *testing.T) {
	work := `{"clear":true,"report_only":false,"answer":"one contradiction","subtasks":[{"description":"change it back"}]}`
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p1", submitPlanToolName, work),
		sseToolCall("p2", submitPlanToolName, work))
	s.rt.specVerify.Store(true)
	s.AddUser("verify")
	res, err := a.orchestrate(context.Background(), s.ID)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "one contradiction" || mock.callCount() != 2 {
		t.Errorf("reply %q, %d calls; want the report after one retry", res.Text, mock.callCount())
	}
}

// The executor's word decides, not an exit code: a grep that finds nothing is data.
func TestRespondFailedFailsTheSubtask(t *testing.T) {
	for _, tc := range []struct {
		name, respond string
		cmdFailed     bool
		reason        string
	}{
		{"done", `{"message":"all done"}`, false, ""},
		{"non-zero exit, done", `{"message":"all done"}`, true, ""},
		{"reports failure", `{"message":"the suite stays red","failed":true}`, false, "the executor reports: the suite stays red"},
	} {
		a, s, _ := planPhaseAgent(t,
			sseToolCall("c", "run_command", `{"command":"grep nothing a.go"}`),
			sseToolCall("r", respondToolName, tc.respond))
		a.tools.add(fakeTool("run_command", func(string) (string, bool) { return "exit 1\n", tc.cmdFailed }))
		out := a.runExecutePhase(context.Background(), s.ID, subtask{Description: "x"}, 0, 1)
		if out.Reason != tc.reason || out.Success != (tc.reason == "") {
			t.Errorf("%s: success %v, reason %q", tc.name, out.Success, out.Reason)
		}
	}
}

func TestTrailingEchoComesOffTheTestRun(t *testing.T) {
	for in, want := range map[string]string{
		`just test > /tmp/t.log 2>&1; echo "exit=$?"`: "just test > /tmp/t.log 2>&1",
		"just test":                     "just test",
		"just test; echo a; just build": "just test; echo a; just build",
	} {
		if got := trailingEchoRe.ReplaceAllString(in, ""); got != want {
			t.Errorf("%q -> %q, want %q", in, got, want)
		}
	}
}

// Red-first judges a run by its exit: the recommended echo form is run without the echo, a
// look at the log is no run, and a pipeline cannot tell.
func TestRedFirstReadsTheRealRun(t *testing.T) {
	for _, tc := range []struct {
		name string
		cmds []string
		want string // part of the reason, "" for a pass
	}{
		{"echo form, red without the fix", []string{`sh tests/red.sh; echo "exit=$?"`}, ""},
		{"last look at a log is skipped", []string{"sh tests/ok.sh", "tail -5 /tmp/test.log"}, "red before green failed"},
		{"a sequence is not judged", []string{`sh tests/ok.sh; echo "exit=$?"; git diff --stat`}, ""},
		{"a pipeline is not judged", []string{"sh tests/ok.sh | tail -3"}, ""},
	} {
		dir := gitRepo(t, map[string]string{"src/a.dat": "old\n", "tests/a_test.txt": "old\n", "tests/ok.sh": "true\n", "tests/red.sh": "grep -q fixed src/a.dat\n"})
		a, s := newTestAgent(t)
		s.Cwd = dir
		_, before := dirtyFiles(dir)
		for _, f := range []string{"src/a.dat", "tests/a_test.txt"} {
			if err := os.WriteFile(filepath.Join(dir, f), []byte("fixed\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		var uses []ToolUse
		for _, c := range tc.cmds {
			in, _ := json.Marshal(map[string]string{"command": c})
			uses = append(uses, ToolUse{Name: "run_command", Input: string(in)})
		}
		got := a.testShowsFault(context.Background(), s.ID, dir, before, uses)
		if (tc.want == "") != (got == "") || !strings.Contains(got, tc.want) {
			t.Errorf("%s: reason %q, want %q", tc.name, got, tc.want)
		}
	}
}

// A fix for speed: its test hardly ends without it, and was given ten minutes.
func TestRedFirstStopsARunThatDoesNotEnd(t *testing.T) {
	old := redFirstTimeout
	redFirstTimeout = 300 * time.Millisecond
	defer func() { redFirstTimeout = old }()
	dir := gitRepo(t, map[string]string{"src/a.dat": "old\n", "tests/a_test.txt": "old\n", "tests/slow.sh": "grep -q fixed src/a.dat || sleep 60\n"})
	a, s := newTestAgent(t)
	s.Cwd = dir
	_, before := dirtyFiles(dir)
	writeTree(t, dir, map[string]string{"src/a.dat": "fixed\n", "tests/a_test.txt": "fixed\n"})
	start := time.Now()
	got := a.testShowsFault(context.Background(), s.ID, dir, before, []ToolUse{{Name: "run_command", Input: `{"command":"sh tests/slow.sh"}`, DurationMs: 20}})
	if took := time.Since(start); got != "" || took > 20*time.Second {
		t.Errorf("reason %q after %s, want none soon", got, took)
	}
	if now, _ := os.ReadFile(filepath.Join(dir, "src/a.dat")); string(now) != "fixed\n" {
		t.Errorf("the fix was not put back: %q", now)
	}
}

// From a replay: 8 of 39 submit_plan calls wrapped the plan, one as JSON text cut off at
// the end. Its subtasks were lost and the prose beside it was shown as the answer.
func TestPlanUnwrapsCutOffPlanText(t *testing.T) {
	args, _ := json.Marshal(map[string]string{"plan": `{"clear": true, "subtasks": [{"description": "add count", "verify": ["go test"]}`})
	a, s, mock := planPhaseAgent(t, sseContentThenToolCall("Repo is a small Go CLI.", "p1", submitPlanToolName, string(args)))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatal(err)
	}
	if mock.callCount() != 1 || plan == nil || len(plan.Subtasks) != 1 {
		t.Fatalf("calls %d, plan %+v: want its subtask", mock.callCount(), plan)
	}
}

// A tool parser left the next argument inside `answer`, tag and all.
func TestPlanAnswerDropsALeakedParameter(t *testing.T) {
	args, _ := json.Marshal(map[string]string{"answer": "It cannot be done.\n<parameter=clear>\ntrue"})
	a, s, _ := planPhaseAgent(t, sseToolCall("p1", submitPlanToolName, string(args)),
		sseToolCall("p2", submitPlanToolName, `{"answer":"same"}`))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil || plan == nil || plan.answer != "It cannot be done." {
		t.Fatalf("plan %+v, err %v", plan, err)
	}
}

func TestPlanSubtasksWinOverAQuestion(t *testing.T) {
	a, s, _ := planPhaseAgent(t, sseToolCall("p1", submitPlanToolName, `{"question":"really?","subtasks":[{"description":"do it"}]}`))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil || plan == nil || len(plan.Subtasks) != 1 {
		t.Fatalf("plan %+v, err %v", plan, err)
	}
}

// The nudge quotes the call that repeated and the answer it already gave.
func TestRepeatCorrectiveQuotesTheCall(t *testing.T) {
	b, _ := json.Marshal(map[string]string{"command": "sed -i 's/if (0)/if (n)/' src/cm.cpp; ./sizes"})
	got := repeatCorrective([]repeatedCall{{key: "run_command\x00" + string(b), output: "exit 0\n\nprose.txt 756420 -> 750608"}})
	for _, want := range []string{"`sed -i 's/if (0)/if (n)/' src/cm.cpp; ./sizes`", "prose.txt 756420 -> 750608", "failed: true"} {
		if !strings.Contains(got, want) {
			t.Errorf("corrective lacks %q:\n%s", want, got)
		}
	}
}

// A two-call flip-flop through the tool loop: each call rewrites a file the other
// undoes, so the project changes on every call yet only revisits two states. It is
// caught, and the nudge quotes both members of the cycle.
func TestToolLoopCatchesAFlipFlop(t *testing.T) {
	on := `{"command":"sed -i 's/n/0/' cm.c; ./probe"}`
	off := `{"command":"sed -i 's/0/n/' cm.c; ./sizes"}`
	var resp []string
	for i := 0; i < 8; i++ {
		resp = append(resp, sseToolCall(fmt.Sprintf("f%d", i), "run_command", map[bool]string{true: on, false: off}[i%2 == 0]))
	}
	resp = append(resp, sseToolCall("r", respondToolName, `{"message":"done"}`))
	mock := newMockLLM(t, resp...)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}
	src := filepath.Join(s.Cwd, "cm.c")
	stamp := time.Now()
	a.tools.add(fakeTool("run_command", func(args string) (string, bool) {
		body, out := "if (n) store();\n", "exit 0\n\nprose.txt 756420 -> 750608 (sizes)"
		if strings.Contains(args, "probe") {
			body, out = "if (0) store();\n", "exit 0\n\nlr=32 prose60k=59092 (probe)"
		}
		_ = os.WriteFile(src, []byte(body), 0o644)
		stamp = stamp.Add(time.Second)
		_ = os.Chtimes(src, stamp, stamp)
		return out, false
	}))
	_ = os.WriteFile(src, []byte("if (n) store();\n"), 0o644)
	a.runExecutePhase(context.Background(), s.ID, subtask{Description: "tune it"}, 0, 1)
	var nudge string
	for i := 0; i < mock.callCount(); i++ {
		msgs, _ := mock.request(i)["messages"].([]any)
		for _, m := range msgs {
			if mm, _ := m.(map[string]any); mm["role"] == "user" {
				if c, _ := mm["content"].(string); strings.Contains(c, "going in circles") {
					nudge = c
				}
			}
		}
	}
	if !strings.Contains(nudge, "./probe") || !strings.Contains(nudge, "./sizes") || !strings.Contains(nudge, "back and forth") {
		t.Errorf("the flip-flop got no nudge quoting both calls; last nudge:\n%s", nudge)
	}
}

// A step that stops its own jobs before they finish restarts the same work with new
// job numbers, which the repeat ladder never sees: warned at the second, ended at the
// third, whatever the commands looked like.
func TestToolLoopEndsAStepThatStopsItsOwnJobs(t *testing.T) {
	mock := newMockLLM(t,
		sseToolCall("r1", "run_command", `{"command":"python3 min.py --seed 1"}`),
		sseToolCall("k1", "run_command", `{"command":"kill -TERM -9001; sleep 2; kill -KILL -9001 2>/dev/null; true"}`),
		sseToolCall("r2", "run_command", `{"command":"python3 min.py --seed 2 > /tmp/loc2.log"}`),
		sseToolCall("k2", "run_command", `{"command":"kill -TERM -9002; sleep 2; kill -KILL -9002 2>/dev/null; true"}`),
		sseToolCall("r3", "run_command", `{"command":"python3 min2.py"}`),
		sseToolCall("k3", "run_command", `{"command":"kill -TERM -9003"}`),
		sseToolCall("done", respondToolName, `{"message":"never reached"}`))
	defer mock.Close()
	a, s := newTestAgent(t)
	pid := 9000
	withTools(a, fakeTool("run_command", func(args string) (string, bool) {
		cmd := parseArgs(args).str("command")
		if strings.HasPrefix(cmd, "kill") {
			return "exit 0\n\nstopped", false
		}
		pid++
		a.bgMu.Lock()
		a.bgSeq++
		id := a.bgSeq
		a.bgMu.Unlock()
		a.registerBgJob(&backgroundJob{id: id, sid: s.ID, cmdStr: cmd, pid: pid, started: time.Now(), kind: jobHandedOver})
		return fmt.Sprintf("still running after 2m0s: it continues as background job %d (pid %d)", id, pid), false
	}))
	// Without the limit the respond would wait for the fake jobs, which never exit.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, err := a.runToolLoopSeeded(ctx, s.ID, mock.conn(),
		[]llmMessage{{Role: "user", Content: "find the failing input"}}, phasePolicy{terminals: map[string]bool{respondToolName: true}}, "execute", false, 0)
	if err == nil || !strings.Contains(err.Error(), "stopped 3 of its own jobs before they finished (job 1 after") {
		t.Fatalf("err = %v, want the step ended at the third stopped job", err)
	}
	if got := mock.callCount(); got != 6 {
		t.Errorf("%d model calls, want 6: the step ends after the third stop", got)
	}
	wire := func(i int) string { b, _ := json.Marshal(mock.request(i)["messages"]); return string(b) }
	if w := wire(3); strings.Contains(w, "each restart starts the work over") {
		t.Errorf("warned after one stopped job: %s", w)
	}
	if w := wire(4); !strings.Contains(w, "You stopped job 1 after") || !strings.Contains(w, "job 2 after") {
		t.Errorf("no warning after the second stopped job: %s", w)
	}
}

// Only a kill naming a job's pid counts: not `kill -0`, not a server, not another pid,
// not a job from before the step, not a number inside a heredoc.
func TestJobsStoppedBy(t *testing.T) {
	a, s := newTestAgent(t)
	since := time.Now()
	for _, j := range []*backgroundJob{
		{id: 1, pid: 4101, started: since.Add(time.Second), kind: jobHandedOver},
		{id: 2, pid: 4102, started: since.Add(time.Second), kind: jobServer},
		{id: 3, pid: 4103, started: since.Add(-time.Minute), kind: jobBackground},
		{id: 4, pid: 4104, started: since.Add(time.Second), kind: jobBackground},
	} {
		j.sid = s.ID
		a.registerBgJob(j)
	}
	for _, tc := range []struct {
		cmd  string
		want []int
	}{
		{"kill -TERM -4101; sleep 3; kill -KILL -4101 2>/dev/null; true", []int{1}},
		{"kill 4104 && kill -9 4101", []int{1, 4}},
		{"kill -0 4101 && echo alive", nil},
		{"kill -TERM -4102", nil},
		{"kill -TERM -4103", nil},
		{"kill 999", nil},
		{"echo 4101; ls", nil},
		{"cat <<EOF\nkill 4101\nEOF", nil},
	} {
		var got []int
		for _, j := range a.jobsStoppedBy(s.ID, tc.cmd, since) {
			got = append(got, j.id)
		}
		if fmt.Sprint(got) != fmt.Sprint(tc.want) {
			t.Errorf("%q: stopped %v, want %v", tc.cmd, got, tc.want)
		}
	}
}

// A server that answered every executor call with nothing made every call come
// back empty, and the step failed as "executor exited without calling respond". Two empty
// replies in a row now say what they are; one is a slip the nudge fixes, and prose is the model's.
func TestEmptyRepliesAreNamed(t *testing.T) {
	const generic = "executor exited without calling respond"
	const emptyTwice = "the LLM server returned an empty reply twice in a row: no text and no tool call"
	done := sseToolCall("r1", respondToolName, `{"message":"done"}`)
	cases := []struct {
		name   string
		resps  []string
		reason string
	}{
		{"empty twice", []string{sseText(""), sseText("")}, emptyTwice},
		{"empty once, then the call", []string{sseText(""), done}, ""},
		{"prose twice", []string{sseText("I am done."), sseText("Really done.")}, generic},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			mock := newMockLLM(t, c.resps...)
			defer mock.Close()
			a, s := newTestAgent(t)
			a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}

			out := a.runExecutePhase(context.Background(), s.ID, subtask{Description: "do the thing"}, 0, 1)
			if out.Reason != c.reason {
				t.Errorf("reason = %q, want %q", out.Reason, c.reason)
			}
			// Pointed out, not worked around: no third request.
			if got := mock.callCount(); got != len(c.resps) {
				t.Errorf("%d LLM calls, want %d", got, len(c.resps))
			}
		})
	}
}

// A single check sent as a string is the plan's verify list, with no retry: the
// rejection ended a run, under a corrective that called well-formed JSON invalid.
func TestPlanAcceptsVerifyAsOneString(t *testing.T) {
	a, s, mock := planPhaseAgent(t, sseToolCall("c1", submitPlanToolName,
		`{"subtasks":[{"description":"do the thing","verify":"go build ./..."},{"description":"look","verify":""}]}`))
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil {
		t.Fatalf("runPlanPhase: %v", err)
	}
	if got := mock.callCount(); got != 1 {
		t.Errorf("%d LLM calls, want 1 (no corrective)", got)
	}
	if len(plan.Subtasks) != 2 || len(plan.Subtasks[0].Verify) != 1 || plan.Subtasks[0].Verify[0] != "go build ./..." || len(plan.Subtasks[1].Verify) != 0 {
		t.Fatalf("plan = %+v, want the string as the one verify entry and the empty one dropped", plan)
	}
}

// A field of the wrong kind is named as that, not as invalid JSON.
func TestPlanProblemNamesAWrongFieldType(t *testing.T) {
	var p planResult
	err := json.Unmarshal([]byte(`{"subtasks":[{"description":"x","verify":[1]}]}`), &p)
	if err == nil {
		t.Fatal("a number in verify decoded")
	}
	wrong, corrective := planProblem(toolLoopResult{Terminal: submitPlanToolName}, nil, err, false, false)
	for _, text := range []string{wrong, corrective} {
		if strings.Contains(text, "not valid JSON") || !strings.Contains(text, "verify") || !strings.Contains(text, "number") {
			t.Errorf("does not name the field and what it held: %q", text)
		}
	}
}

// One slip after the corrective used to end the turn; the planner now gets maxPlanCorrectives.
func TestPlanSurvivesRepeatedBadSubmissions(t *testing.T) {
	bad := sseToolCall("c", submitPlanToolName, `{"subtasks":[{"description":5}]}`)
	good := sseToolCall("g", submitPlanToolName, `{"subtasks":[{"description":"do the thing"}]}`)

	a, s, mock := planPhaseAgent(t, bad, bad, bad, good)
	plan, err := a.runPlanPhase(context.Background(), s.ID, "")
	if err != nil || plan == nil || len(plan.Subtasks) != 1 {
		t.Fatalf("plan = %+v, err = %v; want the fourth submission", plan, err)
	}
	if got := mock.callCount(); got != 4 {
		t.Errorf("%d LLM calls, want 4", got)
	}

	a, s, mock = planPhaseAgent(t, bad, bad, bad, bad)
	if _, err := a.runPlanPhase(context.Background(), s.ID, ""); err == nil {
		t.Fatal("four bad submissions in a row still produced a plan")
	}
	if got := mock.callCount(); got != 1+maxPlanCorrectives {
		t.Errorf("%d LLM calls, want %d", got, 1+maxPlanCorrectives)
	}
}

// A step ended by the failed-calls limit said "executor exited without calling respond",
// and the replan read that as the model stopping. It now names the limit and the last failure.
func TestExecuteFailCapIsNamed(t *testing.T) {
	var resps []string
	for i := 0; i < executeFailCap; i++ {
		resps = append(resps, sseToolCall(fmt.Sprintf("e%d", i), "edit_it", fmt.Sprintf(`{"n":%d}`, i)))
	}
	mock := newMockLLM(t, resps...)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}
	a.tools.add(fakeTool("edit_it", func(args string) (string, bool) {
		return "error: old_text not found " + args, true
	}))

	out := a.runExecutePhase(context.Background(), s.ID, subtask{Description: "change a.c"}, 0, 1)
	want := fmt.Sprintf("codehalter stopped the step after %d of its tool calls had failed; the last one: edit_it → error: old_text not found", executeFailCap)
	if !strings.HasPrefix(out.Reason, want) {
		t.Errorf("reason = %q, want it to start with %q", out.Reason, want)
	}
	if got := mock.callCount(); got != executeFailCap {
		t.Errorf("%d LLM calls, want %d", got, executeFailCap)
	}
}

// Every phase reasons: the executor and the documentation pass go out as the planner
// does, with the entry's one sampler, nothing appended to the messages and no template
// switch. So a turn has one prompt rendering, and a server's cache is never asked for two.
func TestEveryPhaseSendsTheSameRendering(t *testing.T) {
	a, s, mock := planPhaseAgent(t,
		sseToolCall("p", submitPlanToolName, `{"clear":true,"subtasks":[{"description":"do the thing"}]}`),
		sseToolCall("x", "touch", `{}`),
		sseToolCall("r", respondToolName, `{"message":"done"}`),
		sseToolCall("c", submitPlanToolName, `{"answer":"done"}`),
		sseText("nothing to document"))
	a.settings.LLM[0].Params = map[string]any{"temperature": 1.0}
	a.tools.add(fakeTool("touch", func(string) (string, bool) {
		return "ok", os.WriteFile(filepath.Join(s.Cwd, "f.txt"), []byte("x"), 0o644) != nil
	}))
	s.AddUser("do the thing")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if mock.callCount() < 3 {
		t.Fatalf("%d model calls, want the plan and the step at least", mock.callCount())
	}
	for i := 0; i < mock.callCount(); i++ {
		req := mock.request(i)
		if req["temperature"] != 1.0 {
			t.Errorf("call %d: temperature = %v, want the entry's one sampler (1.0)", i, req["temperature"])
		}
		if req["continue_final_message"] != nil || req["chat_template_kwargs"] != nil {
			t.Errorf("call %d asks for another rendering: continue_final_message=%v chat_template_kwargs=%v", i, req["continue_final_message"], req["chat_template_kwargs"])
		}
		msgs := req["messages"].([]any)
		if last := msgs[len(msgs)-1].(map[string]any); last["role"] == "assistant" && strings.Contains(fmt.Sprint(last["content"]), "</think>") {
			t.Errorf("call %d ends on a closed think block: %v", i, last)
		}
	}
}
