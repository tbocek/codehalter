package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func sseThinkToolCall(thinking, id, name, args string) string {
	c, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"reasoning_content": thinking}}}})
	return fmt.Sprintf("data: %s\n\n", c) + sseToolCall(id, name, args)
}

// sentMessages are the request's messages as sent, each as its JSON.
func sentMessages(t *testing.T, req map[string]any) []string {
	t.Helper()
	var out []string
	msgs, _ := req["messages"].([]any)
	for _, m := range msgs {
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, string(b))
	}
	return out
}

// The server has the reply in its cache as the model wrote it, thinking first: the next request must
// carry it, and a history rebuilt from the session file must send the same bytes.
func TestThinkingGoesBack(t *testing.T) {
	const thinking = "Two passes.\n\nFirst \"<count>\", then place.\n"
	mock := newMockLLM(t,
		sseThinkToolCall(thinking, "c1", "probe_thinking", `{"n":1}`),
		sseText("done"),
	)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.tools.add(fakeTool("probe_thinking", func(string) (string, bool) { return "ok", false }))
	s.AddUser("go")
	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(), a.buildLLMContext(s), phasePolicy{}, "execute", false, 0); err != nil {
		t.Fatal(err)
	}
	sent := sentMessages(t, mock.request(1))
	reply, _ := mock.request(1)["messages"].([]any)[len(sent)-2].(map[string]any)
	if reply["role"] != "assistant" || reply["reasoning_content"] != thinking {
		t.Fatalf("the reply went back without its thinking: %v", reply)
	}

	loaded, err := loadSession(s.Cwd, s.ID)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(map[string]any{"messages": a.buildLLMContext(loaded)})
	var again map[string]any
	if err := json.Unmarshal(b, &again); err != nil {
		t.Fatal(err)
	}
	for i, m := range sentMessages(t, again)[:len(sent)] {
		if m != sent[i] {
			t.Errorf("message %d after a reload:\n%s\nsent before:\n%s", i, m, sent[i])
		}
	}
}

// A reply cut off at the limit had thought for minutes: the next one goes on from it.
func TestCutOffThinkingGoesBack(t *testing.T) {
	mock := newMockLLM(t,
		sseTruncated("a design of many parts", 1000, defaultMaxTokens),
		sseText("done"),
	)
	defer mock.Close()
	a, s := newTestAgent(t)
	a.mainSlotTokens.Store(85248)
	if _, err := a.runToolLoopSeeded(context.Background(), s.ID, mock.conn(), []llmMessage{{Role: "user", Content: "go"}}, phasePolicy{}, "execute", false, 0); err != nil {
		t.Fatal(err)
	}
	m := sentMessages(t, mock.request(1))
	if len(m) != 3 || !strings.Contains(m[1], `"reasoning_content":"a design of many parts"`) || !strings.Contains(m[2], "do not start again") {
		t.Errorf("second request = %v, want the request, the thinking so far and the nudge", m)
	}
	if got := s.Messages[len(s.Messages)-3]; got.Role != "assistant" || got.Thinking != "a design of many parts" {
		t.Errorf("the session does not hold the cut-off thinking: %+v", got)
	}
}

// Thinking that is kept makes the prompt longer, but a step is folded into notes for its
// transcript: counted with it, one long thought would be thrown away right after it was had.
func TestStepSpanLeavesThinkingOut(t *testing.T) {
	s := &Session{Messages: []Message{
		{Role: "user", Content: "EXECUTION phase: go"},
		{Role: "assistant", Thinking: strings.Repeat("abcd", 30_000), PromptTokens: 1_000, ToolUses: []ToolUse{{Name: "x"}}},
		{Role: "assistant", Thinking: "short", PromptTokens: 33_000, ToolUses: []ToolUse{{Name: "x"}}},
	}}
	if from, calls, first, last := s.stepSpan(); from != 1 || calls != 2 || first != 1_000 || last != 3_000 {
		t.Errorf("stepSpan = %d, %d, %d, %d; want 1, 2, 1000, 3000", from, calls, first, last)
	}
}

// A server that does not know the field must not end the turn: it is asked again without it.
func TestThinkingRefusedByTheServer(t *testing.T) {
	var bodies []string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		if strings.Contains(string(b), "reasoning_content") {
			http.Error(w, `{"error":{"message":"messages.1: property 'reasoning_content' is unsupported"}}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sseText("done")))
	}))
	defer ts.Close()
	a, s := newTestAgent(t)
	conn := &LLMConnection{Server: ts.URL, Model: "m"}
	msgs := []llmMessage{{Role: "user", Content: "go"}, {Role: "assistant", Content: "hm", Thinking: "a design"}, {Role: "user", Content: "on"}}
	for range 2 {
		text, _, _, err := a.llmStream(context.Background(), s.ID, conn, msgs, nil, nil, nil, nil)
		if err != nil || text != "done" {
			t.Fatalf("text %q, err %v; want the reply to the request without thinking", text, err)
		}
	}
	if len(bodies) != 3 || msgs[1].Thinking == "" {
		t.Errorf("%d requests, thinking in the caller's messages %q; want 3 (refused, again without, then without at once) and the caller's kept", len(bodies), msgs[1].Thinking)
	}
}
