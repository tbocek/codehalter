package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// Only a full context or an idle session shortens the history: whatever a turn goes through, every
// request starts with the messages of the one before it, byte for byte.
func TestATurnNeverShortensTheHistory(t *testing.T) {
	var resps []string
	probes := func(id string) {
		for i := range 30 {
			resps = append(resps, sseToolCallUsing(fmt.Sprint(id, i), "probe", fmt.Sprintf(`{"n":"%s %d"}`, id, i), 10_000+5_000*i))
		}
	}
	plan := func(id, desc string) string {
		return sseToolCall(id, submitPlanToolName, `{"clear":true,"check":"none","subtasks":[{"description":"`+desc+`"}]}`)
	}
	resps = append(resps, sseToolCall("p1", submitPlanToolName, `{"clear":true,"check":"none","subtasks":[{"description":"write the coder"},{"description":"tune it"}]}`))
	probes("long finished step ")
	resps = append(resps, sseToolCall("r1", respondToolName, `{"message":"coder written"}`))
	probes("long failed step ")
	resps = append(resps, sseToolCall("r2", respondToolName, `{"message":"toggled the flag back and forth","failed":true}`),
		plan("p2", "tune it another way"), sseToolCall("x", "probe", `{"n":"before the new plan"}`), plan("p3", "store the distance"),
		sseToolCall("r3", respondToolName, `{"message":"stored"}`))
	a, s, mock := planPhaseAgent(t, resps...)
	a.tools.add(fakeTool("probe", func(args string) (string, bool) { return "probe output " + strings.Repeat(args+" ", 20), false }))
	s.AddUser("write and tune the coder")
	if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
		t.Fatal(err)
	}
	if got := mock.callCount(); got != len(resps) {
		t.Fatalf("%d model calls, want %d", got, len(resps))
	}
	wire := func(i int) []any { return mock.request(i)["messages"].([]any) }
	text := func(m any) string { b, _ := json.Marshal(m); return string(b) }
	for i := 1; i < len(resps); i++ {
		was, now := wire(i-1), wire(i)
		if len(now) < len(was) {
			t.Fatalf("request %d has %d messages, the one before it %d", i, len(now), len(was))
		}
		for k := range was {
			if text(was[k]) != text(now[k]) {
				t.Fatalf("request %d changed message %d, so the cache is lost from there:\n was %s\n now %s", i, k, text(was[k]), text(now[k]))
			}
		}
	}
}
