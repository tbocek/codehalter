package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// An in-flight llmStream releases on the channel it acquired, so an unchanged
// reload must not swap it.
func TestBuildConnSemsIdempotent(t *testing.T) {
	a := &agent{settings: Settings{LLM: []LLMConnection{{Server: "s", Model: "m"}}}}
	a.buildConnSems()
	first := a.connSems[0]

	a.buildConnSems() // same shape → must reuse the same channel
	if a.connSems[0] != first {
		t.Fatal("buildConnSems swapped the channel on an unchanged reload: would orphan in-flight permits")
	}

	v := cap(first) + 3
	a.settings.LLM[0].Parallel = &v
	a.buildConnSems()
	if a.connSems[0] == first || cap(a.connSems[0]) != cap(first)+3 {
		t.Errorf("cap change should rebuild: got cap %d, want %d", cap(a.connSems[0]), cap(first)+3)
	}
}

// Only meaningful under -race.
func TestCfgConcurrentReloadAndRead(t *testing.T) {
	a, _ := newTestAgent(t)
	reload := func(p int) {
		a.cfgMu.Lock()
		a.settings = Settings{LLM: []LLMConnection{
			{Server: "http://a", Model: "m0", Parallel: ptr(p)},
			{Server: "http://b", Model: "m1", Parallel: ptr(1)},
		}}
		a.buildConnSems()
		a.cfgMu.Unlock()
	}
	reload(2)

	var wg sync.WaitGroup
	stop := make(chan struct{})

	wg.Add(1)
	go func() { // writer: prepare reloading settings repeatedly
		defer wg.Done()
		for i := 0; ; i++ {
			select {
			case <-stop:
				return
			default:
				reload((i % 3) + 1)
			}
		}
	}()

	for r := 0; r < 4; r++ { // readers: background conn resolution
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_ = a.connForBackgroundLLM()
					_ = a.connFor("execute")
				}
			}
		}()
	}

	time.Sleep(50 * time.Millisecond)
	close(stop)
	wg.Wait()
}

// A 400 is a full context only when the body says so.
func TestIsContextFull(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"llama.cpp overflow", &llmHTTPError{Status: 400, Body: "request (262314 tokens) exceeds the available context size (262144 tokens), try increasing it"}, true},
		{"llama.cpp structured type", &llmHTTPError{Status: 400, Type: "exceed_context_size_error", Body: "n/a"}, true},
		{"halogen: prompt + max_tokens over the window", &llmHTTPError{Status: 400, Body: "max_tokens 32768 does not fit: prompt is 255003 tokens and the context is 262144, leaving room for 7141"}, true},
		{"vLLM / OpenAI wording", &llmHTTPError{Status: 400, Body: "This model's maximum context length is 8192 tokens. However, you requested 9000 tokens"}, true},
		{"vLLM 0.20 wording", &llmHTTPError{Status: 400, Body: "This model's maximum context length is 128000 tokens. However, you requested 65535 output tokens and your prompt contains at least 62466 input tokens, for a total of at least 128001 tokens."}, true},
		{"vLLM: a budget over the whole window", &llmHTTPError{Status: 400, Body: "max_tokens=300000 cannot be greater than max_total_tokens=262144. Please request fewer output tokens."}, false},
		{"halogen 0.18.4: prompt over the window", &llmHTTPError{Status: 400, Body: "the prompt does not fit: it is 270000 tokens"}, true},
		{"halogen: a budget over its cap", &llmHTTPError{Status: 400, Body: "max_tokens 131072 exceeds this server's cap of 65536"}, false},
		{"SGLang input", &llmHTTPError{Status: 400, Body: "The input (270000 tokens) is longer than the model's context length (262144 tokens)."}, true},
		{"SGLang input + completion", &llmHTTPError{Status: 400, Body: "Requested token count exceeds the model's maximum context length of 262144 tokens. You requested a total of 270000 tokens"}, true},
		{"TGI total", &llmHTTPError{Status: 422, Body: "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 8192. Given: 8000 `inputs` tokens and 1024 `max_new_tokens`"}, true},
		{"TGI input", &llmHTTPError{Status: 422, Body: "Input validation error: `inputs` must have less than 8192 tokens. Given: 9000"}, true},
		{"422 for something else", &llmHTTPError{Status: 422, Body: "Input validation error: `temperature` must be strictly positive"}, false},
		{"413", &llmHTTPError{Status: 413, Body: "payload too large"}, true},
		{"ceiling truncation", errContextCeiling, true},
		{"llama.cpp cannot continue", &llmHTTPError{Status: 400, Body: "Cannot continue an assistant message that contains tool calls."}, false},
		{"halogen prefill shape", &llmHTTPError{Status: 400, Body: "continue_final_message cannot be combined with a forced tool choice: one resumes the assistant turn already in the history, the other starts a new call"}, false},
		{"500 mentioning context", &llmHTTPError{Status: 500, Body: "context size"}, false},
		{"bare 400, no reason given", &llmHTTPError{Status: 400}, false},
		{"500 error", &llmHTTPError{Status: 500, Body: "boom"}, false},
		{"wrapped ceiling", fmt.Errorf("ceiling: %w", errContextCeiling), true},
		{"transport", errors.New("dial tcp: connection refused"), false},
		{"nil", nil, false},
		// Halogen refuses a request over its picture limit in the stream.
		{"halogen picture limit", &llmStreamError{Msg: "the engine refused this request: IMG count outside 0..64"}, true},
		{"another in-stream refusal", &llmStreamError{Msg: "the engine refused this request: bad grammar"}, false},
	} {
		if got := isContextFull(tc.err); got != tc.want {
			t.Errorf("%s: isContextFull = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// BELOW the cap is the n_ctx ceiling; AT the cap, reasoning or content, is a cap hit.
func TestFinishLengthClassification(t *testing.T) {
	run := func(sse string) error {
		t.Helper()
		mock := newMockLLM(t, sse)
		defer mock.Close()
		a, _ := newTestAgent(t)
		a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}
		a.mainSlotTokens.Store(85248)
		conn := a.connFor("thinking")
		if conn == nil {
			t.Fatalf("connFor returned nil")
		}
		_, _, _, err := a.llmStream(context.Background(), "", conn, []llmMessage{{Role: "user", Content: "go"}}, nil, nil, nil, nil)
		return err
	}

	var ce *capHitError
	if err := run(sseTruncated("thinking", 82393, 2854)); err == nil || !isContextFull(err) || errors.As(err, &ce) {
		t.Errorf("below-cap truncation should be a context ceiling, got: %v", err)
	}
	// completion_tokens omitted, but prompt+max_tokens overruns n_ctx: still the ceiling.
	if err := run(sseTruncated("thinking", 80000, 0)); err == nil || !isContextFull(err) {
		t.Errorf("no-room truncation with unreported completion should be a ceiling, got: %v", err)
	}
	for name, sse := range map[string]string{
		"reasoning only": sseTruncated("thinking", 1000, defaultMaxTokens),
		"content":        sseTruncatedContent("verbose output", 1000, defaultMaxTokens),
	} {
		err := run(sse)
		if !errors.As(err, &ce) || isContextFull(err) {
			t.Errorf("%s at the cap should be a cap hit, got: %v", name, err)
		} else if ce.Cap != defaultMaxTokens {
			t.Errorf("%s: capHitError.Cap = %d, want %d", name, ce.Cap, defaultMaxTokens)
		}
	}
}

// llama.cpp sends reasoning_content, vLLM sends reasoning.
func TestReasoningArrivesUnderEitherSpelling(t *testing.T) {
	sse := func(field string) string {
		c, _ := json.Marshal(map[string]any{"choices": []map[string]any{{
			"delta": map[string]any{field: "weighing the options"},
		}}})
		return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", c)
	}
	for _, field := range []string{"reasoning_content", "reasoning"} {
		mock := newMockLLM(t, sse(field))
		a, _ := newTestAgent(t)
		a.settings = Settings{LLM: []LLMConnection{{Server: mock.ts.URL, Model: "m"}}}
		conn := a.connFor("thinking")
		if conn == nil {
			mock.Close()
			t.Fatalf("%s: connFor returned nil", field)
		}
		var streamed strings.Builder
		_, _, reasoning, err := a.llmStream(context.Background(), "", conn,
			[]llmMessage{{Role: "user", Content: "go"}}, nil, nil,
			func(s string) { streamed.WriteString(s) }, nil)
		mock.Close()
		if err != nil {
			t.Fatalf("%s: %v", field, err)
		}
		if reasoning != "weighing the options" {
			t.Errorf("%s: accumulated reasoning = %q, want it kept", field, reasoning)
		}
		if streamed.String() != "weighing the options" {
			t.Errorf("%s: streamed to the thought channel = %q, want it forwarded", field, streamed.String())
		}
	}
}

func TestIsTransientStreamError(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want bool
	}{
		{"io.EOF", io.EOF, true},
		{"unexpected EOF", io.ErrUnexpectedEOF, true},
		{"wrapped SSE EOF", fmt.Errorf("reading SSE stream: %w", io.ErrUnexpectedEOF), true},
		{"connection reset string", errors.New(`Post "http://x": read: connection reset by peer`), true},
		{"broken pipe string", errors.New("write: broken pipe"), true},
		{"net error", &net.OpError{Op: "read", Err: errors.New("reset")}, true},
		{"context canceled", context.Canceled, false},
		{"user cancelled", errUserCancelled, false},
		{"deadline exceeded", context.DeadlineExceeded, false},
		{"clean LLM error", errors.New("model returned no plan"), false},
		{"nil", nil, false},
	}
	for _, c := range cases {
		if got := isTransientStreamError(c.err); got != c.want {
			t.Errorf("%s: isTransientStreamError=%v, want %v", c.name, got, c.want)
		}
	}
}

func TestThinkingOn(t *testing.T) {
	cases := []struct {
		name string
		body map[string]any
		want bool
	}{
		{"no kwargs", map[string]any{}, true},
		{"empty kwargs", map[string]any{"chat_template_kwargs": map[string]any{}}, true},
		{"enabled", map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": true}}, true},
		{"disabled", map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}, false},
	}
	for _, c := range cases {
		if got := thinkingOn(c.body); got != c.want {
			t.Errorf("%s: thinkingOn=%v, want %v", c.name, got, c.want)
		}
	}
}

// The turn stats count only evaluated prompt tokens; a warm call counts nothing.
func TestLLMStreamRecordsTurnStats(t *testing.T) {
	frames := func(extra map[string]any) string {
		text, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"content": "ok"}}}})
		tail := map[string]any{"choices": []any{}}
		maps.Copy(tail, extra)
		stats, _ := json.Marshal(tail)
		return fmt.Sprintf("data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", text, stats)
	}
	usage := func(cached int) map[string]any {
		u := map[string]any{"prompt_tokens": 1000, "completion_tokens": 20}
		if cached >= 0 {
			u["prompt_tokens_details"] = map[string]any{"cached_tokens": cached}
		}
		return map[string]any{"usage": u}
	}
	for _, c := range []struct {
		name           string
		sse            string
		warm           bool
		wantEvaluated  int
		wantCompletion int
		wantCacheSplit bool
	}{
		{"usage cached_tokens: evaluated is the rest", frames(usage(900)), false, 100, 20, true},
		{"timings win over usage", frames(map[string]any{
			"usage":   usage(900)["usage"],
			"timings": map[string]any{"prompt_n": 50, "cache_n": 950},
		}), false, 50, 20, true},
		{"no cache split reported", frames(usage(-1)), false, 0, 20, false},
		{"a warm call counts nothing", frames(usage(900)), true, 0, 0, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			mock := newMockLLM(t, c.sse)
			defer mock.Close()
			a, s := newTestAgent(t)
			s.startTurn(time.Now())
			conn := mock.conn("execute")
			conn.noTurnStats = c.warm
			if _, _, _, err := a.llmStream(context.Background(), s.ID, conn, []llmMessage{{Role: "user", Content: "hi"}}, nil, nil, nil, nil); err != nil {
				t.Fatalf("llmStream: %v", err)
			}
			r := s.turnStats()
			if r.evaluatedPrompt != c.wantEvaluated || r.completion != c.wantCompletion || r.haveServerCache != c.wantCacheSplit {
				t.Errorf("evaluated=%d completion=%d cacheSplit=%v, want %d %d %v",
					r.evaluatedPrompt, r.completion, r.haveServerCache, c.wantEvaluated, c.wantCompletion, c.wantCacheSplit)
			}
		})
	}
}

// Fires once per Server+Model, and only for a user-set enable_thinking=false.
func TestWarnsWhenServerIgnoresThinkingOff(t *testing.T) {
	reasoned, _ := json.Marshal(map[string]any{"choices": []map[string]any{{
		"delta": map[string]any{"reasoning_content": "still thinking about it"},
	}}})
	sseReasoned := fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", reasoned)

	warned := func(t *testing.T, role, body string) bool {
		t.Helper()
		mock := newMockLLM(t, body)
		defer mock.Close()
		a, s := newTestAgent(t)
		// "execute" stands for an entry whose own params turn reasoning off; "thinking" for one that does not.
		entry := LLMConnection{Server: mock.ts.URL, Model: "m"}
		if role == "execute" {
			entry.Params = map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}
		}
		a.settings = Settings{LLM: []LLMConnection{entry}}
		conn := a.connFor(role)
		if conn == nil {
			t.Fatalf("connFor(%s) returned nil", role)
		}
		if _, _, _, err := a.llmStream(context.Background(), s.ID, conn,
			[]llmMessage{{Role: "user", Content: "go"}}, nil, nil, nil, nil); err != nil {
			t.Fatalf("llmStream(%s): %v", role, err)
		}
		_, seen := a.ctkIgnored.Load(conn.Server + "\x00" + conn.Model)
		return seen
	}

	// execute carries enable_thinking=false, and the server reasoned regardless.
	if !warned(t, "execute", sseReasoned) {
		t.Error("server ignored enable_thinking=false and nothing was reported")
	}
	// thinking asked for no such thing, so reasoning is exactly what was ordered.
	if warned(t, "thinking", sseReasoned) {
		t.Error("warned about reasoning on the role that requested it")
	}
	if warned(t, "execute", sseText("done")) {
		t.Error("warned although the server produced no reasoning")
	}
}

func TestRejectedChatTemplateKwargsNamesTheSetting(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"Unrecognized request argument supplied: chat_template_kwargs"}}`, http.StatusBadRequest)
	}))
	defer ts.Close()

	a, s := newTestAgent(t)
	a.settings = Settings{LLM: []LLMConnection{{Server: ts.URL, Model: "gpt-x",
		Params: map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}}}}
	conn := a.connFor("execute")
	if conn == nil {
		t.Fatal("connFor returned nil")
	}
	_, _, _, err := a.llmStream(context.Background(), s.ID, conn,
		[]llmMessage{{Role: "user", Content: "go"}}, nil, nil, nil, nil)
	if err == nil {
		t.Fatal("a 400 should be an error")
	}
	if !strings.Contains(err.Error(), "Remove it from params") {
		t.Errorf("rejection error does not say where the field came from:\n%v", err)
	}
}

func TestLLMStreamParsesTextAndTools(t *testing.T) {
	var b strings.Builder
	c1, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"content": "Hello "},
		}},
	})
	fmt.Fprintf(&b, "data: %s\n\n", c1)
	c2, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"content": "world"},
		}},
	})
	fmt.Fprintf(&b, "data: %s\n\n", c2)
	c3, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"tool_calls": []map[string]any{{
					"id":       "call_1",
					"type":     "function",
					"function": map[string]any{"name": "read_file", "arguments": `{"pa`},
				}},
			},
		}},
	})
	fmt.Fprintf(&b, "data: %s\n\n", c3)
	// No id: appends to the last call.
	c4, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"tool_calls": []map[string]any{{
					"function": map[string]any{"arguments": `th":"x.go"}`},
				}},
			},
		}},
	})
	fmt.Fprintf(&b, "data: %s\n\n", c4)
	b.WriteString("data: [DONE]\n\n")

	mock := newMockLLM(t, b.String())
	defer mock.Close()

	a := &agent{}
	var collected strings.Builder
	text, calls, _, err := a.llmStream(
		context.Background(),
		"", // unscoped: no session log
		mock.conn("execute"),
		[]llmMessage{{Role: "user", Content: "hi"}},
		nil,
		func(tok string) { collected.WriteString(tok) },
		nil,
		nil,
	)
	if err != nil {
		t.Fatalf("llmStream: %v", err)
	}
	if text != "Hello world" {
		t.Errorf("text: got %q, want %q", text, "Hello world")
	}
	if collected.String() != "Hello world" {
		t.Errorf("onToken: got %q, want %q", collected.String(), "Hello world")
	}
	if len(calls) != 1 {
		t.Fatalf("calls: got %d, want 1", len(calls))
	}
	if calls[0].Function.Name != "read_file" {
		t.Errorf("tool name: got %q", calls[0].Function.Name)
	}
	if calls[0].Function.Arguments != `{"path":"x.go"}` {
		t.Errorf("tool args: got %q", calls[0].Function.Arguments)
	}
}

// An {"error":…} chunk under HTTP 200 must raise the server's message, not read as empty.
func TestLLMStreamSurfacesInStreamError(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{
			name: "nested openai shape",
			body: `data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}` + "\n\n" +
				`data: {"error":{"message":"The number of tokens to keep from the initial prompt is greater than the context length"}}` + "\n\n" +
				"data: [DONE]\n\n",
		},
		{
			name: "bare top-level message",
			body: `data: {"message":"The number of tokens to keep from the initial prompt is greater than the context length"}` + "\n\n" +
				"data: [DONE]\n\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mock := newMockLLM(t, tc.body)
			defer mock.Close()

			a := &agent{}
			_, _, _, err := a.llmStream(
				context.Background(), "", mock.conn("execute"),
				[]llmMessage{{Role: "user", Content: "hi"}}, nil, nil, nil, nil,
			)
			if err == nil {
				t.Fatal("llmStream: got nil error, want the in-stream error surfaced")
			}
			if !strings.Contains(err.Error(), "greater than the context length") {
				t.Errorf("error must carry the server's message verbatim, got: %v", err)
			}
			if !strings.Contains(err.Error(), "mid-stream") {
				t.Errorf("error should be framed as a mid-stream failure, got: %v", err)
			}
		})
	}
}

func TestRequestLogDelta(t *testing.T) {
	first := []byte(`{"max_tokens":8192,"messages":[{"role":"user","content":"hi"}]}`)
	if got := requestLogDelta(nil, first); got != string(first) {
		t.Errorf("first request logged as %q", got)
	}
	// A new wrapper over the same messages plus one is not a lost prefix.
	second := []byte(`{"chat_template_kwargs":{"enable_thinking":false},"max_tokens":16384,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}`)
	got := requestLogDelta(first, second)
	if !strings.HasPrefix(got, `{"chat_template_kwargs":{"enable_thinking":false},"max_tokens":16384,`+requestLogSame+"42 of ") ||
		!strings.HasSuffix(got, `,{"role":"assistant","content":"yo"}]}`) || strings.Contains(got, "ONLY") {
		t.Errorf("appended request logged as %q", got)
	}
	changed := []byte(`{"max_tokens":8192,"messages":[{"role":"system","content":"new"}]}`)
	if got := requestLogDelta(second, changed); !strings.Contains(got, "ONLY: a change this early") {
		t.Errorf("an early change was not called out: %q", got)
	}
}

// Every foreground call reports its context use and speeds at once: a /spec loop is one
// turn that runs for hours, and the status line showed a number from before it.
func TestEveryCallReportsUsageAndSpeeds(t *testing.T) {
	a, s, br, _ := elicitingAgent(t)
	a.mainSlotTokens.Store(262144)
	a.recordStreamStats(s.ID, "llm[0]", &LLMConnection{}, &streamResult{promptTokens: 50000, completionTokens: 1020, evaluatedTokens: 1624, cachedTokens: 48376, serverPromptMs: 2000, serverGenMs: 20000})
	got := make(chan string, 1)
	go func() {
		for {
			line, err := br.ReadString('\n')
			if err != nil {
				return
			}
			if strings.Contains(line, "usage_update") {
				got <- line
				return
			}
		}
	}()
	select {
	case line := <-got:
		var msg struct {
			Params struct {
				Update usageUpdate `json:"update"`
			} `json:"params"`
		}
		if err := json.Unmarshal([]byte(line), &msg); err != nil {
			t.Fatal(err)
		}
		u := msg.Params.Update
		if u.Used != 50000 || u.Size != 262144 || u.Meta == nil || u.Meta.PromptPerSec != 812 || u.Meta.GenPerSec != 51 {
			t.Errorf("first usage update = %+v %+v, want the foreground call's 50000/262144 at 812 pp/s and 51 tg/s", u, u.Meta)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no usage update")
	}
}

// The startup lines name an entry by the slots the request lines use.
func TestSlotLabel(t *testing.T) {
	s := Settings{LLM: []LLMConnection{{Parallel: ptr(4)}, {Parallel: ptr(1)}, {Parallel: ptr(2)}}}
	var got []string
	for i := range s.LLM {
		got = append(got, s.slotLabel(i))
	}
	if want := "llm[0-3] llm[4] llm[5-6]"; strings.Join(got, " ") != want {
		t.Errorf("labels = %v, want %s", got, want)
	}
}

// Background work (turn notes, summary folds) runs on the session's own entry, so it
// extends the cached conversation. Slot is the display index: on an entry with two or
// more slots it shows as llm[1].
func TestBackgroundWorkRunsOnTheOneEntry(t *testing.T) {
	for _, c := range []struct {
		parallel, wantSlot int
	}{{1, 0}, {2, 1}, {4, 1}} {
		a := &agent{settings: Settings{LLM: []LLMConnection{{Server: "u", Model: "m", Parallel: ptr(c.parallel)}}}}
		a.buildConnSems()
		if bg := a.connForBackgroundLLM(); bg == nil || bg.Server != "u" || bg.Slot != c.wantSlot {
			t.Errorf("parallel=%d: got %+v, want server u slot %d", c.parallel, bg, c.wantSlot)
		}
	}
}

// A settings file with further [[llm]] entries still loads: only the first is used, and
// the count of the rest is kept for the start-up notice.
func TestOnlyTheFirstLLMEntryIsUsed(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.toml")
	cfg := "[[llm]]\nserver = \"http://a\"\nmodel = \"m\"\nparams = { temperature = 1.0 }\nparams_thinking = { temperature = 0.9 }\nparams_execute = { temperature = 0.7 }\nthinking_off = \"enable_thinking\"\n\n" +
		"[[llm]]\nserver = \"http://b\"\nmodel = \"s\"\npurpose = \"summary\"\nparams_execute = { temperature = 0.7 }\n"
	if err := os.WriteFile(path, []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := decodeSettings(path)
	if err != nil {
		t.Fatal(err)
	}
	// The keys of an older file are named for the start-up banner, not read.
	if want := []string{"params_execute", "params_thinking", "purpose", "thinking_off"}; !slices.Equal(s.retired, want) {
		t.Errorf("retired keys = %v, want %v", s.retired, want)
	}
	if len(s.LLM) != 1 || s.LLM[0].Server != "http://a" || s.ignoredLLM != 1 {
		t.Fatalf("got %d entries (first %q), %d ignored; want the first entry alone and 1 ignored", len(s.LLM), s.LLM[0].Server, s.ignoredLLM)
	}
	for _, role := range []string{"thinking", "execute"} {
		if got := s.ConnAt(0, role).ExtraBody["temperature"]; got != 1.0 {
			t.Errorf("%s: temperature = %v, want the entry's one sampler (1.0)", role, got)
		}
	}
}
