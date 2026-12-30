package main

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// httpClient serves the LLM calls, the probes and the update check. It has no limit of its own:
// a generation streams unbounded until ctx cancel, a llama.cpp router answers /props?model= only
// once the model has loaded (minutes), and the wait for a first byte is postChat's.
var httpClient = func() *http.Client {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.Proxy = nil
	return &http.Client{Transport: t}
}()

// request is a request to the entry's server, with the headers every one of them carries.
func (c *LLMConnection) request(ctx context.Context, method, path string, body io.Reader) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, c.endpoint(path), body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", userAgent())
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	return req, nil
}

type llmMessage struct {
	Role       string     `json:"role"`
	Content    any        `json:"content"`
	ToolCalls  []toolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	// Thinking goes back as the model wrote it. The server holds it in its cache, so without it
	// the cache ends where the reply began, and the model works out again what it had worked out.
	Thinking string `json:"reasoning_content,omitempty"`
}

type toolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type sseChunk struct {
	Choices []struct {
		Delta struct {
			Content   string     `json:"content"`
			ToolCalls []toolCall `json:"tool_calls"`
			// Kept out of Content: merging would break prefix-cache keys.
			ReasoningContent string `json:"reasoning_content"`
			// vLLM's spelling of reasoning_content.
			Reasoning string `json:"reasoning"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails *struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	// llama.cpp only (timings_per_token): prompt_n = evaluated, cache_n = reused.
	Timings *struct {
		PromptN     int     `json:"prompt_n"`
		CacheN      int     `json:"cache_n"`
		PromptMs    float64 `json:"prompt_ms"`
		PredictedMs float64 `json:"predicted_ms"`
	} `json:"timings"`
	// An error delivered in-stream under HTTP 200 (llama.cpp, llama-swap, gateways);
	// both this nested shape and a bare "message" occur.
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
	Message string `json:"message"`
}

type llmHTTPError struct {
	Status int
	Body   string
	Type   string // the OpenAI-style error.type, when the body carried one
	URL    string
}

func (e *llmHTTPError) Error() string {
	return fmt.Sprintf("LLM returned %d: %s [URL: %s]", e.Status, e.Body, e.URL)
}

// llmStreamError is a refusal the server sent in the stream after a 200.
type llmStreamError struct{ Model, Msg string }

func (e *llmStreamError) Error() string {
	return fmt.Sprintf("LLM returned an error mid-stream (model=%s): %s", e.Model, e.Msg)
}

// llmCallError marks a turn that failed because the model call did, not because of
// what the model did: /spec does not count it against the item.
type llmCallError struct{ err error }

func (e *llmCallError) Error() string { return e.err.Error() }
func (e *llmCallError) Unwrap() error { return e.err }

// finish=length below the max_tokens cap: the prompt fit but left no room, so it
// is recovered like a context-overflow 400.
var errContextCeiling = errors.New("generation hit the context ceiling")

// A 400 also answers request shapes a server refuses (llama.cpp's "Cannot continue
// an assistant message that contains tool calls"), which no fold can fix, so the
// body must be about the context. Halogen counts prompt + max_tokens against it.
func isContextFull(err error) bool {
	var he *llmHTTPError
	if errors.As(err, &he) {
		if he.Status == 413 || he.Type == "exceed_context_size_error" {
			return true
		}
		// TGI answers its length checks with 422.
		if he.Status != 400 && he.Status != 422 {
			return false
		}
		msg := strings.ToLower(he.Body)
		// Halogen 0.18.4+ keeps a 400 for a prompt longer than the context ("the prompt
		// does not fit"); a budget over its cap names no context, and folding would not help.
		for _, p := range []string{"context", "too many tokens", "too long", "maximum prompt", "prompt does not fit",
			"`inputs` tokens + `max_new_tokens`", "`inputs` must have less than"} {
			if strings.Contains(msg, p) {
				return true
			}
		}
		return false
	}
	// Halogen refuses more than 64 pictures in the stream; a fold drops the older ones.
	var se *llmStreamError
	if errors.As(err, &se) && strings.Contains(strings.ToLower(se.Msg), "img count") {
		return true
	}
	return errors.Is(err, errContextCeiling)
}

// A truncated tool call cannot be resumed, but the text and the thinking before it can: the
// tool loop sends both back with a nudge that names Cap, then once more on 2*Cap.
type capHitError struct {
	Cap            int
	Text, Thinking string
	msg            string
}

func (e *capHitError) Error() string { return e.msg }

func isTransientStreamError(err error) bool {
	if err == nil || isCancelled(err) {
		return false
	}
	if errors.Is(err, errNoAnswer) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	var ne net.Error
	if errors.As(err, &ne) {
		return true
	}
	s := err.Error()
	return strings.Contains(s, "connection reset") ||
		strings.Contains(s, "broken pipe") ||
		strings.Contains(s, "EOF")
}

// The keys in use (max_tokens, tool_choice) are samplers, so the prefix cache is untouched.
func (c *LLMConnection) withBody(key string, v any) *LLMConnection {
	cp := *c
	eb := make(map[string]any, len(c.Params)+1)
	maps.Copy(eb, c.Params)
	eb[key] = v
	cp.Params = eb
	return &cp
}

// Same renderers as a real turn, so its prompt is a byte-prefix of the next request.
func (a *agent) warmCall(ctx context.Context, sess *Session, conn *LLMConnection, messages []llmMessage, tag string) error {
	// A long prefix on a slow local model takes minutes to process.
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	// A turn starting mid-warm would otherwise count the warm's prefill as uncached.
	warm := conn.withBody("max_tokens", 1)
	warm.noTurnStats = true
	start := time.Now()
	_, _, _, err := a.llmStream(ctx, sess.ID, warm, messages, a.tools.defs(), nil, nil, nil)
	a.logSession(sess.ID, tag, "done in %s err=%v", time.Since(start).Round(time.Millisecond), err)
	return err
}

// Errors are only logged: the real turn reports an unreachable server.
func (a *agent) prewarm(sess *Session) {
	if !a.prewarmEnabled() {
		return
	}
	conn := a.llmConn()
	if conn == nil {
		return
	}
	messages := a.buildLLMContext(sess)
	if len(messages) == 0 {
		return
	}
	err := a.warmCall(context.Background(), sess, conn, messages, "PREWARM")
	slog.Debug("prewarm: done", "sid", sess.ID, "err", err)
}

// wireMessages gives every replayed tool call well-formed arguments. A call the model
// cut off mid-JSON is answered with an error, but its text goes back in the history, and
// a server that validates the history (Halogen) refuses the whole request with a 400: a
// six-hour run ended that way in its tenth minute. The stand-in is the same on every
// replay, so the prefix stays byte-stable.
func wireMessages(messages []llmMessage) []llmMessage {
	out := messages
	for i, m := range messages {
		for j, tc := range m.ToolCalls {
			if json.Valid([]byte(tc.Function.Arguments)) {
				continue
			}
			if &out[0] == &messages[0] {
				out = slices.Clone(messages)
			}
			if &out[i].ToolCalls[0] == &m.ToolCalls[0] {
				out[i].ToolCalls = slices.Clone(m.ToolCalls)
			}
			b, _ := json.Marshal(map[string]string{"invalid_json": tc.Function.Arguments})
			out[i].ToolCalls[j].Function.Arguments = string(b)
		}
	}
	return out
}

func buildChatRequest(conn *LLMConnection, messages []llmMessage, tools []map[string]any) map[string]any {
	messages = wireMessages(messages)
	// Core fields go last so settings.toml cannot override model/messages/stream/tools.
	reqBody := map[string]any{}
	maps.Copy(reqBody, conn.Params)
	if _, ok := reqBody["max_tokens"]; !ok {
		reqBody["max_tokens"] = defaultMaxTokens
	}
	reqBody["model"] = conn.Model
	reqBody["stream"] = true
	// llama.cpp only; other servers ignore it.
	reqBody["timings_per_token"] = true
	reqBody["stream_options"] = map[string]any{"include_usage": true}
	reqBody["messages"] = messages
	if tools != nil {
		reqBody["tools"] = tools
	}
	return reqBody
}

type streamResult struct {
	text      strings.Builder
	reasoning strings.Builder
	calls     []toolCall

	finishReason string
	streamErrMsg string
	scanErr      error

	promptTokens, completionTokens int
	// -1: the server did not report it.
	evaluatedTokens, cachedTokens int
	serverPromptMs, serverGenMs   float64

	readStart, firstTokenAt time.Time
}

// Never closes body. genChars is read concurrently by the status meter.
func readSSEStream(body io.Reader, conn *LLMConnection, on, think func(string), onArgs func(idx int, name, delta string), genChars *int64) *streamResult {
	r := &streamResult{evaluatedTokens: -1, cachedTokens: -1}

	scanner := bufio.NewScanner(body)
	// Tool-call argument blobs overflow the default 64 KB line limit.
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	r.readStart = time.Now()
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}

		var chunk sseChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			slog.Debug("llm: skipped unparseable SSE frame", "err", err, "frame", truncate(data, 200))
			continue
		}
		// Before the empty-Choices skip, which would drop it. A bare "message" counts
		// only on an otherwise empty frame, so a stray field cannot fake a failure.
		if chunk.Error != nil && chunk.Error.Message != "" {
			r.streamErrMsg = chunk.Error.Message
			break
		}
		if chunk.Message != "" && len(chunk.Choices) == 0 && chunk.Usage == nil && chunk.Timings == nil {
			r.streamErrMsg = chunk.Message
			break
		}
		if chunk.Usage != nil {
			if chunk.Usage.PromptTokens > 0 {
				r.promptTokens = chunk.Usage.PromptTokens
			}
			if chunk.Usage.CompletionTokens > 0 {
				r.completionTokens = chunk.Usage.CompletionTokens
			}
			if d := chunk.Usage.PromptTokensDetails; d != nil {
				r.cachedTokens = d.CachedTokens
			}
		}
		// Timings override usage cached_tokens: they carry both sides directly.
		if chunk.Timings != nil {
			r.evaluatedTokens = chunk.Timings.PromptN
			r.cachedTokens = chunk.Timings.CacheN
			r.serverPromptMs = chunk.Timings.PromptMs
			r.serverGenMs = chunk.Timings.PredictedMs
		}
		if len(chunk.Choices) == 0 {
			continue
		}

		if fr := chunk.Choices[0].FinishReason; fr != "" {
			r.finishReason = fr
		}

		delta := chunk.Choices[0].Delta
		if delta.ReasoningContent == "" { // fold vLLM's spelling into the standard one
			delta.ReasoningContent = delta.Reasoning
		}

		if r.firstTokenAt.IsZero() && (delta.Content != "" || delta.ReasoningContent != "" || len(delta.ToolCalls) > 0) {
			r.firstTokenAt = time.Now()
		}

		if delta.ReasoningContent != "" {
			r.reasoning.WriteString(delta.ReasoningContent)
			atomic.AddInt64(genChars, int64(len(delta.ReasoningContent)))
			if think != nil {
				think(delta.ReasoningContent)
			}
		}

		if delta.Content != "" {
			r.text.WriteString(delta.Content)
			atomic.AddInt64(genChars, int64(len(delta.Content)))
			if on != nil {
				on(delta.Content)
			}
		}

		for _, tc := range delta.ToolCalls {
			atomic.AddInt64(genChars, int64(len(tc.Function.Name)+len(tc.Function.Arguments)))
			if tc.ID != "" {
				r.calls = append(r.calls, tc)
			} else if len(r.calls) > 0 {
				last := &r.calls[len(r.calls)-1]
				last.Function.Arguments += tc.Function.Arguments
			}
			// The name rides only the first chunk, so read it off the accumulator.
			if onArgs != nil && tc.Function.Arguments != "" && len(r.calls) > 0 {
				onArgs(len(r.calls)-1, r.calls[len(r.calls)-1].Function.Name, tc.Function.Arguments)
			}
		}
	}
	r.scanErr = scanner.Err()
	return r
}

func (a *agent) recordStreamStats(sid, connLabel string, conn *LLMConnection, r *streamResult) {
	sess := a.getSession(sid)
	if sess == nil || conn.noTurnStats {
		return
	}
	if r.evaluatedTokens < 0 && r.cachedTokens >= 0 && r.promptTokens > 0 {
		r.evaluatedTokens = r.promptTokens - r.cachedTokens
	}
	sess.addTurnTokens(r.promptTokens, r.completionTokens, r.evaluatedTokens)
	// Each tool-loop call extends the previous one, so the server should reuse all
	// of it; a big shortfall means the prompt was re-rendered or the slot evicted.
	if conn.cacheLineage && r.promptTokens > 0 {
		rw := sess.noteCacheLineage(r.promptTokens, r.cachedTokens, time.Now())
		if rw.tokens > 0 {
			// Every call is sent with the one params table, so the rendering is the same.
			cause := "The calls came back to back, so an idle eviction is unlikely: something rewrote the middle " +
				"of the prompt. A tool result that replayed differently than it was sent, or a chat template that " +
				"repositions earlier messages as the conversation grows."
			if rw.idle >= idleEvictionSuspect {
				cause = "The slot sat idle that whole time, which is the likeliest cause: servers reclaim idle slots " +
					"and no setting prevents it. Nothing to fix unless the gap surprises you."
			}
			a.logSession(sid, connLabel+" CACHE",
				"prefix cache rewound: %d tokens the previous call had already sent were re-read "+
					"(prompt=%d cached=%d, %s since that call). %s",
				rw.tokens, r.promptTokens, r.cachedTokens, humanDuration(rw.idle.Milliseconds()), cause)
		}
	}
	// The TTFT proxy includes queueing, so it is only the fallback.
	pMs, gMs := r.serverPromptMs, r.serverGenMs
	if pMs == 0 && gMs == 0 && !r.firstTokenAt.IsZero() {
		pMs = float64(r.firstTokenAt.Sub(r.readStart).Milliseconds())
		gMs = float64(time.Since(r.firstTokenAt).Milliseconds())
	}
	if pMs > 0 || gMs > 0 {
		sess.addTurnTiming(int64(pMs), int64(gMs))
	}
	// Per call, not per turn: a /spec loop is one turn that runs for hours.
	if size := int(a.mainSlotTokens.Load()); size > 0 && r.promptTokens > 0 {
		speeds := &usageSpeeds{}
		if pMs > 0 && r.evaluatedTokens > 0 {
			speeds.PromptPerSec = float64(r.evaluatedTokens) * 1000 / pMs
		}
		if gMs > 0 && r.completionTokens > 0 {
			speeds.GenPerSec = float64(r.completionTokens) * 1000 / gMs
		}
		sess.phaseMu.Lock()
		if speeds.PromptPerSec > 0 {
			sess.pp = speeds.PromptPerSec
		}
		if speeds.GenPerSec > 0 {
			sess.tg = speeds.GenPerSec
		}
		sess.phaseMu.Unlock()
		a.sendUpdate(context.Background(), sid, usageUpdate{Kind: "usage_update", Used: r.promptTokens, Size: size, Meta: speeds})
	}
}

// The in-band error goes first: gateways send {"error":…} and THEN drop the
// socket, and the EOF would send a fatal prompt down the transient-retry path.
func (a *agent) streamOutcomeError(conn *LLMConnection, reqBody map[string]any, r *streamResult) error {
	switch {
	case r.streamErrMsg != "":
		return &llmStreamError{Model: conn.Model, Msg: r.streamErrMsg}
	case r.scanErr != nil:
		return fmt.Errorf("reading SSE stream: %w", r.scanErr)
	case r.finishReason == "length":
		// AT the cap the model is verbose or looping; BELOW it the n_ctx ceiling was hit,
		// which folding recovers like a 400.
		reqMax := 0
		switch v := reqBody["max_tokens"].(type) {
		case int:
			reqMax = v
		case int64:
			reqMax = int(v)
		case float64:
			reqMax = int(v)
		}
		// A one-token warm-up hitting its cap is the request doing its job.
		if reqMax == 1 {
			return nil
		}
		// noRoom still catches the ceiling when the server omits completion_tokens.
		belowCap := r.completionTokens > 0 && reqMax > 0 && r.completionTokens < reqMax
		mst := int(a.mainSlotTokens.Load())
		noRoom := r.promptTokens > 0 && reqMax > 0 && mst > 0 && r.promptTokens+reqMax > mst
		if belowCap || noRoom {
			return fmt.Errorf("generation hit the context ceiling (prompt=%d gen=%d, n_ctx=%d): %w",
				r.promptTokens, r.completionTokens, mst, errContextCeiling)
		}
		return &capHitError{Cap: reqMax, Text: r.text.String(), Thinking: r.reasoning.String(), msg: fmt.Sprintf("LLM hit max_tokens cap (model=%s): response truncated (%d B content, %d B reasoning, %d tool calls). Likely the model is looping or its reasoning used the whole budget; raise max_tokens in params if the reply was cut mid-work",
			conn.Model, r.text.Len(), r.reasoning.Len(), len(r.calls))}
	default:
		return nil
	}
}

func (a *agent) logStreamResponse(sid, connLabel string, r *streamResult, err error) {
	text, reasoning := r.text.String(), r.reasoning.String()
	var rb strings.Builder
	if r.promptTokens > 0 || r.completionTokens > 0 || r.finishReason != "" {
		// "(none)": the stream broke before a finish_reason.
		fmt.Fprintf(&rb, "tokens: prompt=%d completion=%d finish=%s", r.promptTokens, r.completionTokens, orElse(r.finishReason, "(none)"))
		if r.cachedTokens >= 0 || r.evaluatedTokens >= 0 {
			fmt.Fprintf(&rb, " cached=%d evaluated=%d", r.cachedTokens, r.evaluatedTokens)
		}
		rb.WriteString("\n")
	}
	if reasoning != "" {
		fmt.Fprintf(&rb, "reasoning_content (%d B):\n%s\n", len(reasoning), reasoning)
	}
	if text != "" {
		fmt.Fprintf(&rb, "content:\n%s\n", text)
	}
	for i, c := range r.calls {
		fmt.Fprintf(&rb, "tool_call[%d] %s id=%s args=%s\n", i, c.Function.Name, c.ID, c.Function.Arguments)
	}
	if text == "" && reasoning == "" && len(r.calls) == 0 {
		rb.WriteString("(empty response)\n")
	}
	if err != nil {
		fmt.Fprintf(&rb, "[stream error] %v\n", err)
	}
	a.logSession(sid, connLabel+" RESPONSE", "%s", rb.String())
}

// Each request repeats the previous one's prefix, so a log entry keeps only the
// bytes from the first change on.
const requestLogSame = "[same as the previous request to this connection for the first "

// An early change is called out: it is the prefix cache being lost.
func requestLogDelta(prev, body []byte) string {
	// The wrapper before "messages" changes between renderings while the cache keys
	// on the messages, so the comparison starts at the messages.
	pm, bm := bytes.Index(prev, []byte(`"messages":`)), bytes.Index(body, []byte(`"messages":`))
	if len(prev) == 0 || pm < 0 || bm < 0 {
		return string(body)
	}
	wrapper, rest, prevRest := body[:bm], body[bm:], prev[pm:]
	n := 0
	for n < len(prevRest) && n < len(rest) && prevRest[n] == rest[n] {
		n++
	}
	if n == 0 {
		return string(body)
	}
	head := fmt.Sprintf("%s%s%d of %d bytes of messages; the rest:]\n", string(wrapper), requestLogSame, n, len(rest))
	if n*2 < len(prevRest) {
		head = fmt.Sprintf("%s%s%d of %d bytes of messages ONLY: a change this early is a prefix the server cannot reuse; the rest:]\n", string(wrapper), requestLogSame, n, len(rest))
	}
	return head + strings.ToValidUTF8(string(rest[n:]), "")
}

// isEntry reports whether conn is the settings' [[llm]] entry; false for test mocks and
// probes. Caller holds cfgMu.
func (a *agent) isEntry(conn *LLMConnection) bool {
	return len(a.settings.LLM) > 0 && a.settings.LLM[0].Server == conn.Server && a.settings.LLM[0].Model == conn.Model
}

// acquireConnSlot waits for a free call slot on the [[llm]] entry. limited is false for
// test mocks and probes, which have no limit.
func (a *agent) acquireConnSlot(ctx context.Context, sid string, conn *LLMConnection) (limited bool, release func(), err error) {
	// Release on this channel: a prepare phase can swap a.connSem meanwhile, and
	// releasing on the new channel would block forever.
	a.cfgMu.RLock()
	var sem chan struct{}
	if a.isEntry(conn) {
		sem = a.connSem
	}
	a.cfgMu.RUnlock()
	if sem == nil {
		return false, func() {}, nil
	}
	select {
	case sem <- struct{}{}:
	default:
		a.setStatus(ctx, sid, "queued")
		select {
		case sem <- struct{}{}:
		case <-ctx.Done():
			a.setStatus(ctx, sid, "")
			return true, nil, ctx.Err()
		}
	}
	return true, func() { <-sem }, nil
}

// llmHTTPErrorFrom prefers the OpenAI-style error.message over the raw body.
func (a *agent) llmHTTPErrorFrom(sid, connLabel string, resp *http.Response) error {
	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("HTTP %d, failed to read body: %w", resp.StatusCode, err)
	}
	a.logSession(sid, connLabel, "[HTTP %d] %s", resp.StatusCode, string(bodyBytes))
	msg := string(bodyBytes)
	var apiErr struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
		} `json:"error"`
	}
	if json.Unmarshal(bodyBytes, &apiErr) == nil && apiErr.Error.Message != "" {
		msg = apiErr.Error.Message
	}
	if strings.Contains(msg, "chat_template_kwargs") {
		msg += "\n\nThis backend does not accept chat_template_kwargs (it is a llama.cpp / vLLM extension). Remove it from params for this [[llm]] entry."
	}
	return &llmHTTPError{Status: resp.StatusCode, Body: msg, Type: apiErr.Error.Type, URL: resp.Request.URL.String()}
}

// think gets reasoning apart from on; onArgs gets tool-call argument deltas. A server that
// refuses the thinking sent back is asked again without it, and from then on never gets it.
func (a *agent) llmStream(ctx context.Context, sid string, conn *LLMConnection, messages []llmMessage, tools []map[string]any, on, think func(string), onArgs func(idx int, name, delta string)) (string, []toolCall, string, error) {
	if !a.thinkingRefused.Load() {
		text, calls, reasoning, err := a.llmStreamOnce(ctx, sid, conn, messages, tools, on, think, onArgs)
		var he *llmHTTPError
		if !errors.As(err, &he) || !strings.Contains(he.Body, "reasoning_content") || !slices.ContainsFunc(messages, func(m llmMessage) bool { return m.Thinking != "" }) {
			return text, calls, reasoning, err
		}
		a.thinkingRefused.Store(true)
		slog.Warn("the server refuses reasoning_content in a message: thinking is not sent back", "sid", sid, "server", conn.Server, "model", conn.Model)
	}
	messages = slices.Clone(messages)
	for i := range messages {
		messages[i].Thinking = ""
	}
	return a.llmStreamOnce(ctx, sid, conn, messages, tools, on, think, onArgs)
}

func (a *agent) llmStreamOnce(ctx context.Context, sid string, conn *LLMConnection, messages []llmMessage, tools []map[string]any, on, think func(string), onArgs func(idx int, name, delta string)) (string, []toolCall, string, error) {
	reqBody := buildChatRequest(conn, messages, tools)
	body, err := json.Marshal(reqBody)
	if err != nil {
		return "", nil, "", fmt.Errorf("marshalling LLM request body: %w", err)
	}

	limited, release, err := a.acquireConnSlot(ctx, sid, conn)
	if err != nil {
		return "", nil, "", err
	}
	defer release()

	// The display index (llm[1] for background work).
	slotLabel := "?"
	if limited {
		slotLabel = strconv.Itoa(conn.Slot)
	}

	upLabel := humanBytes(len(body))
	a.setStatus(ctx, sid, fmt.Sprintf("llm[%s] ↑%s sent", slotLabel, upLabel))
	defer a.setStatus(ctx, sid, "")

	// Deferred after the status clear, so LIFO stops the meter first.
	var genChars int64
	meterStart := time.Now()
	defer a.startStatusMeter(ctx, sid, func() string {
		if g := atomic.LoadInt64(&genChars); g > 0 {
			// Characters as counted: the stream reports no token count until it ends.
			return fmt.Sprintf("llm[%s] ↑%s ↓%s chars", slotLabel, upLabel, humanCount(int(g)))
		}
		return fmt.Sprintf("llm[%s] ↑%s sent %ds", slotLabel, upLabel, int(time.Since(meterStart).Seconds()))
	})()

	connLabel := fmt.Sprintf("llm[%s] model=%s", slotLabel, conn.Model)
	logKey := sid + "\x00" + connLabel
	a.logPrevMu.Lock()
	prevBody := a.logPrev[logKey]
	if a.logPrev == nil {
		a.logPrev = map[string][]byte{}
	}
	a.logPrev[logKey] = body
	a.logPrevMu.Unlock()
	a.logSession(sid, connLabel+" REQUEST", "%s", requestLogDelta(prevBody, body))

	reqCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	httpReq, err := conn.request(reqCtx, "POST", "/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", nil, "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := a.postChat(sid, conn, httpReq, cancel)
	if err != nil {
		a.logSession(sid, connLabel, "[transport error] %v", err)
		return "", nil, "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", nil, "", a.llmHTTPErrorFrom(sid, connLabel, resp)
	}

	res := readSSEStream(resp.Body, conn, on, think, onArgs, &genChars)
	a.recordStreamStats(sid, connLabel, conn, res)

	err = a.streamOutcomeError(conn, reqBody, res)
	// An unusable generation is already in the completion total; name it, or the
	// Done line ranks the worst turns as the most productive.
	if err != nil && res.completionTokens > 0 {
		if sess := a.getSession(sid); sess != nil && !conn.noTurnStats {
			sess.addWastedCompletion(res.completionTokens)
		}
	}
	a.logStreamResponse(sid, connLabel, res, err)
	return res.text.String(), res.calls, res.reasoning.String(), err
}

// errNoAnswer: no first byte, and the server does not say that it is working.
var errNoAnswer = errors.New("the LLM server did not answer and reports no work in progress")

// loadPoll is how often a request without a first byte asks what the server is doing;
// after maxQuietPolls without a sign of work the request is given up and sent again.
var loadPoll = 30 * time.Second

const maxQuietPolls = 3

// postChat waits as long as the server says it is working. A fixed limit of 90 seconds ended
// a step while another session's long prompt was being read; without any limit a request
// lost to a network switch would hang.
func (a *agent) postChat(sid string, conn *LLMConnection, req *http.Request, cancel func()) (*http.Response, error) {
	type answer struct {
		resp *http.Response
		err  error
	}
	done := make(chan answer, 1)
	go func() {
		resp, err := httpClient.Do(req)
		done <- answer{resp, err}
	}()
	quiet, told := 0, false
	for {
		select {
		case r := <-done:
			return r.resp, r.err
		case <-time.After(loadPoll):
		}
		working, waiting := serverLoad(req.Context(), conn)
		if working+waiting == 0 {
			if quiet++; quiet < maxQuietPolls {
				continue
			}
			cancel()
			if r := <-done; r.resp != nil {
				r.resp.Body.Close()
			}
			return nil, errNoAnswer
		}
		quiet = 0
		// One request is our own.
		if working+waiting > 1 && !told && sid != "" && !conn.noTurnStats {
			told = true
			a.say(req.Context(), sid, fmt.Sprintf("\n⏳ The LLM server is busy (%d in work, %d waiting for a slot): waiting for its answer.\n", working, waiting))
		}
	}
}

// serverLoad reads the llama.cpp gauges, which llama-swap serves per model under /upstream.
// 0, 0 also stands for a server that does not tell.
func serverLoad(ctx context.Context, conn *LLMConnection) (working, waiting int) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	for _, path := range []string{"/upstream/" + url.PathEscape(conn.Model) + "/metrics", "/metrics"} {
		req, err := conn.request(ctx, "GET", path, nil)
		if err != nil {
			return 0, 0
		}
		resp, err := httpClient.Do(req)
		if err != nil {
			return 0, 0
		}
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		resp.Body.Close()
		for line := range strings.Lines(string(body)) {
			name, value, _ := strings.Cut(strings.TrimSpace(line), " ")
			n, _ := strconv.ParseFloat(value, 64)
			switch {
			case strings.HasSuffix(name, ":requests_processing"):
				working = int(n)
			case strings.HasSuffix(name, ":requests_deferred"):
				waiting = int(n)
			}
		}
		if working+waiting > 0 {
			break
		}
	}
	return working, waiting
}

// The zero value means the server could not be reached.
type probeResult struct {
	server, model   string
	Reachable       bool // got 200 from any probe endpoint
	ModelKnown      bool // /v1/models enumerated models, so ModelLoaded is meaningful
	ModelLoaded     bool // the configured model was in the enumeration
	ImageSupport    bool
	AvailableModels []string
	// TOTAL n_ctx across all slots; 0 = unknown.
	ContextSize int
	// PER-SLOT n_ctx from modern llama.cpp; preferred over ContextSize. 0 = unknown.
	SlotCtx int
	// llama.cpp's -np; 0 = unknown.
	TotalSlots int
}

// /v1/models works on every backend; /props is a llama.cpp-only enrichment.
func probeLLM(ctx context.Context, conn *LLMConnection) probeResult {
	if conn == nil {
		return probeResult{}
	}
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	r := probeViaModels(probeCtx, conn)
	p := probeViaProps(probeCtx, conn, "/props")
	// A llama.cpp router reports n_ctx=0 on bare /props, and a gateway may answer it with a 404;
	// ?model= routes to the model and autoloads it (hence the timeout). After a 404 it is asked
	// only when the size is known from nowhere else. QueryEscape: ids carry spaces and ';'.
	unknown := p.ContextSize == 0 && p.SlotCtx == 0
	refused := !p.Reachable && r.Reachable && r.ContextSize == 0 && conn.ContextSize == nil
	if unknown && (p.Reachable || refused) {
		upCtx, upCancel := context.WithTimeout(ctx, 180*time.Second)
		if up := probeViaProps(upCtx, conn, "/props?model="+url.QueryEscape(conn.Model)); up.Reachable {
			p = up
		}
		upCancel()
	}
	if p.Reachable {
		r.Reachable = true
		r.ImageSupport = r.ImageSupport || p.ImageSupport
		r.ContextSize = cmp.Or(r.ContextSize, p.ContextSize)
		r.SlotCtx = cmp.Or(r.SlotCtx, p.SlotCtx)
		r.TotalSlots = cmp.Or(r.TotalSlots, p.TotalSlots)
	}
	r.server, r.model = conn.Server, conn.Model

	if r.Reachable {
		slog.Info("probeLLM", "model", conn.Model, "loaded", r.ModelLoaded, "image", r.ImageSupport, "ctx", r.ContextSize)
	} else {
		slog.Info("probeLLM: unreachable", "server", conn.Server, "model", conn.Model)
	}
	return r
}

// false means unusable through this endpoint, and the reason is already logged.
func probeGetJSON(ctx context.Context, conn *LLMConnection, path, who string, v any) bool {
	url := conn.endpoint(path)
	req, err := conn.request(ctx, "GET", path, nil)
	if err != nil {
		slog.Info(who+": unusable request URL", "url", url, "err", err)
		return false
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		slog.Info(who+": request failed", "url", url, "err", err)
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 256))
		slog.Info(who+": non-OK", "url", url, "status", resp.StatusCode, "body", string(body))
		return false
	}
	if err := json.NewDecoder(resp.Body).Decode(v); err != nil {
		slog.Info(who+": undecodable body", "url", url, "err", err)
		return false
	}
	return true
}

// Image support and context size come only from llama-swap's status.args.
func probeViaModels(ctx context.Context, conn *LLMConnection) probeResult {
	var models struct {
		Data []struct {
			ID     string `json:"id"`
			Status struct {
				Args []string `json:"args"`
			} `json:"status"`
			// llama-swap answers to these names too, but lists the model once, under its id.
			Meta struct {
				Swap struct {
					Aliases []string `json:"aliases"`
				} `json:"llamaswap"`
			} `json:"meta"`
		} `json:"data"`
	}
	if !probeGetJSON(ctx, conn, "/v1/models", "probeViaModels", &models) {
		return probeResult{}
	}
	r := probeResult{Reachable: true, ModelKnown: true}
	for _, m := range models.Data {
		r.AvailableModels = append(r.AvailableModels, m.ID)
		if m.ID != conn.Model && !slices.Contains(m.Meta.Swap.Aliases, conn.Model) {
			continue
		}
		r.ModelLoaded = true
		for i, arg := range m.Status.Args {
			switch arg {
			case "--mmproj":
				r.ImageSupport = true
			case "--ctx-size", "-c":
				if i+1 < len(m.Status.Args) {
					if n, err := strconv.Atoi(m.Status.Args[i+1]); err == nil {
						r.ContextSize = n
					}
				}
			default:
				for _, prefix := range []string{"--ctx-size=", "-c="} {
					if v, ok := strings.CutPrefix(arg, prefix); ok {
						if n, err := strconv.Atoi(v); err == nil {
							r.ContextSize = n
						}
					}
				}
			}
		}
	}
	return r
}

// /props cannot say which model is loaded, so ModelKnown stays false.
func probeViaProps(ctx context.Context, conn *LLMConnection, path string) probeResult {
	var props struct {
		Modalities *struct {
			Vision bool `json:"vision"`
		} `json:"modalities"`
		// Modern builds nest a PER-SLOT n_ctx here; older ones put the TOTAL at the top.
		DefaultGenerationSettings *struct {
			NCtx int `json:"n_ctx"`
		} `json:"default_generation_settings"`
		NCtx       int `json:"n_ctx"`
		TotalSlots int `json:"total_slots"`
	}
	if !probeGetJSON(ctx, conn, path, "probeViaProps", &props) {
		return probeResult{}
	}
	r := probeResult{Reachable: true, ContextSize: props.NCtx, TotalSlots: props.TotalSlots}
	if props.Modalities != nil {
		r.ImageSupport = props.Modalities.Vision
	}
	if props.DefaultGenerationSettings != nil {
		r.SlotCtx = props.DefaultGenerationSettings.NCtx
	}
	return r
}

// llmConn is the one [[llm]] entry, whose KV cache owns the conversation prefix.
func (a *agent) llmConn() *LLMConnection {
	a.cfgMu.RLock()
	defer a.cfgMu.RUnlock()
	return a.settings.Conn()
}

// connForBackgroundLLM is the connection for background work (turn notes, summary folds,
// side questions): the session's own entry, so the request extends the cached conversation.
// With two or more slots it runs beside the foreground; with one it takes its turn.
func (a *agent) connForBackgroundLLM() *LLMConnection {
	a.cfgMu.RLock()
	defer a.cfgMu.RUnlock()
	c := a.settings.Conn()
	// Display-only: the meter shows background work as llm[1], the entry's second slot;
	// the server picks the real one.
	if c != nil && a.settings.LLM[0].parallelCap() >= 2 {
		c.Slot = 1
	}
	return c
}

// setSettings installs loaded settings. A reload must not drop what was learned
// about the same server and model: the probed total_slots for an unset parallel.
// Caller holds a.cfgMu for writing.
func (a *agent) setSettings(s Settings) {
	if len(s.LLM) > 0 {
		c := &s.LLM[0]
		if p := a.connProbe; c.Parallel == nil && p.TotalSlots > 0 && p.server == c.Server && p.model == c.Model {
			n := p.TotalSlots
			c.Parallel = &n
		}
	}
	a.settings = s
	a.buildConnSem()
}

// No-op when the cap did not change, so in-flight calls keep their channel. Caller holds
// a.cfgMu for writing.
func (a *agent) buildConnSem() {
	if len(a.settings.LLM) == 0 {
		a.connSem = nil
		return
	}
	if n := a.settings.LLM[0].parallelCap(); a.connSem == nil || cap(a.connSem) != n {
		a.connSem = make(chan struct{}, n)
	}
}
