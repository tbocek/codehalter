package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// threeTurns is a session with two finished turns and a third in the middle of its work; the
// returned index is where the third's unfinished step starts.
func threeTurns(t *testing.T, server string) (*agent, *Session, int) {
	t.Helper()
	a, s := newTestAgent(t)
	a.settings = Settings{LLM: []LLMConnection{{Server: server, Model: "m"}}}
	for i, text := range []string{"add the parser", "now the printer", "and the docs"} {
		s.AddUser(text)
		s.markTurnStart()
		s.AddAssistant(fmt.Sprintf("working on %d", i))
		s.AppendToolUse(ToolUse{ID: fmt.Sprint("tu", i), Name: "read_file", Input: `{"path":"a.go"}`, Output: fmt.Sprint("file text ", i)})
		s.Messages[len(s.Messages)-1].PromptTokens = 10_000 * (i + 1)
		s.AddAssistant(fmt.Sprintf("answer %d", i))
		s.Messages[len(s.Messages)-1].PromptTokens = 10_000*(i+1) + 5_000
	}
	return a, s, len(s.Messages) - 1
}

func requestText(req map[string]any) string { return fmt.Sprint(req["messages"]) }

// With no note made beforehand, one request that extends the conversation covers every turn.
func TestFullContextNotesEveryTurn(t *testing.T) {
	mock := newMockLLM(t, sseToolCall("n1", respondToolName, `{"message":"Goal: parser\n\nGoal: printer\n\nGoal: docs"}`))
	defer mock.Close()
	a, s, keep := threeTurns(t, mock.ts.URL)
	want := a.contextBefore(s, keep, true)
	if !a.foldHistory(context.Background(), s, keep) {
		t.Fatal("nothing was folded")
	}
	if mock.callCount() != 1 {
		t.Errorf("%d calls, want one for all turns", mock.callCount())
	}
	msgs, _ := mock.request(0)["messages"].([]any)
	if len(msgs) != len(want)+1 || !strings.Contains(requestText(mock.request(0)), "file text 1") {
		t.Errorf("the request holds %d messages, want the %d before the unfinished step and the instruction", len(msgs), len(want))
	}
	if !strings.Contains(s.Summary, "Goal: parser") || !strings.Contains(s.Summary, "Goal: docs") {
		t.Errorf("Summary = %q", s.Summary)
	}
	if len(s.Messages) != 1 || s.Messages[0].Content != "answer 2" || s.Noted != 0 {
		t.Errorf("kept %d messages, noted %d", len(s.Messages), s.Noted)
	}
}

// Where the conversation leaves no room for notes, only its beginning is extended and the rest pasted.
func TestFullContextPastesWhatLeavesNoRoom(t *testing.T) {
	mock := newMockLLM(t, sseText("Goal: the first two"), sseText("Goal: the third"))
	defer mock.Close()
	a, s, keep := threeTurns(t, mock.ts.URL)
	a.mainSlotTokens.Store(28_000 + noteRoom)
	if !a.foldHistory(context.Background(), s, keep) {
		t.Fatal("nothing was folded")
	}
	first, rest := requestText(mock.request(0)), requestText(mock.request(1))
	if !strings.Contains(first, "file text 1") || strings.Contains(first, "file text 2") {
		t.Errorf("the first request should end before the third turn's work:\n%s", first)
	}
	if !strings.Contains(rest, "file text 2") || strings.Contains(rest, "file text 1") {
		t.Errorf("the second should paste only what was left:\n%s", rest)
	}
	if !strings.Contains(s.Summary, "the first two") || !strings.Contains(s.Summary, "the third") {
		t.Errorf("Summary = %q", s.Summary)
	}
}

// A server that refuses the conversation for its pictures gets the text alone.
func TestFullContextNotesWithoutPictures(t *testing.T) {
	var bodies []string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(body))
		if strings.Contains(string(body), "image_url") {
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"code":400,"message":"too large","type":"exceed_context_size_error"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, sseText("Goal: seen the picture"))
	}))
	defer ts.Close()
	a, s, _ := threeTurns(t, ts.URL)
	a.imagesSupported.Store(true)
	id, err := storeImage(s.Cwd, "image/png", []byte("png"))
	if err != nil {
		t.Fatal(err)
	}
	s.Messages[0].Images = []ImageData{{ID: id, MimeType: "image/png"}}
	if !a.foldHistory(context.Background(), s, len(s.Messages)-1) {
		t.Fatal("nothing was folded")
	}
	if len(bodies) != 2 || !strings.Contains(bodies[1], "file text 1") {
		t.Errorf("%d requests, want the refused one and the same without pictures", len(bodies))
	}
	if !strings.Contains(s.Summary, "seen the picture") || !strings.Contains(s.Summary, "view_image id="+id) {
		t.Errorf("Summary = %q", s.Summary)
	}
}

// A stop while the notes are written folds nothing: the conversation is all still there.
func TestStopDuringTheNotesKeepsTheConversation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body) // or the server never notices the client leaving
		cancel()
		<-r.Context().Done()
	}))
	defer ts.Close()
	a, s, keep := threeTurns(t, ts.URL)
	s.addNote("Goal: parser", 3)
	if a.foldHistory(ctx, s, keep) {
		t.Error("folded although stopped")
	}
	if len(s.Messages) != 9 || s.peekShadow() != "Goal: parser" || s.Noted != 3 || s.Summary != "" {
		t.Errorf("messages %d, notes %q up to %d, summary %q", len(s.Messages), s.peekShadow(), s.Noted, s.Summary)
	}
}

// A turn's end writes nothing; each idle stretch notes what came since the last one, and the
// file remembers up to where.
func TestIdleNotesOnlyWhatIsNew(t *testing.T) {
	mock := newMockLLM(t, sseText("Goal: all three"), sseText("Goal: the fourth"))
	defer mock.Close()
	a, s, _ := threeTurns(t, mock.ts.URL)
	idleNote(t, a, s)
	s.AddUser("one more thing")
	s.AddAssistant("done")
	idleNote(t, a, s)
	if first := requestText(mock.request(0)); strings.Contains(first, "recorded already") {
		t.Errorf("the first note covers everything:\n%s", first)
	}
	if second := requestText(mock.request(1)); !strings.Contains(second, `begins "one more thing" on`) {
		t.Errorf("the second note should start at the new turn:\n%s", second)
	}
	loaded, err := loadSession(s.Cwd, s.ID)
	if err != nil || loaded.Noted != 11 || len(loaded.Shadow) != 2 {
		t.Fatalf("loaded %+v, %v", loaded, err)
	}
	// All noted: the compaction needs no call.
	if !a.foldHistory(context.Background(), s, 11) || mock.callCount() != 2 {
		t.Errorf("%d calls, want none for the compaction", mock.callCount())
	}
}

// The next turn takes back the timer and also a note being written, which is made up for later.
func TestATurnTakesTheIdleNoteBack(t *testing.T) {
	defer func(d time.Duration) { idleNoteAfter = d }(idleNoteAfter)
	asked, gone := make(chan bool, 1), make(chan bool, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		asked <- true
		<-r.Context().Done()
		gone <- true
	}))
	defer ts.Close()
	a, s, _ := threeTurns(t, ts.URL)

	idleNoteAfter = 40 * time.Millisecond
	turn := func(d time.Duration) {
		_, release, _ := a.holdTurn(context.Background(), s, true)
		time.Sleep(d)
		release()
	}
	turn(0)
	turn(80 * time.Millisecond)
	select {
	case <-asked:
		t.Fatal("a note was asked for while a turn ran")
	default:
	}
	<-asked
	_, release, _ := a.holdTurn(context.Background(), s, true)
	select {
	case <-gone:
	case <-time.After(3 * time.Second):
		t.Fatal("the turn did not stop the note")
	}
	s.waitSummarise()
	if s.peekShadow() != "" || s.Noted != 0 {
		t.Errorf("a stopped note was recorded: %q up to %d", s.peekShadow(), s.Noted)
	}
	idleNoteAfter = time.Hour
	release()
}

// Until v198 the file held a note per turn and no index: they cover all of its messages.
func TestLoadSessionWithNotesFromBefore(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, sessionDir), 0o755); err != nil {
		t.Fatal(err)
	}
	old := "id = \"x\"\nshadow = [\"Goal: g\"]\n[[messages]]\nrole = \"user\"\ncontent = \"hi\"\n[[messages]]\nrole = \"assistant\"\ncontent = \"ho\"\n"
	if err := os.WriteFile(sessionPath(dir, "x", "toml"), []byte(old), 0o644); err != nil {
		t.Fatal(err)
	}
	if s, err := loadSession(dir, "x"); err != nil || s.Noted != 2 {
		t.Errorf("Noted = %+v, %v, want 2", s, err)
	}
}

// What a replan has to say instead of a plan reaches the user.
func TestReplanSaysItsAnswerOrQuestion(t *testing.T) {
	for _, c := range []struct{ plan, want string }{
		{`{"clear":true,"answer":"The API is gone since version 3."}`, "The API is gone since version 3."},
		{`{"clear":false,"question":"Which of the two databases do you mean?"}`, "Which of the two databases do you mean?"},
	} {
		a, s, _ := planPhaseAgent(t,
			sseToolCall("r1", respondToolName, `{"message":"I could not do it.","failed":true}`),
			sseToolCall("p1", submitPlanToolName, c.plan),
			sseToolCall("p2", submitPlanToolName, `{"clear":true,"answer":"same"}`))
		s.AddUser("port it")
		if _, err := a.orchestrate(context.Background(), s.ID); err != nil {
			t.Fatal(err)
		}
		data, _ := os.ReadFile(sessionPath(s.Cwd, s.ID, "log"))
		if !strings.Contains(string(data), "[SAY] ===\n"+c.want) {
			t.Errorf("the user never saw %q; the log:\n%s", c.want, data)
		}
	}
}
