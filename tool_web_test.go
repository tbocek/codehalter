package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/coder/websocket"
)

// A range read never yields invalid UTF-8, wherever the cuts land.
func TestSliceWebBodyRunes(t *testing.T) {
	body := "aé€bc" // 1 + 2 + 3 + 1 + 1 = 8 bytes across mixed-width runes
	for off := 0; off <= len(body)+1; off++ {
		for lim := 0; lim <= len(body)+1; lim++ {
			if got := sliceWebBody(body, off, lim); !utf8.ValidString(got) {
				t.Fatalf("sliceWebBody(%q, %d, %d) = %q is not valid UTF-8", body, off, lim, got)
			}
		}
	}
}

// No `question` parameter: the model reads the page itself.
func TestWebReadIsRawTextOnly(t *testing.T) {
	var def map[string]any
	for _, tool := range webTools {
		if toolName(tool) == "web_read" {
			def = tool.Def
		}
	}
	fn := def["function"].(map[string]any)
	props := fn["parameters"].(map[string]any)["properties"].(map[string]any)
	if _, has := props["question"]; has {
		t.Error("web_read still offers a question parameter")
	}
	for _, p := range []string{"url", "offset", "limit"} {
		if _, has := props[p]; !has {
			t.Errorf("web_read lost its %q parameter", p)
		}
	}
}

// A cached page is served without a fetch: a repeat gets the same first page, and
// any `limit`, or an offset, asks for a slice.
func TestWebReadFromCache(t *testing.T) {
	a, s := newTestAgent(t)
	body := "HEAD" + strings.Repeat("x", maxRawPageChars) + "TAIL"
	s.rememberWebBody("https://example.org/p", body)
	read := func(args string) string {
		t.Helper()
		out, failed := webReadExecute(context.Background(), a, s.ID, args)
		if failed {
			t.Fatalf("%s failed: %s", args, out)
		}
		return out
	}
	if got := read(`{"url":"https://example.org/p"}`); got != firstPage(body) {
		t.Errorf("a repeat without a range is not the first page: %d chars", len(got))
	}
	if got := read(`{"url":"https://example.org/p","limit":4}`); got != "HEAD" {
		t.Errorf("limit alone = %q, want the first 4 chars", got)
	}
	if got := read(`{"url":"https://example.org/p","offset":` + strconv.Itoa(len(body)-4) + `}`); got != "TAIL" {
		t.Errorf("offset to the end = %q, want TAIL", got)
	}
}

func TestFirefoxPathThatIsMissing(t *testing.T) {
	t.Setenv("FIREFOX_PATH", "/nonexistent/firefox")
	if p, err := findFirefox(); err == nil || !strings.Contains(err.Error(), "FIREFOX_PATH") {
		t.Errorf("findFirefox = %q, %v; want an error that names FIREFOX_PATH", p, err)
	}
}

// Neither Firefox of codehalter's leaves a file in the user's home.
func TestFirefoxLeavesTheHomeAlone(t *testing.T) {
	if _, err := findFirefox(); err != nil {
		t.Skipf("no firefox: %v", err)
	}
	if testing.Short() {
		t.Skip("launches a browser")
	}
	a, s := newTestAgent(t)
	a.imagesSupported.Store(true)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	if err := os.WriteFile(filepath.Join(s.Cwd, "p.html"), []byte("<p>hi</p>"), 0o600); err != nil {
		t.Fatal(err)
	}
	if text, _, _, failed := dispatchScreenshot(t.Context(), a, s.ID, `{"path":"p.html","width":200,"height":200}`); failed {
		t.Fatal(text)
	}
	b, err := StartBrowser(t.Context(), "about:blank")
	if err != nil {
		t.Fatal(err)
	}
	b.Close()
	if left, err := os.ReadDir(home); err != nil || len(left) > 0 {
		t.Errorf("left in the home: %v (%v)", left, err)
	}
}

// A call that waits for Firefox's answer ends when the connection does.
func TestBrowserSendEndsWithTheConnection(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if c, err := websocket.Accept(w, r, nil); err == nil {
			_, _, _ = c.Read(r.Context())
			_ = c.CloseNow()
		}
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	conn, _, err := websocket.Dial(ctx, srv.URL, nil)
	if err != nil {
		t.Fatal(err)
	}
	b := &Browser{conn: conn, pending: map[int64]chan json.RawMessage{}, gone: make(chan struct{})}
	go b.readLoop()
	if _, err := b.Send(ctx, "session.status", nil); err == nil || ctx.Err() != nil {
		t.Errorf("Send = %v (context %v), want an error at once", err, ctx.Err())
	}
}

// A blocked page is fetched again at the next call, a good one comes from the cache.
func TestWebReadKeepsNoBlockedPage(t *testing.T) {
	if _, err := findFirefox(); err != nil {
		t.Skipf("no firefox: %v", err)
	}
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/p" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html")
		if hits.Add(1) > 1 {
			fmt.Fprint(w, "<p>"+strings.Repeat("real text ", 50)+"</p>")
		}
	}))
	defer srv.Close()
	a, s := newTestAgent(t)
	for i, want := range []int32{1, 2, 2} {
		out, _ := webReadExecute(t.Context(), a, s.ID, `{"url":"`+srv.URL+`/p"}`)
		if hits.Load() != want || strings.Contains(out, "real text") != (i > 0) {
			t.Fatalf("read %d: %d fetches, want %d; got %q", i+1, hits.Load(), want, out)
		}
	}
}
