package main

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func hasFormatterNeed(needs []formatterNeed, bin string) bool {
	for _, n := range needs {
		if n.bin == bin {
			return true
		}
	}
	return false
}

// Changing the system prompt mid-session would bust the prefix cache.
func TestCheckEnvInjectsMidSessionSkillNotPrompt(t *testing.T) {
	a, s := newTestAgent(t)
	cfgDir := filepath.Join(s.Cwd, ".codehalter")
	if err := os.MkdirAll(cfgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	const frozen = "EXISTING PROMPT: do not mutate"
	s.SystemPrompt = frozen
	s.promptSkills = skillSet(s.Cwd, nil)

	body := "# Zzz skill\n\nuse the zzz tool wisely\n"
	if err := os.WriteFile(filepath.Join(cfgDir, "SKILL-zzz.md"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}

	a.checkEnv(s, s.ID)

	if s.SystemPrompt != frozen {
		t.Errorf("system prompt was mutated mid-session: KV cache bust")
	}
	var injected bool
	for _, m := range s.Messages {
		if m.Role == "user" && strings.Contains(m.Content, "SKILL-zzz.md") &&
			strings.Contains(m.Content, "use the zzz tool wisely") {
			injected = true
		}
	}
	if !injected {
		t.Errorf("a mid-session skill should be injected as a user message, got none")
	}
}

// Two stacks wanting two formatters would otherwise be two cards; runner config is not probed.
func TestCheckEnvSetupIsOneCard(t *testing.T) {
	a, s := newTestAgent(t)
	// Empty PATH so every probed binary reads as missing on any machine.
	t.Setenv("PATH", "")
	for name, body := range map[string]string{
		"tsconfig.json": "{}\n",
		"main.c":        "int main(void){return 0;}\n",
		"justfile":      "test:\n\tgo test ./...\n",
	} {
		if err := os.WriteFile(filepath.Join(s.Cwd, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	setup := firstCard(t, a.checkEnv(s, s.ID), "Missing dev tools:")
	for _, want := range []string{"prettier (", "clang-format ("} {
		if !strings.Contains(setup.prompt, want) {
			t.Errorf("prompt lacks %q: %q", want, setup.prompt)
		}
	}
	if strings.Contains(setup.prompt, "just") {
		t.Errorf("a runner binary was probed: %q", setup.prompt)
	}
	if n := strings.Count(setup.prompt, "PLAN ONLY"); n != 1 {
		t.Errorf("want exactly 1 PLAN ONLY directive, got %d: %q", n, setup.prompt)
	}
}

// checkEnv returns several unrelated cards, so indexing [0] would depend on their order.
func firstCard(t *testing.T, probs []fixProblem, want string) fixProblem {
	t.Helper()
	var found []fixProblem
	for _, p := range probs {
		if strings.Contains(p.prompt, want) {
			found = append(found, p)
		}
	}
	if len(found) != 1 {
		t.Fatalf("want exactly one card mentioning %q, got %d of %+v", want, len(found), probs)
	}
	return found[0]
}

// Offered once per project (checks.done), so a restart stays quiet.
func TestCheckEnvOneTimeCards(t *testing.T) {
	a, s := newTestAgent(t)
	bin := filepath.Join(s.Cwd, "node_modules", ".bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	for path, body := range map[string]string{
		filepath.Join(s.Cwd, "tsconfig.json"): "{}\n",
		filepath.Join(bin, "prettier"):        "#!/bin/sh\n",
	} {
		if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(filepath.Join(s.Cwd, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}

	// One readable file (.git and node_modules are skipped): too little for the AGENT.md card.
	probs := a.checkEnv(s, s.ID)
	firstCard(t, probs, "no formatter config")
	for _, p := range probs {
		if strings.Contains(p.prompt, "AGENT.md") {
			t.Fatalf("asked for an AGENT.md with one file to read: %q", p.desc)
		}
	}

	// Re-checked live: a project that grows mid-session is asked then.
	for _, n := range []string{"a.ts", "b.ts", "c.ts", "d.ts", "README.md"} {
		if err := os.WriteFile(filepath.Join(s.Cwd, n), []byte("x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	probs = a.checkEnv(s, s.ID)
	agents := firstCard(t, probs, "AGENT.md")
	if !strings.Contains(agents.prompt, "ask_user") {
		t.Errorf("the AGENT.md card must confirm the facts with the user: %q", agents.prompt)
	}

	for _, again := range []func() []fixProblem{
		func() []fixProblem { return a.checkEnv(s, s.ID) },
		func() []fixProblem {
			b, s2 := newTestAgent(t)
			s2.Cwd = s.Cwd
			return b.checkEnv(s2, s2.ID)
		},
	} {
		for _, p := range again() {
			if strings.Contains(p.prompt, "no formatter config") || strings.Contains(p.prompt, "AGENT.md") {
				t.Errorf("a one-time card was offered twice: %q", p.desc)
			}
		}
	}

	c, s3 := newTestAgent(t)
	if err := os.WriteFile(filepath.Join(s3.Cwd, "AGENT.md"), []byte("# x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, p := range c.checkEnv(s3, s3.ID) {
		if strings.Contains(p.prompt, "AGENT.md") {
			t.Errorf("asked for an AGENT.md that exists: %q", p.desc)
		}
	}
}

// The banner must not be gated on change: an unchanged setup is the ordinary case.
func TestPrepareChecksBannerAlwaysShowsOnce(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/v1/models") {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"gpt-4o"}]}`))
	}))
	defer ts.Close()

	// Isolate HOME, or the test probes the developer's real LLM servers.
	t.Setenv("HOME", t.TempDir())

	h := newTerminalHarness(t)
	a, s := h.agent, h.sess
	ch := filepath.Join(s.Cwd, ".codehalter")
	if err := os.MkdirAll(ch, 0o755); err != nil {
		t.Fatal(err)
	}
	// The second call sees an unchanged hash and a satisfied gate, so it skips the re-probe.
	cfg := fmt.Sprintf("[[llm]]\nserver = %q\nmodel = \"gpt-4o\"\nparallel = 1\ncontext_size = 128000\n", ts.URL)
	if err := os.WriteFile(filepath.Join(ch, "settings.toml"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}

	banners := func() int {
		n := 0
		for _, u := range h.updatesOfKind("agent_message_chunk") {
			content, _ := u["content"].(map[string]any)
			text, _ := content["text"].(string)
			if strings.Contains(text, "Container:") {
				n++
			}
		}
		return n
	}

	a.prepareChecks(context.Background(), s, s.ID)
	h.waitFor(func() bool { return banners() > 0 })
	if got := banners(); got != 1 {
		t.Fatalf("first prepareChecks: %d capabilities banners, want 1", got)
	}
	a.prepareChecks(context.Background(), s, s.ID)
	if got := banners(); got != 1 {
		t.Errorf("second prepareChecks: %d banners, want the first one only (no mid-session re-dump)", got)
	}
}

func TestDetectFormatters(t *testing.T) {
	if !hasFormatterNeed(detectFormatters([]string{"ts"}, t.TempDir()), "prettier") {
		t.Errorf("ts stack should need prettier")
	}
	if !hasFormatterNeed(detectFormatters([]string{"c"}, t.TempDir()), "clang-format") {
		t.Errorf("c stack should need clang-format")
	}

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, ".clang-format"), []byte("BasedOnStyle: LLVM\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "pyproject.toml"), []byte("[tool.ruff.lint]\nselect = [\"E\"]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := detectFormatters(nil, dir)
	if !hasFormatterNeed(got, "clang-format") || !hasFormatterNeed(got, "ruff") {
		t.Errorf("config files should need clang-format+ruff, got %v", got)
	}

	if n := detectFormatters(nil, t.TempDir()); len(n) != 0 {
		t.Errorf("empty project should need no formatters, got %v", n)
	}
}

func TestProbeAllLLMsConfigBeatsProbe(t *testing.T) {
	// Metadata-bare /v1/models, as OpenAI and Ollama return.
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/v1/models") {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"gpt-4o"}]}`))
	}))
	defer ts.Close()

	yes := true
	a := &agent{
		settings: Settings{
			LLM: []LLMConnection{{
				Server:       ts.URL,
				Model:        "gpt-4o",
				Parallel:     ptr(1),
				ContextSize:  ptr(128000),
				ImageSupport: &yes,
			}},
		},
	}
	a.probeLLMEntry(context.Background())

	if a.mainSlotTokens.Load() != 128000 {
		t.Errorf("mainSlotTokens: got %d, want 128000 (from settings.toml context_size)", a.mainSlotTokens.Load())
	}
	if !a.imagesSupported.Load() {
		t.Errorf("imagesSupported: got false, want true (from settings.toml image_support)")
	}
}

func TestProbeAllLLMsUndetectedFallsThroughToFalse(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/v1/models") {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"gpt-4o"}]}`))
	}))
	defer ts.Close()

	a := &agent{
		settings: Settings{
			LLM: []LLMConnection{{
				Server:   ts.URL,
				Model:    "gpt-4o",
				Parallel: ptr(1),
			}},
		},
	}
	a.probeLLMEntry(context.Background())

	if a.mainSlotTokens.Load() != 0 {
		t.Errorf("mainSlotTokens: got %d, want 0 (probe metadata-bare, no config override)", a.mainSlotTokens.Load())
	}
	if a.imagesSupported.Load() {
		t.Errorf("imagesSupported: got true, want false (probe metadata-bare, no config override)")
	}
}

// Gateways route an unknown model id to an empty 200, which otherwise surfaces only at plan time.
func TestRenderLLMStatusWarnsModelNotInList(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/v1/models") {
			http.NotFound(w, r) // /props 404s, so the /v1/models result stands
			return
		}
		w.Header().Set("Content-Type", "application/json")
		// The configured model "qwopus3.6-27b" is NOT in this list.
		_, _ = w.Write([]byte(`{"data":[{"id":"gpt-4o"},{"id":"llama-3.1-70b"}]}`))
	}))
	defer ts.Close()

	a := &agent{
		settings: Settings{
			LLM: []LLMConnection{{
				Server:      ts.URL,
				Model:       "qwopus3.6-27b",
				Parallel:    ptr(1),
				ContextSize: ptr(128000), // keep the ctx gate quiet; not under test
			}},
		},
	}
	a.probeLLMEntry(context.Background())

	pr := a.connProbe[ts.URL+"\x00"+"qwopus3.6-27b"]
	if !pr.ModelKnown {
		t.Fatalf("ModelKnown: got false, want true (the server enumerated /v1/models)")
	}
	if pr.ModelLoaded {
		t.Errorf("ModelLoaded: got true, want false (configured id not in the list)")
	}
	if len(pr.AvailableModels) != 2 {
		t.Errorf("AvailableModels: got %v, want the two offered ids", pr.AvailableModels)
	}

	status := a.renderLLMStatus()
	for _, want := range []string{"qwopus3.6-27b", "isn't in its /v1/models list", "gpt-4o", "llama-3.1-70b"} {
		if !strings.Contains(status, want) {
			t.Errorf("renderLLMStatus output missing %q.\nGot:\n%s", want, status)
		}
	}
	if strings.Contains(status, "✅ llm[0]: qwopus3.6-27b") {
		t.Errorf("renderLLMStatus showed a bare ✅ for an unconfirmed model:\n%s", status)
	}
}

// llama-swap lists a model once and its other names under meta.llamaswap.aliases: a config
// with such a name works, and was told that its model isn't in the list.
func TestProbeKnowsAModelByItsAlias(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/v1/models") {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[
			{"id":"whisper","meta":{"llamaswap":{"aliases":["asr"],"type":"model"}}},
			{"id":"main","meta":{"llamaswap":{"aliases":["big-model","my-model"]}},"status":{"args":["-c","32768"]}},
			{"id":"bare","meta":null}]}`))
	}))
	defer ts.Close()
	for model, want := range map[string]probeResult{
		"my-model": {ModelLoaded: true, ContextSize: 32768},
		"main":     {ModelLoaded: true, ContextSize: 32768},
		"asr":      {ModelLoaded: true},
		"other":    {},
	} {
		got := probeViaModels(context.Background(), &LLMConnection{Server: ts.URL, Model: model})
		if !got.ModelKnown || got.ModelLoaded != want.ModelLoaded || got.ContextSize != want.ContextSize {
			t.Errorf("%s: known %v, loaded %v, context %d; want loaded %v, context %d", model, got.ModelKnown, got.ModelLoaded, got.ContextSize, want.ModelLoaded, want.ContextSize)
		}
	}
}

func TestProbeAllLLMsExplicitFalseHonoured(t *testing.T) {
	// llama-swap-style status.args with --mmproj: the probe alone would detect vision.
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/v1/models") {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"qwen-vl","status":{"args":["--mmproj","/path","--ctx-size","32768"]}}]}`))
	}))
	defer ts.Close()

	no := false
	a := &agent{
		settings: Settings{
			LLM: []LLMConnection{{
				Server:       ts.URL,
				Model:        "qwen-vl",
				Parallel:     ptr(1),
				ImageSupport: &no,
			}},
		},
	}
	a.probeLLMEntry(context.Background())

	if a.imagesSupported.Load() {
		t.Errorf("imagesSupported: probe detected vision but user explicitly disabled, config must win")
	}
}

// /props carries a per-slot n_ctx (default_generation_settings.n_ctx) and total_slots.
func llamaCppServer(perSlotCtx, totalSlots int) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "/v1/models"):
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen"}]}`))
		case strings.HasSuffix(r.URL.Path, "/props"):
			fmt.Fprintf(w, `{"default_generation_settings":{"n_ctx":%d},"total_slots":%d}`, perSlotCtx, totalSlots)
		default:
			http.NotFound(w, r)
		}
	}))
}

// The per-slot n_ctx is used directly, not divided by the slot count.
func TestProbeAllLLMsAutoDetectsSlots(t *testing.T) {
	ts := llamaCppServer(16384, 2)
	defer ts.Close()

	a := &agent{settings: Settings{LLM: []LLMConnection{{Server: ts.URL, Model: "qwen"}}}}
	a.probeLLMEntry(context.Background())

	if got := a.settings.LLM[0].Parallel; *got != 2 {
		t.Errorf("Parallel: got %d, want 2 (auto-detected from /props total_slots)", *got)
	}
	if a.mainSlotTokens.Load() != 16384 {
		t.Errorf("mainSlotTokens: got %d, want 16384 (per-slot n_ctx used directly, no division)", a.mainSlotTokens.Load())
	}
}

// The status quotes what the server reported, never a total derived as per-slot × slots.
func TestLLMStatusQuotesReportedContext(t *testing.T) {
	ts := llamaCppServer(65536, 2)
	defer ts.Close()

	a := &agent{settings: Settings{LLM: []LLMConnection{{Server: ts.URL, Model: "qwen"}}}}
	a.probeLLMEntry(context.Background())
	status := a.renderLLMStatus()
	if !strings.Contains(status, "65536 tokens/slot (per-slot n_ctx 65536 reported by the server") {
		t.Errorf("status should cite the reported per-slot n_ctx, got:\n%s", status)
	}
	if strings.Contains(status, "131072") {
		t.Errorf("status shows a made-up total 131072 (65536 × 2), got:\n%s", status)
	}
}

// Router mode: bare /props reports n_ctx=0; the model's comes from ?model=<id>. The id has a
// space and a ';' to prove the query is encoded.
func TestProbeAllLLMsRouterModelProps(t *testing.T) {
	const modelID = "q3 (a; b)"
	var gotModel atomic.Pointer[string] // written from the handler goroutine
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "/v1/models"):
			_, _ = w.Write([]byte(`{"data":[{"id":"q3"}]}`))
		case strings.HasSuffix(r.URL.Path, "/props"):
			if m := r.URL.Query().Get("model"); m != "" {
				gotModel.Store(&m) // real model props (router routed by ?model=)
				fmt.Fprint(w, `{"default_generation_settings":{"n_ctx":16384},"total_slots":2}`)
			} else {
				fmt.Fprint(w, `{"role":"router","default_generation_settings":{"n_ctx":0},"total_slots":0}`)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	a := &agent{settings: Settings{LLM: []LLMConnection{{Server: ts.URL, Model: modelID}}}}
	a.probeLLMEntry(context.Background())

	if got := gotModel.Load(); got == nil || *got != modelID {
		t.Fatalf("router ?model= param: got %v, want %q (encoding bug truncates at ';')", got, modelID)
	}
	if got := a.settings.LLM[0].Parallel; *got != 2 {
		t.Errorf("Parallel: got %d, want 2 (from ?model= /props total_slots)", *got)
	}
	if a.mainSlotTokens.Load() != 16384 {
		t.Errorf("mainSlotTokens: got %d, want 16384 (per-slot n_ctx from ?model= /props)", a.mainSlotTokens.Load())
	}
}

func TestProbeAllLLMsExplicitParallelWins(t *testing.T) {
	ts := llamaCppServer(16384, 4)
	defer ts.Close()

	a := &agent{settings: Settings{LLM: []LLMConnection{{Server: ts.URL, Model: "qwen", Parallel: ptr(1)}}}}
	a.probeLLMEntry(context.Background())

	if got := a.settings.LLM[0].Parallel; *got != 1 {
		t.Errorf("Parallel: got %d, want 1 (explicit value must not be overwritten by total_slots)", *got)
	}
}

func TestScaffoldSettings(t *testing.T) {
	t.Setenv("HOME", t.TempDir()) // a broken global link would be reported instead
	a, s := newTestAgent(t)
	path := filepath.Join(s.Cwd, sessionDir, "settings.toml")
	if _, err := os.Stat(path); err == nil {
		t.Fatal("precondition: no settings.toml should exist yet")
	}

	a.scaffoldSettings(context.Background(), s.Cwd, s.ID)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("scaffoldSettings did not create the skeleton: %v", err)
	}
	if len(data) == 0 || string(data) != defaultSettingsTOML {
		t.Errorf("skeleton doesn't match the embedded default (%d bytes)", len(data))
	}

	// A second call must not clobber an existing file.
	if err := os.WriteFile(path, []byte("# user edited\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a.scaffoldSettings(context.Background(), s.Cwd, s.ID)
	if again, _ := os.ReadFile(path); string(again) != "# user edited\n" {
		t.Error("scaffoldSettings clobbered an existing settings.toml")
	}
}

// A placeholder would shadow the real settings once the mount is fixed, so a broken global link is
// reported instead: the link, its target and the mount line that fixes it.
func TestScaffoldSettingsReportsBrokenGlobalLink(t *testing.T) {
	path := tempGlobalSettings(t)
	target := filepath.Join(t.TempDir(), "dotfiles", "settings.toml")
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	h := newTerminalHarness(t)
	h.agent.scaffoldSettings(context.Background(), h.sess.Cwd, h.sess.ID)

	content, _ := h.waitForKind(KindAgentMessage)["content"].(map[string]any)
	text, _ := content["text"].(string)
	for _, want := range []string{path, target, configMountAnchor} {
		if !strings.Contains(text, want) {
			t.Errorf("the report does not name %s:\n%s", want, text)
		}
	}
	if _, err := os.Lstat(filepath.Join(h.sess.Cwd, sessionDir, "settings.toml")); !os.IsNotExist(err) {
		t.Errorf("a placeholder was written beside a broken global link (err %v)", err)
	}
}

// Go needs no config (gofmt has no options), and an already-declared style is left alone.
func TestFormatterConfigNeeds(t *testing.T) {
	// A local prettier makes the installed gate pass without depending on the host PATH.
	proj := func(t *testing.T, files ...string) string {
		t.Helper()
		dir := t.TempDir()
		bin := filepath.Join(dir, "node_modules", ".bin")
		if err := os.MkdirAll(bin, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(bin, "prettier"), []byte("#!/bin/sh\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		for _, f := range files {
			if err := os.WriteFile(filepath.Join(dir, f), []byte("{}"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return dir
	}

	tests := []struct {
		name   string
		stacks []string
		files  []string
		want   []formatterConfigNeed
	}{
		{
			name:   "js project with nothing pinning its style",
			stacks: []string{"js"},
			want:   []formatterConfigNeed{{"prettier", ".prettierrc"}},
		},
		{
			name:   "ts and css are the same prettier, asked once",
			stacks: []string{"ts", "css"},
			want:   []formatterConfigNeed{{"prettier", ".prettierrc"}},
		},
		{
			name:   "prettier config present",
			stacks: []string{"ts"},
			files:  []string{".prettierrc"},
		},
		{
			name:   "editorconfig counts as pinned",
			stacks: []string{"js"},
			files:  []string{".editorconfig"},
		},
		{
			name:   "go project is already pinned by gofmt",
			stacks: []string{"go"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := formatterConfigNeeds(tc.stacks, proj(t, tc.files...))
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("got %+v, want %+v", got, tc.want)
			}
		})
	}

	// Skipped on a machine with a global prettier, where the gate legitimately passes.
	t.Run("formatter not installed", func(t *testing.T) {
		dir := t.TempDir()
		if prettierBin(dir) != "" {
			t.Skip("prettier is on PATH here")
		}
		if got := formatterConfigNeeds([]string{"js"}, dir); got != nil {
			t.Errorf("got %+v, want nothing offered for an uninstalled formatter", got)
		}
	})

	t.Run("c project without clang-format config", func(t *testing.T) {
		dir := t.TempDir()
		got := formatterConfigNeeds([]string{"c"}, dir)
		if !onPath("clang-format") {
			if got != nil {
				t.Errorf("got %+v with no clang-format installed, want nothing", got)
			}
			return
		}
		want := []formatterConfigNeed{{"clang-format", ".clang-format"}}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("got %+v, want %+v", got, want)
		}
		if err := os.WriteFile(filepath.Join(dir, ".clang-format"), []byte("BasedOnStyle: GNU\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := formatterConfigNeeds([]string{"c"}, dir); got != nil {
			t.Errorf("got %+v with a .clang-format present, want nothing", got)
		}
	})
}

// Nothing is scaffolded either way.
func TestEmptyProject(t *testing.T) {
	dir := t.TempDir()
	if !isEmptyProject(dir) {
		t.Fatal("expected fresh tempdir to be empty")
	}

	if _, err := newSession(dir); err != nil { // creates .codehalter/, no sources
		t.Fatalf("newSession: %v", err)
	}
	if !isEmptyProject(dir) {
		t.Error("expected dir with only .codehalter/ to still count as empty")
	}

	if _, err := os.Stat(filepath.Join(dir, "Makefile")); err == nil {
		t.Error("bootstrap must be deferred: no Makefile should be written")
	}

	populated := t.TempDir()
	if err := os.WriteFile(filepath.Join(populated, "main.go"), []byte("package main\n"), 0644); err != nil {
		t.Fatalf("seed: %v", err)
	}
	if isEmptyProject(populated) {
		t.Error("expected dir with main.go to not be empty")
	}
}

func TestRenderLLMStatusNamesPurpose(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	}))
	defer ts.Close()
	base := LLMConnection{Server: ts.URL, Model: "m", Parallel: ptr(1), ContextSize: ptr(128000)}
	status := func(conns ...LLMConnection) string {
		a := &agent{settings: Settings{LLM: conns}}
		a.probeLLMEntry(context.Background())
		return a.renderLLMStatus()
	}

	alone := status(base)
	if !strings.Contains(alone, "llm[0]: m @ "+ts.URL+" (parallel=1) · the session (planning, execution, documentation) and its background notes") {
		t.Errorf("the one entry must carry everything:\n%s", alone)
	}
	// A settings file with more entries: the rest are named as ignored, not listed as servers.
	a := &agent{settings: Settings{LLM: []LLMConnection{base}, ignoredLLM: 1, path: "/x/settings.toml"}}
	a.probeLLMEntry(context.Background())
	if got := a.renderLLMStatus(); !strings.Contains(got, "1 further [[llm]] entry is in /x/settings.toml ignored") || !strings.Contains(got, `purpose = "summary"`) {
		t.Errorf("an ignored entry must be named:\n%s", got)
	}
}

// Reloading the file must keep what was learned about the server: the probed parallel.
func TestSettingsReloadKeepsWhatWasLearned(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	ts := llamaCppServer(65536, 2)
	defer ts.Close()
	a, s := newTestAgent(t)
	if err := os.MkdirAll(filepath.Join(s.Cwd, ".codehalter"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf("[[llm]]\nserver = %q\nmodel = \"qwen\"\n", ts.URL)
	if err := os.WriteFile(filepath.Join(s.Cwd, ".codehalter", "settings.toml"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	for turn := 1; turn <= 2; turn++ {
		a.ensureLLM(context.Background(), s, s.ID)
		if p := a.settings.LLM[0].Parallel; p == nil || *p != 2 {
			t.Fatalf("turn %d: parallel = %v, want 2 from the probe", turn, p)
		}
	}
	// Opening another thread reloads the settings file; what was learned still holds.
	other, err := newSession(s.Cwd)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.initSession(s.Cwd, other, nil); err != nil {
		t.Fatal(err)
	}
	a.ensureLLM(context.Background(), s, s.ID)
	if p := a.settings.LLM[0].Parallel; p == nil || *p != 2 || cap(a.connSem) != 2 {
		t.Fatalf("after another session opened: parallel = %v, want 2 from the probe", p)
	}
}

// A gateway answers bare /props with a 404 and the model's own with its size. The size is asked
// for that way only when nothing else gave it: a configured one must not wait for a model to load.
func TestProbePropsByModelAfterA404(t *testing.T) {
	for _, tc := range []struct {
		name   string
		size   *int
		models string
		asked  int32
		want   int64
	}{
		{"size known from nowhere else", nil, `{"data":[{"id":"other"}]}`, 1, 65536},
		{"size configured", ptr(40000), `{"data":[{"id":"other"}]}`, 0, 40000},
		{"size in /v1/models", nil, `{"data":[{"id":"m","status":{"args":["-c","50000"]}}]}`, 0, 50000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var asked atomic.Int32
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case strings.HasSuffix(r.URL.Path, "/v1/models"):
					fmt.Fprint(w, tc.models)
				case strings.HasSuffix(r.URL.Path, "/props") && r.URL.Query().Get("model") == "m":
					asked.Add(1)
					fmt.Fprint(w, `{"default_generation_settings":{"n_ctx":65536},"total_slots":2,"modalities":{"vision":true}}`)
				default:
					http.NotFound(w, r)
				}
			}))
			defer ts.Close()
			a := &agent{settings: Settings{LLM: []LLMConnection{{Server: ts.URL, Model: "m", ContextSize: tc.size}}}}
			a.probeLLMEntry(context.Background())
			if got := a.mainSlotTokens.Load(); got != tc.want || asked.Load() != tc.asked {
				t.Errorf("mainSlotTokens = %d, want %d; ?model= asked %d times, want %d", got, tc.want, asked.Load(), tc.asked)
			}
		})
	}
}

// With a client that answers Retry at once, the probe is repeated a few times with pauses, then
// given up with the reason, which the next prompt reports instead of running. A server that has
// come up since is used again.
func TestEnsureLLMGivesUpWithNobodyThere(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	old := llmRetryPauses
	llmRetryPauses = []time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	defer func() { llmRetryPauses = old }()
	var probes atomic.Int32
	var up atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/v1/models"):
			probes.Add(1)
			fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
		case strings.HasSuffix(r.URL.Path, "/props") && up.Load():
			fmt.Fprint(w, `{"default_generation_settings":{"n_ctx":65536},"total_slots":1}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()
	a, s := newTestAgent(t)
	answerFirstOption(t, a)
	if err := os.MkdirAll(filepath.Join(s.Cwd, ".codehalter"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf("[[llm]]\nserver = %q\nmodel = \"m\"\n", ts.URL)
	if err := os.WriteFile(filepath.Join(s.Cwd, ".codehalter", "settings.toml"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	a.ensureLLM(context.Background(), s, s.ID)
	if got := probes.Load(); got != 4 || !strings.Contains(s.llmProblem, "context size") {
		t.Fatalf("probes = %d, want 4 (one, and one after each pause); problem = %q", got, s.llmProblem)
	}
	_, err := a.Prompt(context.Background(), PromptRequest{SessionId: s.ID, Content: []ContentBlock{{Type: "text", Text: "hi"}}})
	if err == nil || !strings.Contains(err.Error(), "no usable LLM") || probes.Load() != 5 {
		t.Errorf("prompt after giving up: err = %v, probes = %d, want 5 (one more look)", err, probes.Load())
	}
	up.Store(true)
	a.ensureLLM(context.Background(), s, s.ID)
	if s.llmProblem != "" || a.mainSlotTokens.Load() != 65536 {
		t.Errorf("the server is up: problem = %q, tokens = %d", s.llmProblem, a.mainSlotTokens.Load())
	}
}
