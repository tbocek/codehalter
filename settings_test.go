package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/BurntSushi/toml"
)

// Whole-file selection, never a merge.
func TestLoadSettingsProjectLocalFirst(t *testing.T) {
	t.Setenv("HOME", t.TempDir()) // isolate the global dir from the developer's
	cwd := t.TempDir()
	localPath := filepath.Join(cwd, sessionDir, "settings.toml")
	if err := os.MkdirAll(filepath.Dir(localPath), 0o755); err != nil {
		t.Fatal(err)
	}
	globalPath := filepath.Join(os.Getenv("HOME"), ".config", "codehalter", "settings.toml")
	if err := os.MkdirAll(filepath.Dir(globalPath), 0o755); err != nil {
		t.Fatal(err)
	}
	writeLocal := func() {
		t.Helper()
		cfg := "[[llm]]\nserver = \"http://local.example\"\nmodel = \"local-model\"\n"
		if err := os.WriteFile(localPath, []byte(cfg), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeGlobal := func() {
		t.Helper()
		cfg := "[[llm]]\nserver = \"http://g.example\"\nmodel = \"global-model\"\n"
		if err := os.WriteFile(globalPath, []byte(cfg), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	writeLocal()
	writeGlobal()
	s, err := loadSettings(cwd)
	if err != nil {
		t.Fatalf("loadSettings(both): %v", err)
	}
	if s.path != localPath {
		t.Errorf("both files: path = %q, want project-local %q", s.path, localPath)
	}
	if len(s.LLM) != 1 || s.LLM[0].Model != "local-model" {
		t.Errorf("both files: LLM = %+v, want one entry with model local-model", s.LLM)
	}

	if err := os.Remove(localPath); err != nil {
		t.Fatal(err)
	}
	s, err = loadSettings(cwd)
	if err != nil {
		t.Fatalf("loadSettings(global only): %v", err)
	}
	if s.path != globalPath {
		t.Errorf("global only: path = %q, want %q", s.path, globalPath)
	}
	if len(s.LLM) != 1 || s.LLM[0].Model != "global-model" {
		t.Errorf("global only: LLM = %+v, want one entry with model global-model", s.LLM)
	}

	if err := os.Remove(globalPath); err != nil {
		t.Fatal(err)
	}
	writeLocal()
	s, err = loadSettings(cwd)
	if err != nil {
		t.Fatalf("loadSettings(local only): %v", err)
	}
	if s.path != localPath {
		t.Errorf("local only: path = %q, want %q", s.path, localPath)
	}
	if len(s.LLM) != 1 || s.LLM[0].Model != "local-model" {
		t.Errorf("local only: LLM = %+v, want one entry with model local-model", s.LLM)
	}
}

// The losing file must still be named: users edit the global file while a forgotten local copy is read.
func TestRenderSettingsSourcesMarksShadowed(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	globalPath := filepath.Join(home, ".config", "codehalter", "settings.toml")
	if err := os.MkdirAll(filepath.Dir(globalPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(globalPath, []byte("[[llm]]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cwd := t.TempDir()
	localPath := filepath.Join(cwd, sessionDir, "settings.toml")

	got := renderSettingsSources(cwd)
	if !strings.Contains(got, "✅ in use: `"+globalPath+"`") {
		t.Errorf("global-only: %q does not mark the global file in use", got)
	}
	if !strings.Contains(got, "absent: `"+localPath+"`") {
		t.Errorf("global-only: %q does not list the absent project path", got)
	}

	if err := os.MkdirAll(filepath.Dir(localPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(localPath, []byte("[[llm]]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got = renderSettingsSources(cwd)
	if !strings.Contains(got, "✅ in use: `"+localPath+"`") {
		t.Errorf("both: %q does not mark the project file in use", got)
	}
	if !strings.Contains(got, "❕ shadowed: `"+globalPath+"`") {
		t.Errorf("both: %q does not name the shadowed global file", got)
	}

	if err := os.Remove(localPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(globalPath); err != nil {
		t.Fatal(err)
	}
	if got = renderSettingsSources(cwd); !strings.Contains(got, "No settings.toml at either path") {
		t.Errorf("neither: %q does not say no settings file was found", got)
	}
}

// Anything that is not a sampler, unknown fields included, counts as a rendering change.
func TestRenderKey(t *testing.T) {
	type m = map[string]any
	for _, c := range []struct {
		name string
		a, b m
		same bool
	}{
		{"samplers never enter the key", m{"temperature": 1.0, "top_p": 0.95, "max_tokens": 8000}, nil, true},
		// llama.cpp turns tool_choice into a grammar and leaves the prompt tokens alone.
		{"tool_choice is a grammar", m{"temperature": 0.7, "tool_choice": "required"}, m{"tool_choice": "none"}, true},
		// Map iteration order is random; a flapping key would report a rewind every other call.
		{"canonical", m{"temperature": 1.0, "chat_template_kwargs": m{"preserve_thinking": true, "enable_thinking": true}},
			m{"temperature": 0.6, "chat_template_kwargs": m{"enable_thinking": true, "preserve_thinking": true}}, true},
		{"chat_template_kwargs count", m{"chat_template_kwargs": m{"enable_thinking": false}}, m{"temperature": 0.7}, false},
		{"unknown fields count", m{"reasoning_effort": "low"}, nil, false},
	} {
		if ka, kb := renderKey(c.a), renderKey(c.b); (ka == kb) != c.same {
			t.Errorf("%s: %q vs %q, want same=%v", c.name, ka, kb, c.same)
		}
	}
}

// The seed file gives the entry one sampler table and none of the retired keys, and
// codehalter adds nothing of its own to it: no chat_template_kwargs, so no second rendering.
func TestSeedSettingsHaveOneSamplerTable(t *testing.T) {
	var s Settings
	md, err := toml.Decode(defaultSettingsTOML, &s)
	if err != nil {
		t.Fatalf("decode res/settings.toml: %v", err)
	}
	if len(s.LLM) != 1 || len(s.LLM[0].Params) == 0 {
		t.Fatalf("res/settings.toml must declare one [[llm]] entry with params, got %+v", s.LLM)
	}
	if un := md.Undecoded(); len(un) > 0 {
		t.Errorf("res/settings.toml has keys codehalter does not read: %v", un)
	}
	for _, role := range []string{"thinking", "execute"} {
		c := s.ConnAt(0, role)
		if _, set := c.ExtraBody["chat_template_kwargs"]; set || c.ExtraBody["temperature"] != s.LLM[0].Params["temperature"] {
			t.Errorf("%s: body = %v, want the entry's params as they are", role, c.ExtraBody)
		}
	}
}
