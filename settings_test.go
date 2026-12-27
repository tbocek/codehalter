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

// tempGlobalSettings points HOME at a temp dir and returns the global settings.toml in it, not yet
// created, in an existing folder.
func tempGlobalSettings(t *testing.T) string {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	path, err := globalSettingsPath()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestEnsureGlobalSettings(t *testing.T) {
	path := tempGlobalSettings(t)
	if err := os.Remove(filepath.Dir(path)); err != nil { // the folder is created too
		t.Fatal(err)
	}
	if err := ensureGlobalSettings(); err != nil {
		t.Fatalf("nothing there: %v", err)
	}
	info, err := os.Lstat(path)
	if err != nil {
		t.Fatalf("not created: %v", err)
	}
	if info.Size() != 0 || info.Mode() != 0o600 {
		t.Errorf("created with size %d and mode %v, want an empty 0600 file", info.Size(), info.Mode())
	}

	if err := os.WriteFile(path, []byte("[[llm]]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := ensureGlobalSettings(); err != nil {
		t.Fatalf("existing file: %v", err)
	}
	if got, _ := os.ReadFile(path); string(got) != "[[llm]]\n" {
		t.Errorf("an existing file was changed to %q", got)
	}

	// A broken link stays as it is, and its target is not created through it.
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(t.TempDir(), "settings.toml")
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	if err := ensureGlobalSettings(); err != nil {
		t.Fatalf("broken link: %v", err)
	}
	if got, err := os.Readlink(path); err != nil || got != target {
		t.Errorf("the link now reads %q (%v), want %q", got, err, target)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Errorf("the target was created through the link (err %v)", err)
	}
	// So does a working one, content included.
	if err := os.WriteFile(target, []byte("[[llm]]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := ensureGlobalSettings(); err != nil {
		t.Fatalf("working link: %v", err)
	}
	link, _ := os.Readlink(path)
	if got, _ := os.ReadFile(path); link != target || string(got) != "[[llm]]\n" {
		t.Errorf("a working link was changed: reads %q, content %q", link, got)
	}
}

// The empty file is only the mount source. Taken for settings, it would keep ensureLLM from
// scaffolding the project file and leave the user at "LLM not reachable".
func TestEmptyGlobalSettingsCountAsAbsent(t *testing.T) {
	path := tempGlobalSettings(t)
	cwd := t.TempDir()
	if err := ensureGlobalSettings(); err != nil {
		t.Fatal(err)
	}
	if s, err := loadSettings(cwd); err != nil || s.path != "" {
		t.Errorf("empty: loadSettings path = %q, err = %v, want no file in use", s.path, err)
	}
	if _, err := loadGlobalSettings(); err == nil {
		t.Error("empty: loadGlobalSettings must report that there is none")
	}
	if got := hashSettingsFiles(cwd); got != "" {
		t.Errorf("empty: hash = %q, want none, as with no file", got)
	}
	if got := renderSettingsSources(cwd); !strings.Contains(got, "absent: `"+path+"`") {
		t.Errorf("empty: %q does not list the global file as absent", got)
	}

	if err := os.WriteFile(path, []byte("[[llm]]\nserver = \"http://g.example\"\nmodel = \"m\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if s, err := loadSettings(cwd); err != nil || s.path != path || len(s.LLM) != 1 {
		t.Errorf("filled: loadSettings = %+v, err = %v, want the global file", s, err)
	}
	if s, err := loadGlobalSettings(); err != nil || len(s.LLM) != 1 {
		t.Errorf("filled: loadGlobalSettings = %+v, err = %v", s, err)
	}
}

func TestSymlinkedGlobalSettings(t *testing.T) {
	path := tempGlobalSettings(t)
	cwd := t.TempDir()
	target := filepath.Join(t.TempDir(), "settings.toml")
	if err := os.WriteFile(target, []byte("[[llm]]\nserver = \"http://g.example\"\nmodel = \"m\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	if s, err := loadSettings(cwd); err != nil || s.path != path || len(s.LLM) != 1 {
		t.Errorf("working link: loadSettings = %+v, err = %v, want the global file", s, err)
	}

	if err := os.Remove(target); err != nil {
		t.Fatal(err)
	}
	if s, err := loadSettings(cwd); err != nil || s.path != "" {
		t.Errorf("broken link: loadSettings path = %q, err = %v, want no file in use", s.path, err)
	}
	got := renderSettingsSources(cwd)
	for _, want := range []string{"broken link: `" + path + "`", target, configMountAnchor} {
		if !strings.Contains(got, want) {
			t.Errorf("broken link: %q does not contain %q", got, want)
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
	if _, set := s.Conn().Params["chat_template_kwargs"]; set {
		t.Errorf("the seed params must leave reasoning as the template has it: %v", s.Conn().Params)
	}
}
