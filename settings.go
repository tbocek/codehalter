package main

import (
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/BurntSushi/toml"
)

// defaultMaxTokens bounds a completion that loops within one round trip, which the
// tool-loop iteration cap cannot.
const defaultMaxTokens = 8192

type Settings struct {
	// LLM[0] runs the foreground session and its KV cache holds the conversation, so
	// background work avoids it.
	LLM []LLMConnection `toml:"llm"`

	// Prewarm caches the prompt prefix with a 1-token call at session open. nil means on.
	Prewarm *bool `toml:"prewarm,omitempty"`

	// UpdateCheck nil means on; CODEHALTER_UPDATE=skip disables it for one run.
	UpdateCheck *bool `toml:"update_check,omitempty"`

	path string
	// ignoredLLM counts the [[llm]] entries after the first, which nothing uses.
	ignoredLLM int
	// retired names the keys of an older file that are no longer read (see retiredLLMKeys).
	retired []string
}

// LLMConnection is the one [[llm]] entry; every call is sent on it with its params.
type LLMConnection struct {
	// Server is the base URL (host root plus any proxy prefix), without /v1/chat/completions.
	Server string `toml:"server"`
	APIKey string `toml:"api_key,omitempty"`
	Model  string `toml:"model"`

	// Parallel is held per LLM call, not during tool dispatch; probeLLMEntry fills it from
	// llama.cpp total_slots when unset.
	Parallel *int `toml:"parallel,omitempty"`
	// Params is the one sampler table: every call reasons and is sent with it, whatever
	// the phase, so a turn has one prompt rendering.
	Params map[string]any `toml:"params,omitempty"`

	// ContextSize overrides probing; required for backends without llama.cpp-style discovery.
	ContextSize *int `toml:"context_size,omitempty"`
	// ImageSupport nil means probe via /props or /v1/models launch args.
	ImageSupport *bool `toml:"image_support,omitempty"`

	// Slot is a display index only: foreground work shows as llm[0], background work as
	// llm[1] when the entry has two or more slots. llama.cpp picks the real KV slot.
	Slot int `toml:"-"`

	// noTurnStats keeps a warm call's prefill out of the stats of a turn started meanwhile.
	noTurnStats bool

	// cacheLineage opts into the rewind check; only calls sharing a history (the tool loop) qualify.
	cacheLineage bool
}

func (c *LLMConnection) endpoint(path string) string {
	return strings.TrimRight(c.Server, "/") + path
}

func (c *LLMConnection) parallelCap() int {
	if c.Parallel != nil && *c.Parallel >= 1 {
		return *c.Parallel
	}
	return 1
}

// takesImages: the setting wins, since a server without /props (Halogen) cannot report vision.
func (c *LLMConnection) takesImages(p probeResult) bool {
	if c != nil && c.ImageSupport != nil {
		return *c.ImageSupport
	}
	return p.ImageSupport
}

// Selection is whole-file, never a merge: the first existing candidate wins.
type settingsSource struct {
	Path   string
	Scope  string // "project" | "global"
	Exists bool
	Active bool
	// BrokenLink is the target of a global symlink that cannot be followed here.
	BrokenLink string
}

func settingsSources(cwd string) []settingsSource {
	out := []settingsSource{{Path: filepath.Join(cwd, sessionDir, "settings.toml"), Scope: "project"}}
	if path, err := globalSettingsPath(); err == nil {
		out = append(out, settingsSource{Path: path, Scope: "global"})
	}
	claimed := false
	for i := range out {
		global := out[i].Scope == "global"
		info, err := os.Stat(out[i].Path)
		if err != nil && global {
			out[i].BrokenLink, _ = os.Readlink(out[i].Path) // "" when it is no link
		}
		// An empty global file is only a mount source (ensureGlobalSettings), so it counts as absent.
		if err != nil || global && info.Size() == 0 {
			continue
		}
		out[i].Exists = true
		out[i].Active = !claimed
		claimed = true
	}
	return out
}

// renderSettingsSources reads disk, not the loaded Settings, so it reflects files changed since load.
func renderSettingsSources(cwd string) string {
	var b strings.Builder
	b.WriteString("**Settings**\n\n")
	found := false
	for _, src := range settingsSources(cwd) {
		switch {
		case src.Active:
			found = true
			fmt.Fprintf(&b, "✅ in use: `%s` (%s)\n\n", src.Path, src.Scope)
		case src.Exists:
			fmt.Fprintf(&b, "❕ shadowed: `%s` (%s): the file above wins, this one is never read.\n\n", src.Path, src.Scope)
		case src.BrokenLink != "":
			b.WriteString(src.brokenLinkNote())
		default:
			fmt.Fprintf(&b, "· absent: `%s` (%s)\n\n", src.Path, src.Scope)
		}
	}
	if !found {
		b.WriteString("🟡 No settings.toml at either path: codehalter cannot run a turn until one exists.\n\n")
	}
	return b.String()
}

// brokenLinkNote names the fix too: a devcontainer.json that mounts the folder brings the link into
// the container without its target.
func (s settingsSource) brokenLinkNote() string {
	return fmt.Sprintf("🟡 broken link: `%s` (%s) points to `%s`, which does not exist here. If the link works on the host, "+
		"devcontainer.json mounts the folder and not the file. Replace that line in its `mounts` with this one, then rebuild the container:\n\n"+
		"```\n%s\n```\n\n", s.Path, s.Scope, s.BrokenLink, configMountAnchor)
}

// loadSettings returns an empty Settings and nil error when no file exists.
func loadSettings(cwd string) (Settings, error) {
	for _, s := range settingsSources(cwd) {
		if s.Active {
			return decodeSettings(s.Path)
		}
	}
	return Settings{}, nil
}

// globalSettingsPath is ~/.config/codehalter/settings.toml.
func globalSettingsPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".config", "codehalter", "settings.toml"), nil
}

// ensureGlobalSettings creates an empty global settings.toml when nothing is there: the devcontainer
// mounts the file, and a missing bind source fails the container start. O_EXCL keeps an existing file
// and does not follow a symlink, even a broken one. 0600 because an api_key may be written into it.
func ensureGlobalSettings() error {
	path, err := globalSettingsPath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if errors.Is(err, os.ErrExist) {
		return nil
	}
	if err != nil {
		return err
	}
	return f.Close()
}

func loadGlobalSettings() (Settings, error) {
	globalPath, err := globalSettingsPath()
	if err != nil {
		return Settings{}, err
	}
	if info, err := os.Stat(globalPath); err != nil || info.Size() == 0 {
		return Settings{}, fmt.Errorf("no global settings.toml at %s", globalPath)
	}
	return decodeSettings(globalPath)
}

// retiredLLMKeys are [[llm]] keys from before every phase reasoned on one sampler: the
// two role tables, the ways to turn reasoning off, and the summary server's mark. A file
// that still has them loads, and the start-up banner names them.
var retiredLLMKeys = map[string]bool{
	"params_thinking": true, "params_execute": true, "thinking_off": true, "execute_thinking": true, "purpose": true,
}

func decodeSettings(path string) (Settings, error) {
	var s Settings
	md, err := toml.DecodeFile(path, &s)
	if err != nil {
		return s, fmt.Errorf("loading %s: %w", path, err)
	}
	// BurntSushi silently drops unknown keys, so a typo like `url` would otherwise
	// surface much later as an opaque probe error.
	for _, key := range md.Undecoded() {
		if name := key[len(key)-1]; retiredLLMKeys[name] {
			if !slices.Contains(s.retired, name) {
				s.retired = append(s.retired, name)
			}
			continue
		}
		slog.Warn("unknown settings key (ignored, check for a typo)", "key", key.String(), "file", path)
	}
	if len(s.retired) > 0 {
		slices.Sort(s.retired)
		slog.Warn("settings keys that are no longer read (ignored): every call uses the entry's params", "keys", s.retired, "file", path)
	}
	// One entry runs everything: planning, execution, documentation and the background
	// notes, all on one cache. Further entries had one use, a server for the summaries.
	if len(s.LLM) > 1 {
		slog.Warn("only the first [[llm]] entry is used (the others are ignored): background work runs on it too", "ignored", len(s.LLM)-1, "file", path)
		s.ignoredLLM = len(s.LLM) - 1
		s.LLM = s.LLM[:1]
	}
	s.path = path
	return s, nil
}

func (a *agent) prewarmEnabled() bool {
	a.cfgMu.RLock()
	defer a.cfgMu.RUnlock()
	return a.settings.Prewarm == nil || *a.settings.Prewarm
}

// Conn is a copy of the one [[llm]] entry, nil when there is none.
func (s *Settings) Conn() *LLMConnection {
	if len(s.LLM) == 0 {
		return nil
	}
	c := s.LLM[0]
	return &c
}

// slotLabel names the entry by its display slots: llm[0], or llm[0-3] for parallel=4.
func (s *Settings) slotLabel() string {
	if n := s.LLM[0].parallelCap(); n > 1 {
		return fmt.Sprintf("llm[0-%d]", n-1)
	}
	return "llm[0]"
}
