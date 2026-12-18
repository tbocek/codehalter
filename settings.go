package main

import (
	"encoding/json"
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

// Per-role sampler params share one prefix cache because samplers never enter the KV cache key.
type LLMConnection struct {
	// Server is the base URL (host root plus any proxy prefix), without /v1/chat/completions.
	Server string `toml:"server"`
	APIKey string `toml:"api_key,omitempty"`
	Model  string `toml:"model"`
	Tag    string `toml:"tag,omitempty"`

	// Parallel is held per LLM call, not during tool dispatch; probeAllLLMs fills it from
	// llama.cpp total_slots when unset.
	Parallel *int `toml:"parallel,omitempty"`
	// Params is the one sampler table: every call reasons and is sent with it, whatever
	// the phase, so a turn has one prompt rendering.
	Params map[string]any `toml:"params,omitempty"`

	// ContextSize overrides probing; required for backends without llama.cpp-style discovery.
	ContextSize *int `toml:"context_size,omitempty"`
	// ImageSupport nil means probe via /props or /v1/models launch args.
	ImageSupport *bool `toml:"image_support,omitempty"`

	// ExtraBody is the role-resolved params, set at runtime by ConnAt.
	ExtraBody map[string]any `toml:"-"`

	// Slot is a display index only, numbered across entries by slot (slotBase): a first
	// entry with parallel=4 is llm[0] to llm[3], foreground llm[0] and background llm[1],
	// and the second entry starts at llm[4]. llama.cpp picks the real KV slot.
	Slot int `toml:"-"`

	// noTurnStats keeps a warm call's prefill out of the stats of a turn started meanwhile.
	noTurnStats bool

	// cacheLineage opts into the rewind check; only calls sharing a history (the tool loop) qualify.
	cacheLineage bool
}

// samplerParams never reach the chat template, so they don't change the rendered prompt.
// Every other params key is assumed to.
var samplerParams = map[string]bool{
	"frequency_penalty": true, "max_tokens": true, "min_p": true,
	"n": true, "presence_penalty": true, "repeat_penalty": true,
	"seed": true, "stop": true, "temperature": true, "top_k": true, "top_p": true,
	// tool_choice only adds a grammar; the rendered prompt is unchanged.
	"tool_choice": true,
}

// renderKey fingerprints the template-affecting params so a detected cache rewind can
// name its cause. "" means none are configured.
func renderKey(extra map[string]any) string {
	keep := map[string]any{}
	for k, v := range extra {
		if !samplerParams[k] {
			keep[k] = v
		}
	}
	if len(keep) == 0 {
		return ""
	}
	// encoding/json sorts map keys, so the key is deterministic.
	b, err := json.Marshal(keep)
	if err != nil {
		return ""
	}
	return string(b)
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

// Selection is whole-file, never a merge: the first existing candidate wins.
type settingsSource struct {
	Path   string
	Scope  string // "project" | "global"
	Exists bool
	Active bool
}

func settingsSources(cwd string) []settingsSource {
	out := []settingsSource{{Path: filepath.Join(cwd, sessionDir, "settings.toml"), Scope: "project"}}
	if path, err := globalConfigPath("settings.toml"); err == nil {
		out = append(out, settingsSource{Path: path, Scope: "global"})
	}
	claimed := false
	for i := range out {
		if _, err := os.Stat(out[i].Path); err != nil {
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
		default:
			fmt.Fprintf(&b, "· absent: `%s` (%s)\n\n", src.Path, src.Scope)
		}
	}
	if !found {
		b.WriteString("🟡 No settings.toml at either path: codehalter cannot run a turn until one exists.\n\n")
	}
	return b.String()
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

// globalConfigPath is ~/.config/codehalter/<name>.
func globalConfigPath(name string) (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".config", "codehalter", name), nil
}

func loadGlobalSettings() (Settings, error) {
	globalPath, err := globalConfigPath("settings.toml")
	if err != nil {
		return Settings{}, err
	}
	if _, err := os.Stat(globalPath); err != nil {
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

func (s *Settings) ConnAt(idx int, role string) *LLMConnection {
	if idx < 0 || idx >= len(s.LLM) {
		return nil
	}
	c := s.LLM[idx]
	c.ExtraBody = c.Params
	c.Tag = role
	c.Slot = s.slotBase(idx)
	return &c
}

// slotBase is entry idx's first display slot: the slots of the entries before it come first.
func (s *Settings) slotBase(idx int) int {
	n := 0
	for i := 0; i < idx && i < len(s.LLM); i++ {
		n += s.LLM[i].parallelCap()
	}
	return n
}

// slotLabel names entry idx by its display slots: llm[4], or llm[0-3] for parallel=4.
func (s *Settings) slotLabel(idx int) string {
	base, n := s.slotBase(idx), s.LLM[idx].parallelCap()
	if n > 1 {
		return fmt.Sprintf("llm[%d-%d]", base, base+n-1)
	}
	return fmt.Sprintf("llm[%d]", base)
}
