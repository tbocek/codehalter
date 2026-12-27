package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
)

// The launcher translates devcontainer.json into a compose file: compose recreates the container
// when its definition changes, `docker run` would not. It is not a devcontainer implementation:
// keys compose cannot express are refused by name rather than silently dropped.

const launcherService = "dev"

// keepAlive replaces the image CMD, which would exit at once. `sleep & wait` acts on TERM
// immediately, and busybox sleep (Alpine) has no `infinity`.
var keepAlive = []string{"/bin/sh", "-c", `trap 'exit 0' TERM; while sleep 3600 & wait $!; do :; done`}

var dcImplemented = map[string]bool{
	"image": true, "build": true, "dockerFile": true, "context": true,
	"runArgs": true, "containerEnv": true, "remoteEnv": true,
	"containerUser": true, "remoteUser": true, "mounts": true,
	"workspaceFolder": true, "workspaceMount": true, "forwardPorts": true,
	"overrideCommand": true, "init": true, "privileged": true,
	"capAdd": true, "securityOpt": true, "shutdownAction": true,
	"dockerComposeFile": true, "service": true, "runServices": true,
}

var dcCosmetic = map[string]bool{
	"name": true, "customizations": true, "portsAttributes": true,
	"otherPortsAttributes": true, "hostRequirements": true, "waitFor": true,
}

// dcNoted keys are warned about, not refused: both are spec defaults, so naming them rarely
// changes anything.
var dcNoted = map[string]string{
	"updateRemoteUserUID": "the container user keeps the uid baked into the image, so files written in the workspace may not end up owned by you",
	"userEnvProbe":        "commands run with the image's environment, not one probed from a login shell",
}

// Every string in here has already been through variable substitution.
type devcontainerConfig struct {
	Image string `json:"image"`
	Build struct {
		Dockerfile string            `json:"dockerfile"`
		Context    string            `json:"context"`
		Target     string            `json:"target"`
		Args       map[string]string `json:"args"`
	} `json:"build"`
	// Pre-spec spelling, still accepted by the devcontainer CLI.
	DockerFile string `json:"dockerFile"`
	Context    string `json:"context"`

	RunArgs         []string          `json:"runArgs"`
	ContainerEnv    map[string]string `json:"containerEnv"`
	RemoteEnv       map[string]string `json:"remoteEnv"`
	ContainerUser   string            `json:"containerUser"`
	RemoteUser      string            `json:"remoteUser"`
	Mounts          []json.RawMessage `json:"mounts"`
	WorkspaceFolder string            `json:"workspaceFolder"`
	WorkspaceMount  string            `json:"workspaceMount"`
	ForwardPorts    []any             `json:"forwardPorts"`
	OverrideCommand *bool             `json:"overrideCommand"`
	Init            *bool             `json:"init"`
	Privileged      *bool             `json:"privileged"`
	CapAdd          []string          `json:"capAdd"`
	SecurityOpt     []string          `json:"securityOpt"`
	ShutdownAction  string            `json:"shutdownAction"`

	// Compose flavour: the user's compose files are used as they are, so none of the above apply.
	ComposeFiles []string `json:"-"`
	Service      string   `json:"service"`
	RunServices  []string `json:"runServices"`

	path      string
	dir       string // base for relative paths
	workspace string // absolute, on the host
	notes     []string
}

type unsupportedConfig struct {
	path string
	keys []string
}

func (e *unsupportedConfig) Error() string {
	return fmt.Sprintf("%s uses %s, which the built-in launcher does not implement",
		e.path, strings.Join(e.keys, ", "))
}

// stripJSONC removes comments and trailing commas. Two passes, because a trailing comma only
// shows once the comment after it is gone; both track strings so a // inside a URL survives.
func stripJSONC(src []byte) []byte {
	src = bytes.TrimPrefix(src, []byte("\xef\xbb\xbf")) // UTF-8 BOM
	out := make([]byte, 0, len(src))
	inStr, esc := false, false
	for i := 0; i < len(src); i++ {
		c := src[i]
		if inStr {
			out = append(out, c)
			switch {
			case esc:
				esc = false
			case c == '\\':
				esc = true
			case c == '"':
				inStr = false
			}
			continue
		}
		switch {
		case c == '"':
			inStr = true
			out = append(out, c)
		case c == '/' && i+1 < len(src) && src[i+1] == '/':
			for i < len(src) && src[i] != '\n' {
				i++
			}
			out = append(out, '\n')
		case c == '/' && i+1 < len(src) && src[i+1] == '*':
			for i += 2; i < len(src); i++ {
				if src[i] == '*' && i+1 < len(src) && src[i+1] == '/' {
					i++
					break
				}
			}
		default:
			out = append(out, c)
		}
	}

	final := make([]byte, 0, len(out))
	inStr, esc = false, false
	for i := 0; i < len(out); i++ {
		c := out[i]
		if inStr {
			final = append(final, c)
			switch {
			case esc:
				esc = false
			case c == '\\':
				esc = true
			case c == '"':
				inStr = false
			}
			continue
		}
		if c == '"' {
			inStr = true
		}
		if c == ',' {
			j := i + 1
			for j < len(out) && (out[j] == ' ' || out[j] == '\t' || out[j] == '\n' || out[j] == '\r') {
				j++
			}
			if j < len(out) && (out[j] == '}' || out[j] == ']') {
				continue
			}
		}
		final = append(final, c)
	}
	return final
}

// expandVars substitutes ${...} in raw JSON text, JSON-escaping values since they land inside
// strings. Unknown variables are errors so they fail here, not later as a literal ${...}.
func expandVars(src []byte, vars map[string]string) ([]byte, error) {
	var out []byte
	for i := 0; i < len(src); i++ {
		if src[i] != '$' || i+1 >= len(src) || src[i+1] != '{' {
			out = append(out, src[i])
			continue
		}
		end := bytes.IndexByte(src[i:], '}')
		if end < 0 {
			return nil, fmt.Errorf("unterminated ${ at byte %d", i)
		}
		name := string(src[i+2 : i+end])
		val, ok := vars[name]
		switch {
		case ok:
		case strings.HasPrefix(name, "containerEnv:"):
			// Its value lives in a container that does not exist yet: left for
			// resolveContainerEnv, hence legal only in remoteEnv.
			out = append(out, src[i:i+end+1]...)
			i += end
			continue
		case strings.HasPrefix(name, "localEnv:"):
			key, def, _ := strings.Cut(strings.TrimPrefix(name, "localEnv:"), ":")
			val = os.Getenv(key)
			if val == "" {
				val = def
			}
		default:
			return nil, fmt.Errorf("${%s} is not a variable the launcher can resolve", name)
		}
		quoted, err := json.Marshal(val)
		if err != nil {
			return nil, fmt.Errorf("escaping ${%s}: %w", name, err)
		}
		out = append(out, quoted[1:len(quoted)-1]...) // drop the quotes json.Marshal added
		i += end
	}
	return out, nil
}

func devcontainerPath(workspace string) (string, error) {
	for _, p := range []string{
		filepath.Join(workspace, ".devcontainer", "devcontainer.json"),
		filepath.Join(workspace, ".devcontainer.json"),
	} {
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
	}
	found, err := filepath.Glob(filepath.Join(workspace, ".devcontainer", "*", "devcontainer.json"))
	if err != nil {
		return "", err
	}
	switch len(found) {
	case 0:
		return "", os.ErrNotExist
	case 1:
		return found[0], nil
	}
	names := make([]string, len(found))
	for i, f := range found {
		names[i] = filepath.Base(filepath.Dir(f))
	}
	slices.Sort(names)
	return "", fmt.Errorf("%s holds several configurations (%s), and the launcher has no flag to pick one",
		filepath.Join(workspace, ".devcontainer"), strings.Join(names, ", "))
}

// blank keys ask for nothing (templates leave "features": {} behind), so they are never refused.
func blank(raw json.RawMessage) bool {
	switch strings.TrimSpace(string(raw)) {
	case "{}", "[]", `""`, "null", "":
		return true
	}
	return false
}

// loadDevcontainerConfig returns os.ErrNotExist when the project has no devcontainer.json.
func loadDevcontainerConfig(workspace string) (*devcontainerConfig, error) {
	path, err := devcontainerPath(workspace)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	clean := stripJSONC(raw)

	var keys map[string]json.RawMessage
	if err := json.Unmarshal(clean, &keys); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	cfg := &devcontainerConfig{path: path, dir: filepath.Dir(path), workspace: workspace}
	var refused []string
	for k, v := range keys {
		switch {
		case blank(v), dcImplemented[k], dcCosmetic[k]:
		case dcNoted[k] != "":
			cfg.notes = append(cfg.notes, k+": "+dcNoted[k])
		default:
			refused = append(refused, k)
		}
	}
	if len(refused) > 0 {
		slices.Sort(refused)
		return nil, &unsupportedConfig{path: path, keys: refused}
	}
	slices.Sort(cfg.notes)

	// containerWorkspaceFolder is resolved first: other values use it, and it may use the local ones.
	base := filepath.Base(workspace)
	vars := map[string]string{
		"localWorkspaceFolder":         workspace,
		"localWorkspaceFolderBasename": base,
		"devcontainerId":               shortHash(workspace),
	}
	container := "/workspaces/" + base
	stated := !blank(keys["workspaceFolder"])
	if wf := keys["workspaceFolder"]; stated {
		expanded, err := expandVars(wf, vars)
		if err != nil {
			return nil, fmt.Errorf("%s: workspaceFolder: %w", path, err)
		}
		if err := json.Unmarshal(expanded, &container); err != nil {
			return nil, fmt.Errorf("%s: workspaceFolder: %w", path, err)
		}
	}
	vars["containerWorkspaceFolder"] = container
	vars["containerWorkspaceFolderBasename"] = filepath.Base(container)

	// Expand only keys the launcher reads: customizations carries editor settings with their own
	// ${...} vocabulary. remoteEnv is held back as the one place ${containerEnv:...} resolves.
	mine := map[string]json.RawMessage{}
	for k, v := range keys {
		if dcImplemented[k] {
			mine[k] = v
		}
	}
	remote := mine["remoteEnv"]
	delete(mine, "remoteEnv")
	body, err := json.Marshal(mine)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	expanded, err := expandVars(body, vars)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if i := bytes.Index(expanded, []byte("${containerEnv:")); i >= 0 {
		name, _, _ := strings.Cut(string(expanded[i+2:]), "}")
		return nil, fmt.Errorf("%s: ${%s} works in remoteEnv only: everything else here has to be "+
			"final before the container it would be read from exists", path, name)
	}
	if err := json.Unmarshal(expanded, cfg); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if cfg.Build.Dockerfile == "" && cfg.DockerFile != "" {
		cfg.Build.Dockerfile, cfg.Build.Context = cfg.DockerFile, cfg.Context
	}
	if remote != nil {
		expanded, err := expandVars(remote, vars)
		if err != nil {
			return nil, fmt.Errorf("%s: remoteEnv: %w", path, err)
		}
		if err := json.Unmarshal(expanded, &cfg.RemoteEnv); err != nil {
			return nil, fmt.Errorf("%s: remoteEnv: %w", path, err)
		}
	}
	cfg.WorkspaceFolder = container

	// dockerComposeFile is a string or a list of them.
	if v, ok := keys["dockerComposeFile"]; ok && !blank(v) {
		var one string
		if err := json.Unmarshal(v, &one); err == nil {
			cfg.ComposeFiles = []string{one}
		} else if err := json.Unmarshal(v, &cfg.ComposeFiles); err != nil {
			return nil, fmt.Errorf("%s: dockerComposeFile: %w", path, err)
		}
		for i, f := range cfg.ComposeFiles {
			cfg.ComposeFiles[i] = cfg.abs(f)
		}
		if cfg.Service == "" {
			return nil, fmt.Errorf("%s: dockerComposeFile without service", path)
		}
		// No mount is generated in this flavour, so guessing /workspaces/<name> would start
		// the agent in an empty directory docker creates.
		if !stated {
			return nil, fmt.Errorf("%s: dockerComposeFile needs workspaceFolder as well, to say where "+
				"%s mounts the project inside the container", path, filepath.Base(cfg.ComposeFiles[0]))
		}
	}
	if cfg.ComposeFiles == nil && cfg.Image == "" && cfg.Build.Dockerfile == "" {
		return nil, fmt.Errorf("%s: needs one of image, build.dockerfile or dockerComposeFile", path)
	}
	return cfg, nil
}

func (d *devcontainerConfig) abs(p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Clean(filepath.Join(d.dir, p))
}

func (d *devcontainerConfig) service() string {
	if d.ComposeFiles != nil {
		return d.Service
	}
	return launcherService
}

// Emitted as JSON (valid YAML) so encoding/json does the quoting. Every $ is doubled because
// compose interpolates the file and values here are final; in JSON $ only occurs inside strings.
func (d *devcontainerConfig) composeFile() ([]byte, error) {
	svc := map[string]any{"working_dir": d.WorkspaceFolder}
	switch {
	case d.Build.Dockerfile != "":
		build := map[string]any{"context": d.abs(orElse(d.Build.Context, ".")), "dockerfile": d.abs(d.Build.Dockerfile)}
		if d.Build.Target != "" {
			build["target"] = d.Build.Target
		}
		if len(d.Build.Args) > 0 {
			build["args"] = d.Build.Args
		}
		svc["build"] = build
	default:
		svc["image"] = d.Image
	}

	mounts := []map[string]any{{
		"type": "bind", "source": d.workspace, "target": d.WorkspaceFolder,
	}}
	if d.WorkspaceMount != "" {
		m, err := parseMount(d.WorkspaceMount)
		if err != nil {
			return nil, fmt.Errorf("workspaceMount: %w", err)
		}
		// docker creates a missing working dir, so a workspaceFolder outside the mount fails silently.
		target, _ := m["target"].(string)
		if rel, err := filepath.Rel(target, d.WorkspaceFolder); err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("workspaceMount puts the project at %s, but workspaceFolder says %s, "+
				"so the container would start in an empty directory", target, d.WorkspaceFolder)
		}
		mounts[0] = m
	}
	for _, raw := range d.Mounts {
		m, err := parseMountJSON(raw)
		if err != nil {
			return nil, err
		}
		mounts = append(mounts, m)
	}
	named := map[string]any{}
	for _, m := range mounts {
		src, _ := m["source"].(string)
		switch m["type"] {
		case "bind":
			// Compose would resolve a relative source against the generated file's cache directory.
			switch {
			case src == "":
				return nil, fmt.Errorf("the bind mount to %v needs a source", m["target"])
			case !filepath.IsAbs(src):
				return nil, fmt.Errorf("mount source %q is relative: write it absolute, or as ${localWorkspaceFolder}/...", src)
			}
			if _, err := os.Stat(src); err != nil {
				return nil, fmt.Errorf("mount source does not exist on this machine: %s", src)
			}
		case "volume":
			if src != "" {
				// Pin the name: compose would otherwise prefix it with the project name.
				named[src] = map[string]any{"name": src}
			}
		}
	}
	svc["volumes"] = mounts

	if len(d.ContainerEnv) > 0 {
		svc["environment"] = d.ContainerEnv
	}
	if d.ContainerUser != "" {
		svc["user"] = d.ContainerUser
	}
	if d.Init != nil {
		svc["init"] = *d.Init
	}
	if d.Privileged != nil {
		svc["privileged"] = *d.Privileged
	}
	if len(d.CapAdd) > 0 {
		svc["cap_add"] = d.CapAdd
	}
	if len(d.SecurityOpt) > 0 {
		svc["security_opt"] = d.SecurityOpt
	}
	for _, p := range d.ForwardPorts {
		n, ok := p.(float64)
		if !ok {
			return nil, fmt.Errorf("forwardPorts: %v names another service, and a generated project has "+
				"only the one: use a compose file of your own for that", p)
		}
		port := strconv.Itoa(int(n))
		// Loopback only, as editors do: a forwarded port is for this user, not the network.
		svc["ports"] = append(strs(svc["ports"]), "127.0.0.1:"+port+":"+port)
	}
	if err := applyRunArgs(svc, d.RunArgs); err != nil {
		return nil, err
	}
	// compose refuses ports with host networking, which exposes them anyway.
	if svc["network_mode"] == "host" {
		delete(svc, "ports")
	}
	if d.OverrideCommand == nil || *d.OverrideCommand {
		svc["entrypoint"] = keepAlive
	}

	doc := map[string]any{"services": map[string]any{launcherService: svc}}
	if len(named) > 0 {
		doc["volumes"] = named
	}
	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, err
	}
	return []byte(strings.ReplaceAll(string(out), "$", "$$")), nil
}

var runArgsElsewhere = map[string]string{
	"-v": "mounts", "--volume": "mounts", "--mount": "mounts",
	"-p": "forwardPorts", "--publish": "forwardPorts",
	"-u": "containerUser", "--user": "containerUser",
	"-w": "workspaceFolder", "--workdir": "workspaceFolder",
}

// Compose has no passthrough for raw docker flags, so anything unmapped is refused by name.
func applyRunArgs(svc map[string]any, args []string) error {
	next := func(i *int) (string, error) {
		if *i+1 >= len(args) {
			return "", fmt.Errorf("runArgs: %s needs a value", args[*i])
		}
		*i++
		return args[*i], nil
	}
	for i := 0; i < len(args); i++ {
		flag, inline, split := strings.Cut(args[i], "=")
		val := inline
		var err error
		if !split {
			switch flag {
			case "--add-host", "--name", "--network", "--cap-add", "--security-opt", "--shm-size",
				"-e", "--env", "--hostname", "--userns", "--ipc", "--pid", "--group-add", "--device":
				if val, err = next(&i); err != nil {
					return err
				}
			}
		}
		switch flag {
		case "--add-host":
			svc["extra_hosts"] = append(strs(svc["extra_hosts"]), val)
		case "--name":
			svc["container_name"] = val
		case "--network":
			svc["network_mode"] = val
		case "--hostname":
			svc["hostname"] = val
		case "--cap-add":
			svc["cap_add"] = append(strs(svc["cap_add"]), val)
		case "--security-opt":
			svc["security_opt"] = append(strs(svc["security_opt"]), val)
		case "--shm-size":
			svc["shm_size"] = val
		case "--userns":
			svc["userns_mode"] = val // podman configs carry --userns=keep-id
		case "--ipc":
			svc["ipc"] = val
		case "--pid":
			svc["pid"] = val
		case "--group-add":
			svc["group_add"] = append(strs(svc["group_add"]), val)
		case "--device":
			svc["devices"] = append(strs(svc["devices"]), val)
		case "-e", "--env":
			k, v, ok := strings.Cut(val, "=")
			if !ok {
				v = os.Getenv(k) // docker's "pass this one through from my environment"
			}
			env, _ := svc["environment"].(map[string]string)
			if env == nil {
				env = map[string]string{}
				svc["environment"] = env
			}
			env[k] = v
		case "--init":
			svc["init"] = true
		case "--privileged":
			svc["privileged"] = true
		default:
			if key := runArgsElsewhere[flag]; key != "" {
				return fmt.Errorf("runArgs: %s has no compose equivalent, but %s in devcontainer.json "+
					"says the same thing, and every tool that reads the file understands it", flag, key)
			}
			return fmt.Errorf("runArgs: %s has no compose equivalent the launcher knows", flag)
		}
	}
	return nil
}

func parseMountJSON(raw json.RawMessage) (map[string]any, error) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return parseMount(s)
	}
	var obj struct {
		Source, Target, Type string
		ReadOnly             bool `json:"readonly"`
	}
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, fmt.Errorf("mounts: %s: %w", raw, err)
	}
	m := map[string]any{"type": orElse(obj.Type, "bind"), "target": obj.Target}
	if obj.Source != "" {
		m["source"] = obj.Source
	}
	if obj.ReadOnly {
		m["read_only"] = true
	}
	return m, nil
}

// parseMount takes the docker --mount form, "source=X,target=Y,type=bind,readonly".
func parseMount(spec string) (map[string]any, error) {
	m := map[string]any{"type": "bind"}
	for _, field := range strings.Split(spec, ",") {
		k, v, hasVal := strings.Cut(field, "=")
		switch k {
		case "source", "src":
			m["source"] = v
		case "target", "destination", "dst":
			m["target"] = v
		case "type":
			m["type"] = v
		case "readonly", "ro":
			m["read_only"] = !hasVal || v == "true"
		case "consistency", "bind-propagation":
			// Mac-only performance hints; nothing to do on a Linux daemon.
		default:
			return nil, fmt.Errorf("mount %q: unsupported field %q", spec, k)
		}
	}
	if m["target"] == nil {
		return nil, fmt.Errorf("mount %q: needs a target", spec)
	}
	return m, nil
}

// bindsSource reports whether a bind mount has path as its source.
func (d *devcontainerConfig) bindsSource(path string) bool {
	return slices.ContainsFunc(d.Mounts, func(raw json.RawMessage) bool {
		m, err := parseMountJSON(raw)
		if err != nil {
			return false // composeFile reports it
		}
		src, _ := m["source"].(string)
		return m["type"] == "bind" && filepath.Clean(src) == path
	})
}

func strs(v any) []string {
	s, _ := v.([]string)
	return s
}

func shortHash(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])[:12]
}

// composeProject hashes the path in so same-named projects do not share containers.
func composeProject(workspace string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(filepath.Base(workspace)) {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			b.WriteRune(r)
		} else {
			b.WriteRune('-')
		}
	}
	name := strings.Trim(b.String(), "-")
	if name == "" {
		name = "codehalter"
	}
	return name + "-" + shortHash(workspace)[:6]
}

func containerTool() string {
	for _, rt := range []string{"docker", "podman"} {
		if _, err := exec.LookPath(rt); err != nil {
			continue
		}
		if err := exec.Command(rt, "compose", "version").Run(); err == nil {
			return rt
		}
		slog.Debug("launcher: runtime has no compose plugin", "runtime", rt)
	}
	return ""
}

// launchInDevcontainer returns handled=false when the caller should run in-process (no
// devcontainer.json, or no container runtime).
func launchInDevcontainer(workspace string, inner []string, rebuild bool) (int, bool) {
	cfg, err := loadDevcontainerConfig(workspace)
	switch {
	case errors.Is(err, os.ErrNotExist):
		return 0, false
	case err != nil:
		fmt.Fprintf(os.Stderr, "%s\n\nStart it with the devcontainer CLI instead:\n"+
			"  npm i -g @devcontainers/cli\n"+
			"  devcontainer up   --workspace-folder %s\n"+
			"  devcontainer exec --workspace-folder %s codehalter --cli\n", err, workspace, workspace)
		return 1, true
	}
	if path, err := globalSettingsPath(); err == nil && cfg.bindsSource(path) {
		if err := ensureGlobalSettings(); err != nil {
			fmt.Fprintf(os.Stderr, "creating the mount source: %v\n", err)
			return 1, true
		}
	}
	rt := containerTool()
	if rt == "" {
		fmt.Fprintln(os.Stderr, "This project has a devcontainer, but neither docker nor podman "+
			"with the compose plugin is on PATH, so codehalter cannot start it.")
		return 0, false
	}

	// An editor's devcontainer (Zed, VS Code, the devcontainer CLI) carries this label. Composing
	// a second container beside it splits the build cache and the jobs, and clashes on a fixed
	// --name: one project's runArgs named its container, and the launcher could not start at all.
	if out, err := exec.Command(rt, "ps", "-a", "--filter", "label=devcontainer.local_folder="+workspace,
		"--format", "{{.ID}} {{.State}}").Output(); err == nil {
		if f := strings.Fields(string(out)); len(f) >= 2 {
			// It is the editor's, so it is never rebuilt or stopped here.
			id, running := f[0], f[1] == "running"
			if rebuild {
				fmt.Fprintf(os.Stderr, "Your editor's container %s runs this project, and --rebuild would build a second one "+
					"beside it. Rebuild it from the editor, or remove it (%s rm -f %s) and run --rebuild again.\n", id, rt, id)
				return 1, true
			}
			bold, dim, reset := ansiBold, ansiDim, ansiReset
			if !stdoutStyled() {
				bold, dim, reset = "", "", ""
			}
			fmt.Printf("%scodehalter cli%s\n%s  using the container your editor started for this project: %s%s\n", bold, reset, dim, id, reset)
			if !running {
				start := exec.Command(rt, "start", id)
				start.Stdout, start.Stderr = nil, os.Stderr
				if err := start.Run(); err != nil {
					fmt.Fprintf(os.Stderr, "%s start %s failed: %v\n", rt, id, err)
					return 1, true
				}
			}
			if err := resolveContainerEnv(cfg.RemoteEnv, func() ([]byte, error) {
				return exec.Command(rt, "exec", id, "env").Output()
			}); err != nil {
				fmt.Fprintf(os.Stderr, "reading the container's environment, which remoteEnv is written in terms of: %v\n", err)
				return 1, true
			}
			args := []string{"exec", "-i"}
			if stdinIsTTY() {
				args = append(args, "-t")
			}
			args = append(append(append(args, execOpts(cfg)...), id, "codehalter", "--cli", "--cwd", cfg.WorkspaceFolder), inner...)
			cmd := exec.Command(rt, args...)
			cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
			return runCLIIn(cmd, cfg), true
		}
	}

	project := composeProject(workspace)
	files := cfg.ComposeFiles
	if files == nil {
		body, err := cfg.composeFile()
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", cfg.path, err)
			return 1, true
		}
		dir := filepath.Join(cacheDir(), "launcher", project)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fmt.Fprintf(os.Stderr, "creating %s: %v\n", dir, err)
			return 1, true
		}
		path := filepath.Join(dir, "compose.yaml")
		if err := os.WriteFile(path, body, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "writing %s: %v\n", path, err)
			return 1, true
		}
		files = []string{path}
		// Compose never rebuilds an existing image, so fingerprint the Dockerfile to catch edits.
		rebuild = rebuild || stampChanged(filepath.Join(dir, "stamp"), body, cfg)
	}

	notice(rt, project, cfg, rebuild)
	compose := func(args ...string) *exec.Cmd {
		full := []string{"compose", "-p", project}
		for _, f := range files {
			full = append(full, "-f", f)
		}
		cmd := exec.Command(rt, append(full, args...)...)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
		return cmd
	}

	up := []string{"up", "-d"}
	if rebuild {
		up = append(up, "--build")
	}
	if cfg.ComposeFiles != nil && len(cfg.RunServices) > 0 {
		up = append(up, cfg.RunServices...)
		if !slices.Contains(cfg.RunServices, cfg.Service) {
			up = append(up, cfg.Service)
		}
	}
	if err := compose(up...).Run(); err != nil {
		fmt.Fprintf(os.Stderr, "\n%s compose up failed: %v\n", rt, err)
		return 1, true
	}

	if err := resolveContainerEnv(cfg.RemoteEnv, func() ([]byte, error) {
		cmd := compose("exec", "-T", cfg.service(), "env")
		cmd.Stdin, cmd.Stdout = nil, nil
		return cmd.Output()
	}); err != nil {
		fmt.Fprintf(os.Stderr, "reading the container's environment, which remoteEnv is written in terms of: %v\n", err)
		return 1, true
	}

	args := []string{"exec"}
	if !stdinIsTTY() {
		args = append(args, "-T")
	}
	args = append(append(args, execOpts(cfg)...), cfg.service())
	code := runCLIIn(compose(append(append(args, "codehalter", "--cli", "--cwd", cfg.WorkspaceFolder), inner...)...), cfg)

	// Only the two stop values stop it; the default leaves it running so the next start is instant.
	if cfg.ShutdownAction == "stopContainer" || cfg.ShutdownAction == "stopCompose" {
		if err := compose("stop").Run(); err != nil {
			fmt.Fprintf(os.Stderr, "%s compose stop failed: %v\n", rt, err)
		}
	}
	return code, true
}

// execOpts are the exec flags shared by compose exec and docker exec: where, as whom, with what.
func execOpts(cfg *devcontainerConfig) []string {
	opts := []string{"-w", cfg.WorkspaceFolder}
	if cfg.RemoteUser != "" {
		opts = append(opts, "-u", cfg.RemoteUser)
	}
	// Sorted so the same config produces the same exec line every run.
	for _, k := range slices.Sorted(maps.Keys(cfg.RemoteEnv)) {
		opts = append(opts, "-e", k+"="+cfg.RemoteEnv[k])
	}
	for _, k := range []string{envLatest, envUpdate} {
		if v := os.Getenv(k); v != "" {
			opts = append(opts, "-e", k+"="+v)
		}
	}
	return opts
}

// runCLIIn runs the exec of the CLI and returns its exit status.
func runCLIIn(cmd *exec.Cmd, cfg *devcontainerConfig) int {
	// Ctrl+C belongs to the CLI in the container (it arrives over the exec's tty); ignoring it
	// here keeps the launcher from dying and leaving the child holding the terminal.
	signal.Ignore(os.Interrupt)
	defer signal.Reset(os.Interrupt)
	err := cmd.Run()
	if err == nil {
		return 0
	}
	var ee *exec.ExitError
	if !errors.As(err, &ee) {
		fmt.Fprintf(os.Stderr, "exec in the container failed: %v\n", err)
		return 1
	}
	if code := ee.ExitCode(); code != 126 && code != 127 {
		return code
	}
	fmt.Fprintf(os.Stderr, "\ncodehalter is not installed in this image. Add it to %s "+
		"(see the Dockerfiles codehalter scaffolds) and re-run with --rebuild.\n",
		filepath.Join(cfg.dir, "Dockerfile"))
	return 127
}

// read runs `env` in the started container and is only called when a value needs it.
func resolveContainerEnv(remoteEnv map[string]string, read func() ([]byte, error)) error {
	const marker = "${containerEnv:"
	need := false
	for _, v := range remoteEnv {
		need = need || strings.Contains(v, marker)
	}
	if !need {
		return nil
	}
	out, err := read()
	if err != nil {
		return err
	}
	env := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		if k, v, ok := strings.Cut(strings.TrimRight(line, "\r"), "="); ok {
			env[k] = v
		}
	}
	for k, v := range remoteEnv {
		var b strings.Builder
		for {
			i := strings.Index(v, marker)
			if i < 0 {
				break
			}
			j := strings.IndexByte(v[i:], '}')
			if j < 0 {
				break
			}
			name, def, _ := strings.Cut(v[i+len(marker):i+j], ":")
			b.WriteString(v[:i])
			b.WriteString(orElse(env[name], def))
			v = v[i+j+1:]
		}
		remoteEnv[k] = b.String() + v
	}
	return nil
}

func notice(rt, project string, cfg *devcontainerConfig, building bool) {
	bold, dim, reset := ansiBold, ansiDim, ansiReset
	if !stdoutStyled() {
		bold, dim, reset = "", "", ""
	}
	from := cfg.Image
	if from == "" {
		from = filepath.Base(cfg.abs(cfg.Build.Dockerfile))
	}
	if cfg.ComposeFiles != nil {
		from = filepath.Base(cfg.ComposeFiles[0]) + ", service " + cfg.Service
	}
	fmt.Printf("%scodehalter cli%s\n", bold, reset)
	fmt.Printf("%s  no container here, so %s compose starts one: project %s, from %s%s\n", dim, rt, project, from, reset)
	if cfg.ComposeFiles != nil {
		fmt.Printf("%s  your compose file does the mounting; the CLI starts in %s%s\n", dim, cfg.WorkspaceFolder, reset)
	} else {
		fmt.Printf("%s  %s → %s  (bind mount, read-write: edits inside are edits here)%s\n",
			dim, cfg.workspace, cfg.WorkspaceFolder, reset)
	}
	// First runs pass --build even for an image config, where compose skips it: promise no wait there.
	if building && cfg.Build.Dockerfile != "" {
		fmt.Printf("%s  building the image first, which takes a while; later runs reuse it%s\n", dim, reset)
	}
	for _, n := range cfg.notes {
		fmt.Printf("%s  note: %s%s\n", dim, n, reset)
	}
	if runtime.GOOS == "linux" && os.Getuid() != 1000 {
		fmt.Printf("%s  note: your uid is %d, and container users are usually 1000, so files "+
			"written in there may come back owned by someone else%s\n", dim, os.Getuid(), reset)
	}
}

// stampChanged records the current build inputs even when they match.
func stampChanged(path string, compose []byte, cfg *devcontainerConfig) bool {
	h := sha256.New()
	h.Write(compose)
	if df := cfg.Build.Dockerfile; df != "" {
		body, err := os.ReadFile(cfg.abs(df))
		if err != nil {
			slog.Debug("launcher: cannot fingerprint dockerfile", "err", err)
			return true
		}
		h.Write(body)
	}
	want := hex.EncodeToString(h.Sum(nil))
	got, err := os.ReadFile(path)
	if err := os.WriteFile(path, []byte(want), 0o644); err != nil {
		slog.Debug("launcher: cannot write stamp", "err", err)
	}
	return err != nil || string(got) != want
}

func cacheDir() string {
	if d, err := os.UserCacheDir(); err == nil {
		return filepath.Join(d, "codehalter")
	}
	return filepath.Join(os.TempDir(), "codehalter")
}
