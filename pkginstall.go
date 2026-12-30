package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

// Syntax probes need a tool per language, and a container image rarely has them all.
// Everything here runs without a model: the project's stacks say what is needed,
// the distro says how to install it, and the only judgement call is the user's yes.

// distro is how one package family installs: live here, and as a layer of the image.
type distro struct {
	install []string
	layer   string
	cleanup string
	// list matches the Dockerfile line whose continuation lines are packages: nothing may
	// follow the command on it, or the package would land in the next one.
	list *regexp.Regexp
}

var distros = map[string]distro{
	"arch": {[]string{"pacman", "-S", "--noconfirm", "--needed"}, "pacman -Syu --noconfirm --needed",
		"rm -rf /var/cache/pacman/pkg/*", regexp.MustCompile(`^[^#]*\bpacman -S[^&;|]*\\\s*$`)},
	"debian": {[]string{"apt-get", "install", "-y", "--no-install-recommends"}, "apt-get update && apt-get install -y --no-install-recommends",
		"rm -rf /var/lib/apt/lists/*", regexp.MustCompile(`^[^#]*\bapt-get [^&;|]*install[^&;|]*\\\s*$`)},
	"fedora": {[]string{"dnf", "-y", "install"}, "dnf -y install",
		"dnf clean all", regexp.MustCompile(`^[^#]*\bdnf [^&;|]*install[^&;|]*\\\s*$`)},
	"alpine": {[]string{"apk", "add"}, "apk add --no-cache",
		"true", regexp.MustCompile(`^[^#]*\bapk add[^&;|]*\\\s*$`)},
}

// distroFamily is the first family of this container that has an entry above, from
// /etc/os-release ID and then ID_LIKE (linuxmint → debian, centos → fedora, …).
func distroFamily(info osInfo) string {
	for _, id := range strings.Fields(strings.ToLower(info.Fields["ID"] + " " + info.Fields["ID_LIKE"])) {
		if _, ok := distros[id]; ok {
			return id
		}
	}
	return ""
}

// syntaxTool is the parser of one stack and the package that brings it, per family. Only
// toolchains are listed: bash and python3 are in every base image, and node arrives with
// the project's toolchain, never just to get `node --check`.
type syntaxTool struct {
	stack, bin, ext string
	pkgs            map[string]string
}

var syntaxTools = []syntaxTool{
	// gofmt comes with the Go toolchain, so a missing gofmt means Go itself is missing.
	{"go", "gofmt", ".go", map[string]string{"arch": "go", "debian": "golang-go", "fedora": "golang", "alpine": "go"}},
	{"rust", "rustfmt", ".rs", map[string]string{"arch": "rust", "debian": "rustfmt", "fedora": "rustfmt", "alpine": "rust"}},
	{"zig", "zig", ".zig", map[string]string{"arch": "zig", "debian": "zig", "fedora": "zig", "alpine": "zig"}},
}

// detectSyntaxGaps lists the project's stacks whose parser is missing and installable here.
// Nothing here blocks a write: a gap only means the parse gate cannot cover that file.
func detectSyntaxGaps(stacks []string) []syntaxTool {
	family := distroFamily(readOSInfo())
	var gaps []syntaxTool
	for _, t := range syntaxTools {
		if slices.Contains(stacks, t.stack) && syntaxProbe("sample"+t.ext) == nil && t.pkgs[family] != "" {
			gaps = append(gaps, t)
		}
	}
	return gaps
}

// ensureDockerfileLine persists one package in the image, textually and idempotently:
// nothing else in the file is rewritten. An already-listed package changes nothing, an
// existing install list gains one line, and anything else appends its own layer.
func ensureDockerfileLine(path string, d distro, pkg, bin string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	// A whole word, so "go" is not satisfied by "golang-go".
	if slices.Contains(strings.Fields(string(data)), pkg) {
		return "already listed in " + path, nil
	}
	lines := strings.Split(string(data), "\n")
	note := "added " + pkg + " to the existing install list in " + path
	if i := slices.IndexFunc(lines, d.list.MatchString); i >= 0 {
		lines = slices.Insert(lines, i+1, "        "+pkg+" \\")
	} else {
		note = "added a new install layer for " + pkg + " to " + path
		lines = append(lines, "# codehalter: syntax check for "+bin,
			"RUN "+d.layer+" \\", "        "+pkg+" \\", "    && "+d.cleanup, "")
	}
	return note, os.WriteFile(path, []byte(strings.Join(lines, "\n")), 0o644)
}

// syntaxToolProblem is the one card for every language whose parser is missing. Its
// accepted branch installs in Go: the choice needs no judgement, only a yes.
func syntaxToolProblem(a *agent, cwd string, gaps []syntaxTool) fixProblem {
	var bins []string
	for _, g := range gaps {
		bins = append(bins, g.bin)
	}
	return fixProblem{
		desc:    "🟡 Syntax check: install " + strings.Join(bins, ", ") + " (codehalter refuses an edit that no longer parses)",
		install: func(ctx context.Context, sid string) { a.installSyntaxTools(ctx, sid, cwd, gaps) },
	}
}

// installSyntaxTools installs each gap with the distro's own package manager, verifies the
// probe answers afterwards, and persists what worked in .devcontainer/Dockerfile. Nothing is
// installed unless the user said yes, and nothing is claimed as fixed without the re-check.
func (a *agent) installSyntaxTools(ctx context.Context, sid, cwd string, gaps []syntaxTool) {
	stopBeat := a.heartbeat(ctx, sid)
	defer stopBeat()
	family := distroFamily(readOSInfo())
	var report strings.Builder
	for _, g := range gaps {
		if ctx.Err() != nil {
			return
		}
		pkg := g.pkgs[family]
		tcId := a.StartToolCall(ctx, sid, "Installing "+pkg+" ("+g.stack+" syntax check)", "execute", nil)
		out, err := runPkgInstall(ctx, append(slices.Clone(distros[family].install), pkg))
		if err == nil && syntaxProbe("probe"+g.ext) == nil {
			err = fmt.Errorf("%s installed, but `%s` is still not on PATH", pkg, g.bin)
		}
		if err != nil {
			fmt.Fprintf(&report, "🟡 %s\n", firstLine(err.Error()))
			a.FailToolCall(ctx, sid, tcId, firstLine(err.Error()))
			continue
		}
		note, err := ensureDockerfileLine(filepath.Join(cwd, ".devcontainer", "Dockerfile"), distros[family], pkg, g.bin)
		if err != nil {
			note = pkg + " is installed here but not recorded for the next rebuild: " + err.Error()
		}
		fmt.Fprintf(&report, "✅ Syntax check now covers %s: %s\n", g.bin, note)
		a.CompleteToolCallTitled(ctx, sid, tcId, "Installed "+pkg+": "+g.bin+" answers",
			[]ToolCallContent{TextContent(tailUTF8(out, 500) + "\n" + note)})
	}
	a.say(ctx, sid, "\n"+report.String())
}

func runPkgInstall(ctx context.Context, argv []string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	out, err := exec.CommandContext(ctx, "sudo", argv...).CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("%s: %w", strings.Join(argv, " "), err)
	}
	return strings.TrimSpace(string(out)), nil
}
