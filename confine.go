package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The model's commands change files only in the project folder and /tmp. A rule in the prompt
// does not hold that: asked for something impossible, one run put a fake `sh` into ~/.local/bin
// and a line into ~/.bashrc, and every script of the user then ended with exit 0. So each
// command is started through codehalter itself, which has the kernel (Landlock) refuse every
// other write, for the command and for all it starts, and then becomes the command.

// confineArg is codehalter's first argument in that role: confineArg DIR... -- ARGV...
const confineArg = "__confine"

// tmpDirs is /tmp, and the system's own temp directory where that is another.
func tmpDirs() []string {
	return slices.Compact([]string{"/tmp", filepath.Clean(os.TempDir())})
}

// inTmp: p, cleaned and absolute, lies in a temp directory, also after its symlinks.
func inTmp(p string) bool {
	return slices.ContainsFunc(tmpDirs(), func(d string) bool {
		return strings.HasPrefix(p, d+string(filepath.Separator)) && realInside(p, d)
	})
}

// toolCaches are the download and build caches without which no build runs. Only caches: no
// directory on PATH and no configuration. env names the variable that moves one.
var toolCaches = []struct {
	bin, env, home string
	subs           []string
}{
	{"", "XDG_CACHE_HOME", ".cache", nil}, // Go's build cache, pip, uv, yarn, deno, ccache, Playwright
	{"go", "GOPATH", "go", []string{"pkg"}},
	{"go", "GOMODCACHE", "", nil},
	{"go", "GOCACHE", "", nil},
	{"cargo", "CARGO_HOME", ".cargo", []string{"registry", "git"}},
	{"npm", "npm_config_cache", ".npm", nil},
	{"pnpm", "", ".local/share/pnpm/store", nil},
	{"yarn", "", ".yarn/berry", nil},
	{"bun", "", ".bun/install/cache", nil},
	{"java", "GRADLE_USER_HOME", ".gradle", nil},
	{"java", "", ".m2/repository", nil},
	{"dotnet", "NUGET_PACKAGES", ".nuget/packages", nil},
}

// writableDirs are the directories a command started in cwd may write to: the project, its git
// directory where that lies elsewhere (a worktree, a subfolder of a repository), temp, and the
// tool caches, made here because the command itself could not make them.
func writableDirs(cwd string) []string {
	dirs := append([]string{cwd}, tmpDirs()...)
	if out, err := exec.Command("git", "-C", cwd, "rev-parse", "--path-format=absolute", "--git-common-dir").Output(); err == nil {
		if d := strings.TrimSpace(string(out)); !strings.HasPrefix(d, cwd+string(filepath.Separator)) {
			dirs = append(dirs, d)
		}
	}
	dirs = append(dirs, "/dev/shm")
	if d := os.Getenv("XDG_RUNTIME_DIR"); d != "" {
		dirs = append(dirs, d) // sockets and just's recipes; in memory, gone with the login
	}
	home, _ := os.UserHomeDir()
	for _, c := range toolCaches {
		d := os.Getenv(c.env)
		if d == "" && home != "" && c.home != "" {
			d = filepath.Join(home, c.home)
		}
		if c.bin != "" {
			if _, err := exec.LookPath(c.bin); err != nil {
				continue
			}
		}
		if !filepath.IsAbs(d) {
			continue
		}
		if c.subs == nil {
			dirs = append(dirs, d)
		}
		for _, s := range c.subs {
			dirs = append(dirs, filepath.Join(d, s))
		}
	}
	return slices.DeleteFunc(dirs, func(d string) bool {
		if _, err := os.Stat(d); err == nil {
			return false
		}
		return d == "/dev/shm" || os.MkdirAll(d, 0o755) != nil
	})
}

// confined puts codehalter in front of argv so that it writes only to writableDirs(cwd). It is
// argv itself where the kernel cannot hold it (canConfine).
func confined(cwd string, argv ...string) []string {
	if !canConfine() {
		return argv
	}
	// /proc/PID/exe, not our path: an update replaces the file while this process runs on.
	full := append([]string{"/proc/" + strconv.Itoa(os.Getpid()) + "/exe", confineArg}, writableDirs(cwd)...)
	return append(append(full, "--"), argv...)
}

// packageTools may write to the system: a missing tool is installed with them, live. Each has
// to be a command of its own, so that nothing else runs with that right.
var packageTools = []string{"apt-get", "apt", "apt-cache", "add-apt-repository", "dnf", "yum", "microdnf", "pacman", "yay", "paru", "apk", "rustup"}

// besidePackages may stand next to an install: they write nothing.
var besidePackages = []string{"tail", "head", "grep", "echo", "true", "which", "command", "cd"}

// packageFlagRe: options that point a package manager at another root, config or hook.
var packageFlagRe = regexp.MustCompile(`^(?:-o.*|-c|-r|--(?:option|config|config-file|root|sysroot|installroot|dbpath|hookdir)(?:=.*)?)$`)

// sudoRe: sudo where a command starts, not as another one's argument.
var sudoRe = regexp.MustCompile(`(?:^|[;&|({!\n]|\b(?:then|do|else|xargs|exec|time|env)\s)\s*(?:\w+=\S*\s+)*(?:sudo|doas)\s`)

// installsOnly: the line runs the package manager and nothing else that could write.
func installsOnly(cmd string) bool {
	if strings.ContainsAny(cmd, "`<") || strings.Contains(cmd, "$(") || strings.Contains(cmd, ">(") {
		return false
	}
	installs := false
	for _, seg := range segmentRe.FindAllString(unquoted(cmd), -1) {
		for _, m := range redirectRe.FindAllStringSubmatch(seg, -1) {
			if f := filepath.Clean(m[1]); f != "/dev/null" && !strings.HasPrefix(f, "/tmp/") && !strings.HasPrefix(m[1], "&") {
				return false
			}
		}
		f := strings.Fields(redirectRe.ReplaceAllString(strings.ReplaceAll(seg, "2>&1", ""), " "))
		skip := func(words ...string) {
			for len(f) > 0 && slices.Contains(words, f[0]) {
				f = f[1:]
			}
		}
		skip("sudo", "doas", "-n", "-E", "DEBIAN_FRONTEND=noninteractive", "LC_ALL=C", "LANG=C")
		switch {
		case len(f) == 0:
			continue
		case slices.Contains(packageTools, f[0]):
			// `rustup run` starts any program.
			if slices.ContainsFunc(f[1:], packageFlagRe.MatchString) || f[0] == "rustup" && slices.Contains(f[1:], "run") {
				return false
			}
			installs = true
		case f[0] == "command" && (len(f) < 2 || f[1] != "-v" && f[1] != "-V"):
			return false // it starts any program
		case slices.Contains(besidePackages, f[0]) && !sudoRe.MatchString(seg):
		case len(f) == 2 && !strings.Contains(f[0], "/") && (f[1] == "--version" || f[1] == "version") && !sudoRe.MatchString(seg):
		default:
			return false
		}
	}
	return installs
}

const confineRule = "Commands can change files only in the project folder and `/tmp`, by the user's rule: do not look for a way around it. " +
	"A program that writes to its home gets one: `HOME=$(mktemp -d) prog`. What has to change elsewhere, tell the user."

// sudoRefusal: under Landlock sudo cannot work, so a line that needs it is refused with the way
// that does; "" lets the line run.
func sudoRefusal(cmd string) string {
	if !canConfine() || !sudoRe.MatchString(unquoted(stripHeredocBodies(cmd))) || installsOnly(cmd) {
		return ""
	}
	return "refused: `sudo` works only for the package manager, and only as a command of its own, with nothing else on the line but `echo`, `tail` or `grep`: install first, then use it in the next command. " + confineRule
}

var deniedRe = regexp.MustCompile(`(?i)permission denied|EACCES|no new privileges`)

// deniedNote explains a write the kernel refused; ssh says "Permission denied (publickey)".
func deniedNote(out string) string {
	if !deniedRe.MatchString(strings.ReplaceAll(out, "Permission denied (", "")) {
		return ""
	}
	return "\n[codehalter: " + confineRule + " A package install is a command of its own.]"
}
