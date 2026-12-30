package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestDistroFamily(t *testing.T) {
	for _, c := range []struct{ id, idLike, want string }{
		{"arch", "", "arch"},
		{"ubuntu", "debian", "debian"},
		{"linuxmint", "ubuntu debian", "debian"},
		{"fedora", "", "fedora"},
		{"centos", "rhel fedora", "fedora"},
		{"alpine", "", "alpine"},
		{"opensuse-leap", "suse", ""},
		{"wasmos", "", ""},
	} {
		if got := distroFamily(osInfo{Fields: map[string]string{"ID": c.id, "ID_LIKE": c.idLike}}); got != c.want {
			t.Errorf("ID=%s ID_LIKE=%q: got %q, want %q", c.id, c.idLike, got, c.want)
		}
	}
}

// Every family can install every tool, live and as an image layer; go is not a word of golang-go.
func TestSyntaxToolsInstallOnEveryFamily(t *testing.T) {
	for family, d := range distros {
		for _, tool := range syntaxTools {
			pkg := tool.pkgs[family]
			if pkg == "" {
				t.Errorf("%s has no package for %s", family, tool.bin)
				continue
			}
			path := filepath.Join(t.TempDir(), "Dockerfile")
			writeTestFile(t, path, "FROM base\nRUN echo golang-gox rust-src zig-doc\n")
			// The layer itself is what a second package is added to.
			for _, p := range []string{pkg, "zz-second"} {
				if note, err := ensureDockerfileLine(path, d, p, tool.bin); err != nil || strings.Contains(note, "already") {
					t.Fatalf("%s/%s: %q, %v", family, p, note, err)
				}
			}
			data, _ := os.ReadFile(path)
			want := "\n\n# codehalter: syntax check for " + tool.bin + "\nRUN " + d.layer + " \\\n        zz-second \\\n        " + pkg + " \\\n    && " + d.cleanup + "\n"
			if !strings.HasSuffix(string(data), want) {
				t.Errorf("%s: got\n%s\nwant it to end in\n%s", family, data, want)
			}
		}
	}
}

// A line that goes on with another command is no package list.
func TestEnsureDockerfileLineLeavesChainedCommandsAlone(t *testing.T) {
	for family, line := range map[string]string{
		"arch":   "RUN pacman -Syu --noconfirm git && \\",
		"debian": "RUN apt-get update && apt-get install -y git && \\",
		"fedora": "RUN dnf -y install git ; \\",
		"alpine": "# RUN apk add git \\",
	} {
		path := filepath.Join(t.TempDir(), "Dockerfile")
		base := "FROM base\n" + line + "\n    echo done\n"
		writeTestFile(t, path, base)
		if _, err := ensureDockerfileLine(path, distros[family], "zig", "zig"); err != nil {
			t.Fatal(err)
		}
		if data, _ := os.ReadFile(path); !strings.HasPrefix(string(data), base) {
			t.Errorf("%s: the package went into another command:\n%s", family, data)
		}
	}
}

const archImage = `FROM quay.io/archlinux/archlinux:base-devel

RUN pacman -Syu --noconfirm --needed \
        ca-certificates \
        curl \
        go \
    && rm -rf /var/cache/pacman/pkg/*

USER dev
`

func TestEnsureDockerfileLine(t *testing.T) {
	t.Run("already listed changes nothing", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "Dockerfile")
		if err := os.WriteFile(path, []byte(archImage), 0o644); err != nil {
			t.Fatal(err)
		}
		note, err := ensureDockerfileLine(path, distros["arch"], "go", "gofmt")
		if err != nil {
			t.Fatal(err)
		}
		data, _ := os.ReadFile(path)
		if !strings.Contains(note, "already listed") || string(data) != archImage {
			t.Errorf("got %q; file changed:\n%s", note, data)
		}
	})

	t.Run("inserts into the existing list", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "Dockerfile")
		if err := os.WriteFile(path, []byte(archImage), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := ensureDockerfileLine(path, distros["arch"], "shfmt", "shfmt"); err != nil {
			t.Fatal(err)
		}
		data, _ := os.ReadFile(path)
		want := "--needed \\\n        shfmt \\\n        ca-certificates \\\n"
		if !strings.Contains(string(data), want) {
			t.Errorf("the package was not added to the list:\n%s", data)
		}
		if strings.Contains(string(data), "USER dev\n\nRUN") {
			t.Error("a new layer was appended instead of extending the list")
		}
	})

	t.Run("appends a layer when the base uses no known list", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "Dockerfile")
		base := "FROM scratch\nRUN echo hi\n"
		if err := os.WriteFile(path, []byte(base), 0o644); err != nil {
			t.Fatal(err)
		}
		note, err := ensureDockerfileLine(path, distros["debian"], "zig", "zig")
		if err != nil {
			t.Fatal(err)
		}
		data, _ := os.ReadFile(path)
		if !strings.HasPrefix(string(data), base) || !strings.Contains(string(data), "apt-get install -y --no-install-recommends") {
			t.Errorf("want the original kept plus a new layer, got %q:\n%s", note, data)
		}
		if !strings.Contains(string(data), "# codehalter: syntax check for zig") {
			t.Errorf("the new layer should say why it is there:\n%s", data)
		}
	})

	t.Run("one line added to this repo's own image copy", func(t *testing.T) {
		real, err := os.ReadFile(filepath.Join(".devcontainer", "Dockerfile"))
		if err != nil {
			t.Skip("no .devcontainer/Dockerfile here")
		}
		path := filepath.Join(t.TempDir(), "Dockerfile")
		if err := os.WriteFile(path, real, 0o644); err != nil {
			t.Fatal(err)
		}
		if note, err := ensureDockerfileLine(path, distros["arch"], "shfmt", "shfmt"); err != nil || !strings.Contains(note, "already listed") {
			t.Fatalf("shfmt is already in the image: %q, %v", note, err)
		}
		before, _ := os.ReadFile(path)
		if _, err := ensureDockerfileLine(path, distros["arch"], "rust", "rustfmt"); err != nil {
			t.Fatal(err)
		}
		after, _ := os.ReadFile(path)
		bl, al := strings.Split(string(before), "\n"), strings.Split(string(after), "\n")
		if len(al) != len(bl)+1 {
			t.Fatalf("want exactly one line added: %d before, %d after", len(bl), len(al))
		}
		// One inserted line shifts everything after it: the only real difference is where
		// the new line appears, every other line must still be there in order.
		var changed []string
		for i, j := 0, 0; i < len(bl); i, j = i+1, j+1 {
			if bl[i] == al[j] {
				continue
			}
			changed = append(changed, al[j])
			j++
			if bl[i] != al[j] {
				t.Errorf("line %d changed from %q to %q", i, bl[i], al[j])
			}
		}
		if len(changed) != 1 || !strings.Contains(changed[0], "rust") {
			t.Errorf("want exactly one new line naming rust, got %q", changed)
		}
		t.Logf("the only added line: %q", changed[0])
	})
}

// The problem is a question whose accepted branch installs; the card itself defaults to
// No (askNoYesWithCard), so only an explicit yes installs.
func TestSyntaxToolProblemAsks(t *testing.T) {
	a, s := newTestAgent(t)
	p := syntaxToolProblem(a, s.Cwd, []syntaxTool{{bin: "rustfmt"}, {bin: "zig"}})
	if p.install == nil {
		t.Errorf("the card must be answerable and install on yes: %+v", p)
	}
	if !strings.Contains(p.desc, "install rustfmt, zig ") {
		t.Errorf("the card must name what it would install: %q", p.desc)
	}
}

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDetectSyntaxGaps(t *testing.T) {
	if distroFamily(readOSInfo()) == "" {
		t.Skip("no package manager codehalter knows here")
	}
	if _, err := exec.LookPath("gofmt"); err == nil {
		if gaps := detectSyntaxGaps([]string{"go"}); len(gaps) != 0 {
			t.Errorf("gofmt answers, so there is no gap, got %+v", gaps)
		}
	}
	t.Setenv("PATH", t.TempDir()) // nothing on PATH: every probe is missing
	var got []string
	for _, g := range detectSyntaxGaps([]string{"go", "js", "css", "java", "rust", "zig", "c"}) {
		got = append(got, g.bin)
	}
	if strings.Join(got, " ") != "gofmt rustfmt zig" {
		t.Errorf("want the toolchains that bring a parser, got %v", got)
	}
	if gaps := detectSyntaxGaps(nil); len(gaps) != 0 {
		t.Errorf("a project without a known stack asks for nothing, got %+v", gaps)
	}
}
