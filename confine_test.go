package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A folder that is neither the test's project nor in /tmp, where the tests' projects are.
func outsideDir(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if inTmp(wd) {
		t.Skip("the source tree itself is in /tmp")
	}
	dir, err := os.MkdirTemp(wd, ".outside-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

// The kernel, not the prompt, keeps a command to the project and /tmp: whatever it starts, in
// the foreground, as a job, or as the check a plan names.
func TestCommandsWriteOnlyInProjectAndTmp(t *testing.T) {
	if !canConfine() {
		t.Skip("no Landlock in this kernel")
	}
	out := outsideDir(t)
	keep := filepath.Join(out, "keep")
	if err := os.WriteFile(keep, []byte("mine"), 0o644); err != nil {
		t.Fatal(err)
	}
	h := newTerminalHarness(t)
	run := func(cmd string) string {
		t.Helper()
		args := fmt.Sprintf(`{"command":%q}`, cmd)
		res, _ := runCmdExecute(t.Context(), h.agent, h.sess.ID, args)
		return res
	}
	for name, cmd := range map[string]string{
		"new file":        "echo x > " + out + "/new",
		"append":          "echo x >> " + keep,
		"truncate":        ": > " + keep,
		"remove":          "rm -f " + keep + " || exit 1",
		"move away":       "mv " + keep + " /tmp/",
		"from a script":   "printf 'echo x > " + out + "/new' > s.sh; bash s.sh",
		"through symlink": "ln -s " + out + " link; echo x > link/new",
		"left behind":     "setsid bash -c 'sleep 0.1; echo x > " + out + "/new' & sleep 0.4; false",
		"own HOME":        "HOME=" + out + "; echo x > ~/.bashrc",
	} {
		res := run(cmd)
		if strings.HasPrefix(res, "exit 0") {
			t.Errorf("%s: %s", name, res)
		}
		if name != "left behind" && !strings.Contains(res, "only in the project folder and `/tmp`") {
			t.Errorf("%s: no word on why it was refused:\n%s", name, res)
		}
	}
	if ls, _ := filepath.Glob(out + "/{*,.*}"); len(ls) > 0 {
		t.Errorf("left outside: %v", ls)
	}
	entries, err := os.ReadDir(out)
	if err != nil || len(entries) != 1 {
		t.Errorf("the folder holds %v (%v), want keep alone", entries, err)
	}
	if b, _ := os.ReadFile(keep); string(b) != "mine" {
		t.Errorf("keep = %q", b)
	}

	tmp := t.TempDir()
	res := run("mkdir -p a/b && echo x > a/f && mv a/f a/b/f && rm a/b/f && echo y > " + tmp + "/f && mv " + tmp + "/f . && echo z > /dev/null && git init -q . && cat f")
	if !strings.HasPrefix(res, "exit 0") || !strings.Contains(res, "y") || strings.Contains(res, "codehalter:") {
		t.Errorf("work in the project and /tmp: %s", res)
	}
	if ok, tail, _ := h.agent.runCheckCommand(t.Context(), h.sess.ID, h.sess.Cwd, "check", "echo x > "+out+"/new"); ok {
		t.Errorf("the check wrote outside: %s", tail)
	}
}

// Installs run with full rights, so only a line that is nothing but an install is one.
func TestInstallsOnly(t *testing.T) {
	for _, cmd := range []string{
		"sudo pacman -S --noconfirm --needed jq",
		"sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y jq 2>&1 | tail -3",
		"sudo apk add jq > /tmp/apk.log 2>&1; tail -2 /tmp/apk.log",
		"cd /src && sudo pacman -S jq",
		"yay -S --noconfirm jq-git && command -v jq && jq --version",
		"apt-get install -y 'g++' >/dev/null; echo \"rc=$?\"",
		"sudo dnf install -y ripgrep\nrustup component add clippy",
	} {
		if !installsOnly(cmd) {
			t.Errorf("not taken for an install: %s", cmd)
		}
		if msg := sudoRefusal(cmd); msg != "" {
			t.Errorf("refused: %s", cmd)
		}
	}
	for _, cmd := range []string{
		"sudo pacman -S jq && echo x >> ~/.bashrc",
		"sudo pacman -S jq > ~/.bashrc",
		"sudo pacman -S jq > /tmp/../etc/x",
		"sudo pacman -S jq 2>> /etc/x",
		"sudo pacman -S jq && ./build.sh",
		"sudo pacman -S $(cat list)",
		"sudo pacman --config /tmp/p.conf -S jq",
		"sudo apt-get -o APT::Update::Pre-Invoke::=/tmp/x update",
		"echo x | sudo tee /etc/x && sudo pacman -S jq",
		"sudo pacman -S jq && command touch /etc/x",
		"sudo pacman -S jq; command -p touch /etc/x",
		"rustup run stable touch /etc/x",
		"rustup +nightly run stable touch /etc/x",
		"sudo echo pacman -S jq",
		"PATH=/tmp/x:$PATH pacman -S jq",
		"/tmp/pacman -S jq",
		"echo pacman",
		"cp a b # sudo pacman -S jq",
		"",
	} {
		if installsOnly(cmd) {
			t.Errorf("taken for an install: %s", cmd)
		}
	}
	if !canConfine() {
		return
	}
	for cmd, refused := range map[string]bool{
		"sudo tee /etc/x < a": true, "true && sudo cp a /usr/bin/": true, "(sudo id)": true,
		"echo 'use sudo here'": false, "grep sudo README.md": false, "cat <<'EOF' > a\nsudo id\nEOF": false,
	} {
		if msg := sudoRefusal(cmd); (msg != "") != refused {
			t.Errorf("%q: refusal %q, want refused=%v", cmd, msg, refused)
		}
	}
}

// The file tools write to /tmp too, on disk rather than through the editor, and that is no
// change to the project.
func TestFileToolsReachTmp(t *testing.T) {
	a, s := newTestAgent(t)
	a.clientCaps.Fs.ReadTextFile, a.clientCaps.Fs.WriteTextFile = true, true // no client answers here
	path := filepath.Join(t.TempDir(), "probe.py")
	tu := callTool(t, a, s.ID, "write_file", fmt.Sprintf(`{"path":%q,"content":"print(1)\n"}`, path))
	if tu.Failed || changedProject([]ToolUse{tu}) {
		t.Fatalf("write: failed=%v, counted as project work=%v: %s", tu.Failed, changedProject([]ToolUse{tu}), tu.Output)
	}
	callTool(t, a, s.ID, "edit_file", fmt.Sprintf(`{"path":%q,"old_text":"1","new_text":"2"}`, path))
	if tu = callTool(t, a, s.ID, "read_file", fmt.Sprintf(`{"path":%q}`, path)); !strings.Contains(tu.Output, "print(2)") {
		t.Errorf("read back: %s", tu.Output)
	}
	out := outsideDir(t)
	link := filepath.Join(filepath.Dir(path), "link")
	if err := os.Symlink(out, link); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{out + "/x", link + "/x", "/tmp/../etc/codehalter-x"} {
		if tu = callTool(t, a, s.ID, "write_file", fmt.Sprintf(`{"path":%q,"content":"x"}`, p)); !strings.Contains(tu.Output, "outside project directory") {
			t.Errorf("%s: %s", p, tu.Output)
		}
	}
}
