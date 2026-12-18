package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestSnapshotPutsBackThePassingState(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not installed")
	}
	cwd := t.TempDir()
	write := func(name, body string, mode os.FileMode) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(cwd, name), []byte(body), mode); err != nil {
			t.Fatal(err)
		}
	}
	write("tool", "#!/bin/sh\necho good\n", 0o755)
	write(".gitignore", "tool\n", 0o644) // a build output the project ignores is still saved
	good, err := snapTree(cwd)
	if err != nil {
		t.Fatal(err)
	}
	commit, err := snapCommit(cwd, "good", good, "passed")
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := snapTree(cwd); again != good {
		t.Fatalf("an unchanged project gave another tree: %s vs %s", again, good)
	}

	write("tool", "broken", 0o644)
	write("new.txt", "made later", 0o644)
	if err := os.MkdirAll(filepath.Join(cwd, ".codehalter"), 0o755); err != nil {
		t.Fatal(err)
	}
	broken, err := snapTree(cwd)
	if err != nil || broken == good {
		t.Fatalf("the changed project must give a new tree (err=%v)", err)
	}
	if err := snapRestore(cwd, commit); err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(filepath.Join(cwd, "tool"))
	st, _ := os.Stat(filepath.Join(cwd, "tool"))
	if string(body) != "#!/bin/sh\necho good\n" || st.Mode()&0o111 == 0 {
		t.Fatalf("tool not put back as it was: %q mode %v", body, st.Mode())
	}
	if _, err := os.Stat(filepath.Join(cwd, "new.txt")); err != nil {
		t.Fatal("a file made after the snapshot must be left alone")
	}
	if _, err := os.Stat(filepath.Join(cwd, ".git")); err == nil {
		t.Fatal("the snapshot store must not create a repository in the project")
	}
}
