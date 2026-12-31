package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// A snapshot is the id of the project's files as they are, so codehalter knows whether anything
// changed since the plan's check last ran. git computes it in a store of codehalter's own under
// .codehalter: the project's own repository, when it has one, is never touched.

const snapshotDir = "snapshots.git"

// snapshotTimeout bounds one git call: a tree too big to add in this time is not snapshotted.
const snapshotTimeout = 2 * time.Minute

func snapGit(cwd string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), snapshotTimeout)
	defer cancel()
	dir := filepath.Join(cwd, ".codehalter", snapshotDir)
	c := exec.CommandContext(ctx, "git", append([]string{"--git-dir=" + dir, "--work-tree=" + cwd}, args...)...)
	c.Dir = cwd
	// The user's hooks, signing and ignore rules are for their repository, not this store.
	c.Env = append(os.Environ(),
		"GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_SYSTEM=/dev/null",
		"GIT_AUTHOR_NAME=codehalter", "GIT_AUTHOR_EMAIL=codehalter@localhost",
		"GIT_COMMITTER_NAME=codehalter", "GIT_COMMITTER_EMAIL=codehalter@localhost")
	out, err := c.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("git %s: %w: %s", args[0], err, truncate(strings.TrimSpace(string(out)), 300))
	}
	return strings.TrimSpace(string(out)), nil
}

// snapTree stages the project as it is now and returns its tree id. Ignored files are
// included (-f): a build output is often the very thing the check runs.
func snapTree(cwd string) (string, error) {
	dir := filepath.Join(cwd, ".codehalter", snapshotDir)
	if _, err := os.Stat(dir); err != nil {
		if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
			return "", err
		}
		if _, err := snapGit(cwd, "init", "-q"); err != nil {
			return "", err
		}
	}
	if _, err := snapGit(cwd, "add", "-A", "-f", "--", ".", ":(exclude).codehalter", ":(exclude).git"); err != nil {
		return "", err
	}
	return snapGit(cwd, "write-tree")
}
