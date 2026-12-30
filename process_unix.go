//go:build unix

package main

import (
	"log/slog"
	"os/exec"
	"syscall"
	"time"
)

// killGroup: SIGTERM to pid's group (the pid alone if it leads none) and to every descendant,
// SIGKILL after jobKillGrace; it returns at once.
func killGroup(pid int) {
	// The tree first, before any signal: a parent that dies reparents its children to init,
	// and one in its own session or group (an Xvfb, a database a test started) outlived its
	// job by hours.
	targets := []int{-pid}
	if syscall.Kill(-pid, 0) != nil {
		if !processAlive(pid) {
			return // nothing left to stop
		}
		targets[0] = pid
	}
	for p := range treeUnder(procTable(), pid) {
		if p != pid {
			targets = append(targets, p)
		}
	}
	signal := func(sig syscall.Signal) {
		for _, p := range targets {
			if err := syscall.Kill(p, sig); err != nil && err != syscall.ESRCH { // ESRCH: gone already
				slog.Debug("killGroup", "pid", p, "signal", sig, "err", err)
			}
		}
	}
	signal(syscall.SIGTERM)
	signal(syscall.SIGCONT) // a stopped process (state T) holds the SIGTERM until it is continued
	grace := jobKillGrace
	go func() {
		time.Sleep(grace)
		signal(syscall.SIGKILL)
	}()
}

// endProcessGroup stops what is left of c's group once c has ended.
func endProcessGroup(c *exec.Cmd) {
	if c.Process != nil {
		killGroup(c.Process.Pid)
	}
}

// newProcessGroup starts c as the leader of a group of its own.
func newProcessGroup(c *exec.Cmd) {
	c.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

// ownProcessGroup starts c in a group of its own, which a cancel stops whole, descendants
// included, instead of the shell alone.
func ownProcessGroup(c *exec.Cmd) {
	newProcessGroup(c)
	c.Cancel = func() error {
		killGroup(c.Process.Pid)
		return nil
	}
	c.WaitDelay = jobKillGrace + time.Second
}

// processAlive: signal 0 checks a pid exists without touching it.
func processAlive(pid int) bool {
	return syscall.Kill(pid, 0) == nil
}

// oomVictim opens a shell script that runs a command of the model's. When the container
// runs out of memory the kernel kills the process that scores highest, which may be
// codehalter: a run ended on exit 137 right after its compressor's memory test. Raising a
// score needs no privilege and children inherit it, so the command dies and the turn goes
// on. Quiet where /proc has no such file.
const oomVictim = "{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null;"
