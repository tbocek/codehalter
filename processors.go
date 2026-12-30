package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// processors counts what this container may use: Go reads the affinity and the cgroup's quota.
// A var so tests can set it.
var processors = func() int { return runtime.GOMAXPROCS(0) }

// machine describes the container for the base skill. The memory is the total, never what is free:
// it stands in the cached prompt prefix.
func machine() string {
	s := strconv.Itoa(processors()) + " processors"
	if gb := memoryGB(); gb > 0 {
		s += fmt.Sprintf(" and %d GB of memory", gb)
	}
	return s
}

// memoryGB is the machine's memory, or the container's limit where that is lower; 0 when unknown.
func memoryGB() int {
	var total float64
	data, _ := os.ReadFile("/proc/meminfo")
	for line := range strings.Lines(string(data)) {
		if f := strings.Fields(line); len(f) > 1 && f[0] == "MemTotal:" {
			total, _ = strconv.ParseFloat(f[1], 64)
			total *= 1024
		}
	}
	for _, p := range []string{"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"} {
		b, _ := os.ReadFile(p)
		if limit, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil && limit < total {
			total = limit
		}
	}
	return int(math.Round(total / (1 << 30)))
}

// slowCommand: a shorter one is not worth splitting up. A var so tests can lower it.
var slowCommand = 10 * time.Second

// idleProcessorsNote is for a slow command that kept one processor busy while others were free. One
// that used less waited for something else, and more processors do not help it. Measured in 19 runs of up to
// 45 minutes: 71 minutes went into tests that took one file after the other, on 1 of 32 processors.
func idleProcessorsNote(cpu, wall time.Duration, running bool) string {
	n := processors()
	used := cpu.Seconds() / wall.Seconds()
	if n < 2 || wall < slowCommand || used < 0.6 || used >= 1.5 {
		return ""
	}
	verb := "took"
	if running {
		verb = "has run for"
	}
	return fmt.Sprintf("\n[codehalter: this %s %s and used 1 of %d processors, the other %d were free. Unless it measures speed: parts that do not depend on each other can run at the same time, "+
		"files with `xargs -P %d`, a build with `-j`, tests with the runner's parallel option, a script with `multiprocessing`.]",
		verb, humanDuration(wall.Milliseconds()), n, n-1, n)
}

// shellTimes is the CPU time in what bash's `times` printed: the shell's own line, then its children's.
func shellTimes(out string) time.Duration {
	var sum time.Duration
	for _, f := range strings.Fields(strings.ReplaceAll(out, ",", ".")) { // the decimal point follows the locale
		d, err := time.ParseDuration(f)
		if err != nil {
			return 0
		}
		sum += d
	}
	return sum
}

// idleProcessors is idleProcessorsNote for a job, once per job, with a line for the user.
func (a *agent) idleProcessors(job *backgroundJob, running bool) string {
	if job.idleTold || job.kind == jobServer {
		return ""
	}
	wall, cpu := time.Since(job.started), time.Duration(0)
	if running {
		if job.pid == 0 {
			job.pid = readPidFile(job.pidPath)
		}
		cpu = time.Duration(readActivity(job.pid).cpu) * (time.Second / clockTicks)
	} else if out, err := os.ReadFile(job.cpuPath); err == nil {
		cpu = shellTimes(string(out))
	}
	note := idleProcessorsNote(cpu, wall, running)
	if note != "" {
		job.idleTold = true
		a.say(context.Background(), job.sid, fmt.Sprintf("💡 1 of %d processors busy for %s: told the model to run independent parts at the same time.\n", processors(), humanDuration(wall.Milliseconds())))
	}
	return note
}

// clockTicks is the unit of /proc's CPU times, 100 a second on every Linux codehalter is built for.
const clockTicks = 100
