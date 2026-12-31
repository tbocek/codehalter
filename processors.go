package main

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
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
