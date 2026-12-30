package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"sync"
	"syscall"
	"unsafe"
)

// The Landlock calls have the same numbers on every architecture codehalter is built for.
const (
	sysLandlockCreate   = 444
	sysLandlockAddRule  = 445
	sysLandlockRestrict = 446
	oPath               = 0x200000
	prSetNoNewPrivs     = 38
)

// Landlock's rights that change something: write a file; remove a directory or file; make a
// device, directory, file, socket, fifo or symlink; move between directories (ABI 2); truncate (3).
const (
	landlockWriteFile = 1 << 1
	landlockTruncate  = 1 << 14
	landlockABI1      = landlockWriteFile | 0x1ff0
	landlockRefer     = 1 << 13
)

var landlockABI = sync.OnceValue(func() int {
	v, _, e := syscall.Syscall(sysLandlockCreate, 0, 0, 1)
	if e != 0 {
		return 0
	}
	return int(v)
})

// canConfine: a kernel from 5.19 on, with Landlock on. Before that a move between two
// directories of the project would fail too.
func canConfine() bool { return landlockABI() >= 2 }

// runConfined is codehalter as the front of a command: args are DIR... -- ARGV.... It returns
// only when that failed, with the exit code a shell gives a command it cannot run.
func runConfined(args []string) int {
	fail := func(err error) int {
		fmt.Fprintln(os.Stderr, "codehalter: the command was not run, its writes could not be limited:", err)
		return 126
	}
	i := slices.Index(args, "--")
	if i < 0 || i == len(args)-1 {
		return fail(fmt.Errorf("no command"))
	}
	dirs, argv := args[:i], args[i+1:]
	bin, err := exec.LookPath(argv[0])
	if err != nil {
		return fail(err)
	}
	// The limit is the calling thread's, and so is the exec that carries it over.
	runtime.LockOSThread()
	rights := uint64(landlockABI1 | landlockRefer)
	if landlockABI() >= 3 {
		rights |= landlockTruncate
	}
	set, _, e := syscall.Syscall(sysLandlockCreate, uintptr(unsafe.Pointer(&rights)), unsafe.Sizeof(rights), 0)
	if e != 0 {
		return fail(e)
	}
	allow := func(dir string, rights uint64) error {
		fd, err := syscall.Open(dir, oPath|syscall.O_CLOEXEC, 0)
		if err != nil {
			return nil // gone since it was listed: nothing to allow
		}
		defer syscall.Close(fd)
		var rule [12]byte // packed: the rights, then the directory
		binary.NativeEndian.PutUint64(rule[:], rights)
		binary.NativeEndian.PutUint32(rule[8:], uint32(fd))
		if _, _, e := syscall.Syscall6(sysLandlockAddRule, set, 1, uintptr(unsafe.Pointer(&rule)), 0, 0, 0); e != 0 {
			return fmt.Errorf("%s: %w", dir, e)
		}
		return nil
	}
	for _, d := range dirs {
		if err := allow(d, rights); err != nil {
			return fail(err)
		}
	}
	// Devices and /proc are no files of anybody's: terminals, /dev/null, a browser's own sandbox.
	for _, d := range []string{"/dev", "/proc"} {
		if err := allow(d, rights&(landlockWriteFile|landlockTruncate)); err != nil {
			return fail(err)
		}
	}
	if _, _, e := syscall.Syscall(syscall.SYS_PRCTL, prSetNoNewPrivs, 1, 0); e != 0 {
		return fail(e)
	}
	if _, _, e := syscall.Syscall(sysLandlockRestrict, set, 0, 0); e != 0 {
		return fail(e)
	}
	return fail(syscall.Exec(bin, argv, os.Environ()))
}
