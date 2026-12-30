//go:build !linux

package main

// canConfine: Landlock is Linux's. run_command is offered only inside a container, so on
// Linux; what runs elsewhere are the project's own checks.
func canConfine() bool { return false }

func runConfined([]string) int { return 126 }
