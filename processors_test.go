package main

import (
	"strings"
	"testing"
)

func TestBaseSkillNamesTheMachine(t *testing.T) {
	defer func(f func() int) { processors = f }(processors)
	processors = func() int { return 7 }
	if got := skillBody(t.TempDir(), "SKILL-base.md"); !strings.Contains(got, "The machine: 7 processors") || strings.Contains(got, "{{machine}}") {
		t.Errorf("the base skill does not name the machine:\n%s", got[:400])
	}
}
