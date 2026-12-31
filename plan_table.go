package main

import (
	"fmt"
	"strings"
)

// repairJSON is deliberately not exhaustive: a prefix it can't rescue fails to parse, and
// the caller says so.
func repairJSON(s string) string {
	var stack []byte
	inStr, esc := false, false
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case esc:
			esc = false
		case inStr && c == '\\':
			esc = true
		case c == '"':
			inStr = !inStr
		case inStr:
			// Brackets inside a string are text, not structure.
		case c == '{' || c == '[':
			stack = append(stack, c)
		case c == '}' || c == ']':
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
		}
	}
	var b strings.Builder
	if inStr {
		b.WriteString(s)
		if esc {
			b.WriteByte('\\') // complete a dangling escape into a literal backslash
		}
		b.WriteByte('"')
	} else {
		// A dangling , or : sits at an object boundary, exactly when a row becomes ready.
		t := strings.TrimRight(s, " \t\r\n")
		switch {
		case strings.HasSuffix(t, ","):
			t = t[:len(t)-1]
		case strings.HasSuffix(t, ":"):
			t += "null"
		}
		b.WriteString(t)
	}
	for i := len(stack) - 1; i >= 0; i-- {
		if stack[i] == '{' {
			b.WriteByte('}')
		} else {
			b.WriteByte(']')
		}
	}
	return b.String()
}

// Without the leading blank line a row after agent text is swallowed into that paragraph.
// No number column: Zed gives every column an equal share.
const planTableHead = "\n\n| Subtask | Verify |\n|---|---|\n"

func planRow(st subtask) string {
	return fmt.Sprintf("| %s | %s |\n",
		planCell(st.Description), planCell(strings.Join(st.Verify, "\n")))
}

// planCell keeps a cell on one physical line: a raw `|` adds columns and a newline ends the table.
func planCell(s string) string {
	lines := strings.Split(strings.ReplaceAll(s, "|", `\|`), "\n")
	kept := lines[:0]
	for _, ln := range lines {
		indent := ln[:len(ln)-len(strings.TrimLeft(ln, " \t"))]
		ln = strings.Join(strings.Fields(ln), " ")
		if ln == "" && (len(kept) == 0 || kept[len(kept)-1] == "") {
			continue
		}
		// Plain spaces, not &nbsp;: Zed prints raw HTML as text.
		if ln != "" && indent != "" {
			ln = strings.Repeat(" ", len(indent)+3*strings.Count(indent, "\t")) + ln
		}
		// An odd run of trailing backslashes would escape the `<` of the following <br>.
		if n := len(ln) - len(strings.TrimRight(ln, `\`)); n%2 == 1 {
			ln += " "
		}
		kept = append(kept, ln)
	}
	for len(kept) > 0 && kept[len(kept)-1] == "" {
		kept = kept[:len(kept)-1]
	}
	return strings.Join(kept, "<br>")
}
