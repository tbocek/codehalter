package main

import (
	"fmt"
	"slices"
	"strings"
)

// fileView is what the model knows of a file. It writes in its own layout and codehalter formats
// when the turn ends, so the model's copy (mine) and the file are the same code in two layouts, and
// an old_text from that copy is found through it. seen is the file's text as far as the model was
// told of it: what the file holds beyond that came from an editor, a command or another program.
type fileView struct{ mine, seen string }

// viewMaxBytes: a larger file (a log, a data set) is not kept.
const viewMaxBytes = 1 << 20

func (s *Session) setView(path string, v fileView) {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	if len(v.seen) > viewMaxBytes || len(v.mine) > viewMaxBytes {
		delete(s.rt.views, path)
		return
	}
	if s.rt.views == nil {
		s.rt.views = map[string]fileView{}
	}
	s.rt.views[path] = v
}

// forgetViews: the texts left the history, so the model knows them no more.
func (s *Session) forgetViews() {
	s.rt.mu.Lock()
	s.rt.views = nil
	s.rt.mu.Unlock()
}

// view is the model's view of the file, whose text is now cur. A new layout of the same code, as an
// editor's format-on-save makes it, is no change.
func (a *agent) view(sess *Session, path, cur string) fileView {
	sess.rt.mu.Lock()
	v, ok := sess.rt.views[path]
	sess.rt.mu.Unlock()
	if !ok {
		return fileView{cur, cur}
	}
	if v.seen != cur && a.sameCode(sess, path, v.seen, cur) {
		v.seen = cur
	}
	return v
}

// sameCode compares two texts in the formatter's layout; without a formatter only equal ones are.
func (a *agent) sameCode(sess *Session, path, x, y string) bool {
	if x == y {
		return true
	}
	fx, ok := formatted(path, sess.Cwd, x)
	if !ok {
		return false
	}
	fy, ok := formatted(path, sess.Cwd, y)
	return ok && fx == fy
}

// learn moves the view on to what the model has now been shown of the file.
func (a *agent) learn(sess *Session, path string, v fileView, seen string) fileView {
	if v.mine != v.seen {
		if m := carry(v.seen, seen, v.mine); a.sameCode(sess, path, m, seen) {
			return fileView{m, seen}
		}
	}
	return fileView{seen, seen}
}

// showed notes that a read put out before the model: changes from outside in it are known now.
func (a *agent) showed(sid, path, cur, out string) {
	sess := a.getSession(sid)
	if sess == nil {
		return
	}
	v := a.view(sess, path, cur)
	if v.seen != cur {
		was, now, text := strings.Split(v.seen, "\n"), strings.Split(cur, "\n"), "\n"+out+"\n"
		var next []string
		at := 0
		for _, h := range diffLines(was, now) {
			// Lines that went away show in what now stands together.
			from, to := h.b0, h.b1
			if from == to {
				from, to = max(from-1, 0), min(to+1, len(now))
			}
			next = append(next, was[at:h.a0]...)
			if strings.Contains(text, "\n"+strings.TrimRight(strings.Join(now[from:to], "\n"), "\n")+"\n") {
				next = append(next, now[h.b0:h.b1]...)
			} else {
				next = append(next, was[h.a0:h.a1]...)
			}
			at = h.a1
		}
		v = a.learn(sess, path, v, strings.Join(append(next, was[at:]...), "\n"))
	}
	sess.setView(path, v)
}

// changedRefusal shows the model what changed from outside, all of it, and takes it as known: the
// next try is made on the text shown.
func (a *agent) changedRefusal(sess *Session, path, cur string, v fileView) string {
	const maxShown = 6000
	was, now := strings.Split(v.seen, "\n"), strings.Split(cur, "\n")
	var b strings.Builder
	var more []string
	for _, h := range diffLines(was, now) {
		from, to := max(h.b0-2, 0), min(h.b1+2, len(now))
		if b.Len() > 0 && b.Len()+len(strings.Join(now[from:to], "\n")) > maxShown {
			more = append(more, fmt.Sprintf("%d-%d", from+1, to))
			continue
		}
		what := "now read"
		if h.b0 == h.b1 {
			what = fmt.Sprintf("now read, with %d line(s) gone after line %d", h.a1-h.a0, h.b0)
		}
		fmt.Fprintf(&b, "\nLines %d-%d %s:\n%s\n", from+1, to, what, truncate(strings.Join(now[from:to], "\n"), 2*maxShown))
	}
	if len(more) > 0 {
		b.WriteString("\nAlso changed, read them before you edit there: lines " + strings.Join(more, ", ") + "\n")
	}
	sess.setView(path, a.learn(sess, path, v, cur))
	return "error: NOTHING was written, because this touches lines of " + path + " that changed since you last saw them (an editor, a command or another program did it).\n" + b.String() +
		"\nKeep what changed there unless the task says otherwise, and send the edit again for the text as it stands now."
}

// editSpec is one change of an edit_file call.
type editSpec struct{ oldText, start, end, newText string }

func (e editSpec) apply(path, content string) (next, note, msg string) {
	return applyEdit(path, content, e.oldText, e.start, e.end, e.newText)
}

// block is the text a start/end edit replaces, "" when it finds none.
func (e editSpec) block(path, content string) string {
	lines := strings.Split(content, "\n")
	from, to, _, msg := findBlock(path, lines, e.start, e.end)
	if msg != "" {
		return ""
	}
	return strings.Join(lines[from:to+1], "\n")
}

// editAll applies the edits, all or none, to the file's text cur and to the model's view of it. An
// edit that does not fit the file but fits the model's own copy is carried over from there. msg is
// the refusal, failed the number of the edit it is about.
func (a *agent) editAll(sess *Session, path, cur string, v fileView, edits []editSpec) (next string, after fileView, notes []string, failed int, msg string) {
	f, s, m := cur, v.seen, v.mine
	carried, refusal := 0, "" // the last edit found only in the model's copy, and what the file said to it
	for i, e := range edits {
		f2, note, msg := e.apply(path, f)
		if msg == "" {
			// old_text shows what the model replaces; whole lines named by their ends do not.
			if f != s && e.oldText == "" && e.block(path, f) != e.block(path, s) {
				return "", v, nil, i + 1, a.changedRefusal(sess, path, cur, v)
			}
			s, m, f = carry(f, f2, s), carry(f, f2, m), f2
			notes = append(notes, note)
			continue
		}
		m2, note, no := e.apply(path, m)
		if f != s {
			if _, _, gone := e.apply(path, s); gone == "" || no == "" {
				return "", v, nil, i + 1, a.changedRefusal(sess, path, cur, v)
			}
		}
		if no != "" {
			return "", v, nil, i + 1, msg
		}
		f = carry(m, m2, f)
		s, m = f, m2
		carried, refusal = i+1, msg
		notes = append(notes, note)
	}
	if m == s || a.sameCode(sess, path, m, s) {
		return f, fileView{m, s}, notes, 0, ""
	}
	if carried == 0 {
		return f, fileView{s, s}, notes, 0, "" // only the model's copy is lost
	}
	// Carrying went by lines and may be wrong. The model's copy is the same code as the file, so the
	// edits made there and formatted are the file they mean.
	own := v.mine
	for _, e := range edits {
		var no string
		if own, _, no = e.apply(path, own); no != "" {
			return "", v, nil, carried, refusal
		}
	}
	if broken := a.parseRefusal(sess.ID, path, cur, own); broken != "" {
		return "", v, nil, carried, broken
	}
	out, ok := formatted(path, sess.Cwd, own)
	if !ok {
		return "", v, nil, carried, refusal
	}
	return out, fileView{own, out}, notes, 0, ""
}

// lineDiff: lines a0:a1 of one text stand where b0:b1 of the other do.
type lineDiff struct{ a0, a1, b0, b1 int }

// diffLinesMax bounds the table of diffLines; past it the texts differ as a whole.
const diffLinesMax = 25_000_000

// diffLines lists where two texts differ, by their longest common subsequence.
func diffLines(a, b []string) []lineDiff {
	p, n, m := 0, len(a), len(b)
	for p < n && p < m && a[p] == b[p] {
		p++
	}
	for n > p && m > p && a[n-1] == b[m-1] {
		n, m = n-1, m-1
	}
	if n == p && m == p {
		return nil
	}
	if n == p || m == p || (n-p+1)*(m-p+1) > diffLinesMax {
		return []lineDiff{{p, n, p, m}}
	}
	w := m - p + 1
	common := make([]uint16, (n-p+1)*w) // of a[i:] and b[j:]
	for i := n - 1; i >= p; i-- {
		for j := m - 1; j >= p; j-- {
			at := (i-p)*w + j - p
			if a[i] == b[j] {
				common[at] = common[at+w+1] + 1
			} else {
				common[at] = max(common[at+w], common[at+1])
			}
		}
	}
	var out []lineDiff
	for i, j := p, p; i < n || j < m; {
		if i < n && j < m && a[i] == b[j] {
			i, j = i+1, j+1
			continue
		}
		d := lineDiff{a0: i, b0: j}
		for (i < n || j < m) && (i == n || j == m || a[i] != b[j]) {
			if at := (i-p)*w + j - p; j == m || i < n && common[at+w] >= common[at+1] {
				i++
			} else {
				j++
			}
		}
		d.a1, d.b1 = i, j
		out = append(out, d)
	}
	return out
}

// carry makes the change from x to x2 in y, which is x in another layout. A stretch the layouts
// write differently has no line-by-line counterpart, so a change that meets it takes all of it over
// as x2 has it. The caller compares the results.
func carry(x, x2, y string) string {
	if x == y {
		return x2
	}
	X, X2, Y := strings.Split(x, "\n"), strings.Split(x2, "\n"), strings.Split(y, "\n")
	layout := diffLines(X, Y)
	type stretch struct {
		lo, hi      int      // of X
		first, last lineDiff // the changes in it
	}
	var todo []stretch
	for _, c := range diffLines(X, X2) {
		t := stretch{c.a0, c.a1, c, c}
		for grown := true; grown; {
			grown = false
			for _, h := range layout {
				meets := h.a0 < t.hi && h.a1 > t.lo || t.lo == t.hi && h.a0 < t.lo && t.lo < h.a1
				if meets && (h.a0 < t.lo || h.a1 > t.hi) {
					t.lo, t.hi, grown = min(t.lo, h.a0), max(t.hi, h.a1), true
				}
			}
		}
		for len(todo) > 0 && t.lo <= todo[len(todo)-1].hi {
			p := todo[len(todo)-1]
			t.lo, t.hi, t.first = min(t.lo, p.lo), max(t.hi, p.hi), p.first
			todo = todo[:len(todo)-1]
		}
		todo = append(todo, t)
	}
	// inY is line p of X in Y. Lines only Y has there stay outside the change.
	inY := func(p int, end bool) int {
		q := p
		for _, h := range layout {
			if h.a1 < p || h.a1 == p && (h.a0 < p || !end) {
				q = p + h.b1 - h.a1
			}
		}
		return q
	}
	var out []string
	at := 0
	for _, t := range todo {
		out = append(out, Y[at:inY(t.lo, t.lo == t.hi)]...)
		out = append(out, X2[t.first.b0-(t.first.a0-t.lo):t.last.b1+(t.hi-t.last.a1)]...)
		at = inY(t.hi, true)
	}
	return strings.Join(slices.Concat(out, Y[at:]), "\n")
}
