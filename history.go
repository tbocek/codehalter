package main

import (
	"cmp"
	"context"
	"fmt"
	"log/slog"
	"regexp"
	"slices"
	"strings"
	"time"
)

// An input guard, NOT a compaction trigger: a prompt whose text alone exceeds
// this share of the slot is refused. Compaction runs only on the server's 400.
const compactTriggerPct = 80

// foldHistory replaces the messages before keepFrom by notes. The 400-recovery loop escalates
// keepFrom (keepWindowStart, then lastAssistantIndex).
func (a *agent) foldHistory(ctx context.Context, sess *Session, keepFrom int) bool {
	// Join a note or summary being written first, or this one builds on the state before it.
	sess.waitSummarise()

	if keepFrom <= 0 {
		return false
	}
	sess.mu.Lock()
	unnoted := slices.Clone(sess.Messages[min(sess.Noted, keepFrom):keepFrom])
	keepMessages := slices.Clone(sess.Messages[keepFrom:])
	notes := slices.Clone(sess.Shadow)
	sess.mu.Unlock()

	if len(unnoted) > 0 {
		a.say(ctx, sess.ID, "🗜 Context full: writing notes on the session so far, keeping the unfinished step…\n")
		note := a.noteTurns(ctx, sess, a.connForBackgroundLLM(), keepFrom)
		if ctx.Err() != nil {
			return false // stopped by the user: the conversation stays as it is
		}
		if note == "" {
			note = attachImageRefs(fallbackTurnNote(unnoted), unnoted)
		}
		notes = append(notes, note)
	}
	if len(notes) == 0 {
		return false
	}

	// waitSummarise above joined the background fold, so FoldedSummary is settled.
	prev, folded := sess.Summary, sess.FoldedSummary
	if base := cmp.Or(folded, prev); base != "" {
		notes = append([]string{base}, notes...)
	}
	summary := strings.Join(notes, "\n\n")

	sess.FoldedSummary = "" // consumed: it described the Summary being replaced
	archiveID, err := sess.rotate(keepMessages, summary)
	if err != nil {
		a.say(ctx, sess.ID, "⚠ Compaction failed: "+err.Error()+"\n\n")
		return false
	}
	// No lock: rotate runs with no concurrent writer.
	sess.turnStartIdx, sess.Shadow, sess.Noted = 0, nil, 0
	// The fold rewrote the front, so the next full re-read is not a cache fault.
	sess.resetCacheLineage()
	// Only compaction may change the prefix, so refresh the system prompt here.
	if sysPrompt, err := a.systemPrompt(sess.ID); err == nil {
		sess.SystemPrompt = sysPrompt
		sess.promptSkills = skillSet(sess.Cwd)
	}
	if err := sess.Save(); err != nil {
		a.say(ctx, sess.ID, fmt.Sprintf("⚠ Compacted in-memory but persisting failed: %s. Archive %s is on disk; the live session file will diverge until the next Save.\n\n", err.Error(), archiveID))
	} else {
		note := ""
		if folded != "" {
			note = fmt.Sprintf(", prior summary folded %d→%d KB", len(prev)/1024, len(folded)/1024)
		}
		a.say(ctx, sess.ID, fmt.Sprintf("🗜 Compacted, archived as %s%s\n\n", archiveID, note))
	}
	// After the Save: the fold's worker saves again when it lands.
	a.scheduleSummaryFold(sess, summary)
	return true
}

// Crossing it queues a background rewrite of the append-only Summary for the next
// compaction; Summary sits in the KV cache for every token decoded.
const maxSummaryBytes = 16 * 1024

// Lands in FoldedSummary, never Summary: swapping the front mid-session costs a full
// re-prefill. On the summariser queue so waitSummarise joins it before a compaction.
func (a *agent) scheduleSummaryFold(sess *Session, summary string) {
	if len(summary) <= maxSummaryBytes {
		return
	}
	prompt := a.loadPromptFile(sess.ID, "RESUMMARISE.md")
	conn := a.connForBackgroundLLM()
	if prompt == "" || conn == nil {
		return
	}
	sess.enqueueSummarise(func() {
		// 16 KB in, thousands of tokens out, nothing waiting.
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		out, _, _, err := a.llmStream(ctx, sess.ID, conn, []llmMessage{{
			Role: "user", Content: prompt + "\n\n" + clipBytes(summary, maxLLMInputBytes),
		}}, nil, nil, nil, nil)
		out = strings.TrimSpace(out)
		// On failure the next compaction concatenates: growing beats losing the record.
		if err != nil || out == "" || len(out) >= len(summary) {
			slog.Debug("summary fold: keeping the concatenated summary",
				"sid", sess.ID, "err", err, "in", len(summary), "out", len(out))
			return
		}
		sess.mu.Lock()
		// Defensive: a fold of a stale Summary would silently drop a compaction's notes.
		if sess.Summary == summary {
			sess.FoldedSummary = keepImageRefs(summary, out)
		}
		sess.mu.Unlock()
		sess.saveOrLog()
	})
}

var (
	imageRefLine = regexp.MustCompile(`(?m)^- (img_[0-9a-f]+) \([^)]*\) — call view_image id=[0-9a-z_]+ to view$`)
	imageID      = regexp.MustCompile(`img_[0-9a-f]+`)
)

// An image ref the model paraphrases away is unrecoverable: nothing else names
// the id, so view_image can never be asked for it.
func keepImageRefs(old, folded string) string {
	have := map[string]bool{}
	for _, id := range imageID.FindAllString(folded, -1) {
		have[id] = true
	}
	var missing []string
	for _, m := range imageRefLine.FindAllStringSubmatch(old, -1) {
		if !have[m[1]] {
			have[m[1]] = true // a duplicated ref in old shouldn't append twice
			missing = append(missing, m[0])
		}
	}
	if len(missing) == 0 {
		return folded
	}
	return strings.TrimRight(folded, "\n") + "\n\nAttached images:\n" + strings.Join(missing, "\n")
}

// idleNoteAfter is how long a session waits for the user before the notes a compaction would
// need are written ahead of it. A var so tests can shorten it.
var idleNoteAfter = 5 * time.Minute

// noteWhenIdle is armed as a turn ends. The next turn takes it back, also a note being written:
// nothing is lost, the compaction writes what is missing.
func (a *agent) noteWhenIdle(sess *Session) {
	ctx, cancel := context.WithCancel(context.Background())
	timer := time.AfterFunc(idleNoteAfter, func() {
		conn := a.connForBackgroundLLM()
		if conn == nil || a.getSession(sess.ID) != sess {
			return
		}
		// Counted, it would show in the next turn's Done line as a reply nobody there made.
		detached := *conn
		detached.noTurnStats = true
		sess.enqueueSummarise(func() {
			to := sess.messageCount()
			if note := a.noteTurns(ctx, sess, &detached, to); note != "" && ctx.Err() == nil {
				sess.addNote(note, to)
				sess.saveOrLog()
			}
		})
	})
	sess.ctl.mu.Lock()
	sess.ctl.stopIdle = func() { timer.Stop(); cancel() }
	sess.ctl.mu.Unlock()
}

// noteRoom is what writing notes takes in the context window, reasoning included.
const noteRoom = 8 * 1024

// noteTurns has the model write the notes on the messages before `to` that have none yet, "" when
// it could not. The request extends the cached conversation, so the server reads only the
// instruction; what leaves no room for the notes, or all if that failed, is pasted, clipped, into
// a request of its own.
func (a *agent) noteTurns(ctx context.Context, sess *Session, conn *LLMConnection, to int) string {
	prompt := a.loadPromptFile(sess.ID, "SUMMARISE.md")
	sess.mu.Lock()
	from, msgs := sess.Noted, slices.Clone(sess.Messages[:to])
	sess.mu.Unlock()
	if from >= to || prompt == "" || conn == nil {
		return ""
	}
	cut, room := to, int(a.mainSlotTokens.Load())-noteRoom
	for room > 0 && cut > from && promptSize(msgs, cut) > room {
		cut--
	}

	var notes []string
	if cut > from {
		instr := prompt + "\n\nThe exchange to summarise is the conversation above"
		if from > 0 {
			instr += ", from the user message that begins \"" + clipUTF8(strings.TrimSpace(msgs[from].Content), 200) + "\" on; what comes before it is recorded already"
		}
		instr += ". Where it holds several requests of the user, write one such note for each, in order. Call `respond` with the notes as its message; nothing ends."
		note, err := a.askForNotes(ctx, sess, conn, a.contextBefore(sess, cut, true), a.tools.defs(), instr)
		if isContextFull(err) && slices.ContainsFunc(msgs, hasPicture) {
			// A server also refuses a request for its number of pictures; the text alone fits then.
			note, err = a.askForNotes(ctx, sess, conn, a.contextBefore(sess, cut, false), a.tools.defs(), instr)
		}
		if err != nil {
			a.logSession(sess.ID, "SUMMARISE", "%v: pasting the transcript instead", err)
			cut = from
		} else {
			notes = append(notes, note)
		}
	}
	if cut < to && ctx.Err() == nil {
		note := a.summariseSlice(ctx, sess, conn, prompt, msgs[cut:])
		if note == "" {
			return ""
		}
		notes = append(notes, note)
	}
	return attachImageRefs(strings.Join(notes, "\n\n"), msgs[from:])
}

func hasPicture(m Message) bool {
	return len(m.Images) > 0 || slices.ContainsFunc(m.ToolUses, func(tu ToolUse) bool { return tu.ImageID != "" || tu.Name == "view_image" })
}

// promptSize is about how many tokens a request with the messages before i takes: what the server
// counted for the last reply among them, plus a quarter of the bytes since. 0 when it never did.
func promptSize(msgs []Message, i int) int {
	size := 0
	for i--; i >= 0; i-- {
		m := msgs[i]
		size += (len(m.Content) + len(m.Thinking)) / 4
		for _, tu := range m.ToolUses {
			size += (len(tu.Input) + len(tu.Output)) / 4
		}
		if m.PromptTokens > 0 {
			return size + m.PromptTokens
		}
	}
	return 0
}

// askForNotes sends the conversation the server has cached plus one instruction. The notes come
// as the message of a respond call: asked for plain text in the middle of a step, the model went
// on with its next tool call in 8 of 13 cases. tools are the foreground's, or the prefix diverges.
func (a *agent) askForNotes(ctx context.Context, sess *Session, conn *LLMConnection, messages []llmMessage, tools []map[string]any, instruction string) (string, error) {
	// tool_choice is a grammar, not part of the prompt; "none" makes Halogen render the prompt
	// without the tools and read all of it again. No cap on the tokens: the reasoning used up a
	// smaller one before the notes were written.
	ask := conn.withBody("tool_choice", nil) // a copy; the key is removed below
	delete(ask.Params, "tool_choice")
	ask.cacheLineage = false
	notes, calls, _, err := a.llmStream(ctx, sess.ID, ask, append(slices.Clone(messages), llmMessage{Role: "user", Content: instruction}), tools, nil, nil, nil)
	if err != nil {
		return "", err
	}
	if len(calls) == 1 && calls[0].Function.Name == respondToolName {
		notes, calls = parseArgs(calls[0].Function.Arguments).str("message"), nil
	}
	if notes = strings.TrimSpace(notes); notes == "" || len(calls) > 0 {
		return "", fmt.Errorf("no notes: %d tool calls, %d bytes of text", len(calls), len(notes))
	}
	return notes, nil
}

// summariseSlice writes the note from a pasted, clipped transcript of the messages.
func (a *agent) summariseSlice(ctx context.Context, sess *Session, conn *LLMConnection, prompt string, turn []Message) string {
	var turnBuf strings.Builder
	for _, m := range turn {
		switch m.Role {
		case "user":
			turnBuf.WriteString("\n<user_turn>\n")
			turnBuf.WriteString(clipBytes(m.Content, maxLLMInputBytes))
			turnBuf.WriteString("\n</user_turn>")
		case "assistant":
			if strings.TrimSpace(m.Content) != "" {
				turnBuf.WriteString("\n<assistant_turn>\n")
				turnBuf.WriteString(clipBytes(m.Content, maxLLMInputBytes))
				turnBuf.WriteString("\n</assistant_turn>")
			}
			if len(m.ToolUses) > 0 {
				turnBuf.WriteString("\n<tool_calls>\n")
				for _, tu := range m.ToolUses {
					fmt.Fprintf(&turnBuf, "- %s(%s) → %s\n", tu.Name, tu.Input, truncateForLLM(tu.Name, tu.Input, tu.Output))
				}
				turnBuf.WriteString("</tool_calls>")
			}
		}
	}
	// A paste lacks the Summary prefix mode sees, so add it read-only: foldHistory
	// appends the note after that Summary, and copied text would be stored twice.
	sess.mu.Lock()
	prior := strings.TrimSpace(sess.Summary)
	sess.mu.Unlock()
	if prior != "" {
		prompt += "\n\n<already_recorded>\n" + clipBytes(prior, maxSummaryBytes) + "\n</already_recorded>\n" +
			"The block above is what has ALREADY been recorded about this session. " +
			"Use it only to stay consistent with names, goals and open constraints. " +
			"Do NOT repeat any of it: summarise ONLY the exchange below."
	}
	full := prompt + "\n" + clipBytes(turnBuf.String(), maxLLMInputBytes)
	out, _, _, err := a.llmStream(ctx, sess.ID, conn, []llmMessage{{Role: "user", Content: full}}, nil, nil, nil, nil)
	if err != nil || strings.TrimSpace(out) == "" {
		// Warn, not Debug: a compaction without notes silently degrades every later one.
		slog.Warn("summarise: llm call failed", "sid", sess.ID, "server", conn.Server, "err", err)
		a.logSession(sess.ID, "SUMMARISE", "failed on %s (%s): %v", conn.Server, conn.Model, err)
		return ""
	}
	return strings.TrimSpace(out)
}

// Deterministic, so image IDs survive the summariser's paraphrasing.
func attachImageRefs(note string, turn []Message) string {
	var images []ImageData
	for _, m := range turn {
		images = append(images, m.Images...)
	}
	if len(images) == 0 {
		return note
	}
	var refs strings.Builder
	refs.WriteString("Attached images:")
	for _, img := range images {
		fmt.Fprintf(&refs, "\n- %s (%s) — call view_image id=%s to view", img.ID, img.MimeType, img.ID)
	}
	return strings.TrimRight(note, "\n") + "\n\n" + refs.String()
}

// What a compaction keeps when no model could write the notes; the archive holds the rest.
func fallbackTurnNote(turn []Message) string {
	var b strings.Builder
	b.WriteString("Progress: [automatic summary unavailable, raw excerpt follows]")
	for _, m := range turn {
		if c := strings.TrimSpace(m.Content); c != "" {
			fmt.Fprintf(&b, "\n%s: %s", m.Role, clipBytes(c, 800))
		}
		for _, tu := range m.ToolUses {
			fmt.Fprintf(&b, "\n%s tool: %s(%s)", m.Role, tu.Name, clipBytes(tu.Input, 200))
		}
	}
	return clipBytes(b.String(), 8*1024)
}

// Must reproduce the live wire bytes so the prompt stays cached: never a tighter clip.
// view_image is pure and re-runs; a tool that produced an image replays from ImageID.
func (a *agent) replayToolOutput(sess *Session, tu ToolUse, pictures bool) any {
	text := liveToolOutput(tu.Name, tu.Input, tu.Output)
	if tu.Failed || !pictures {
		return text
	}
	// Image file gone: no replay can be identical, so fall back rather than fail.
	if tu.ImageID != "" {
		data, mime, err := readImageFile(sess.Cwd, tu.ImageID)
		if err != nil {
			return text
		}
		// tu.Output, not text: the live call put the untruncated text in parts[0].
		return imageParts(tu.Output, mime, data)
	}
	if tu.Name != "view_image" {
		return text
	}
	_, parts, failed := dispatchViewImage(sess, tu.Input)
	if failed {
		return text
	}
	return parts
}

// The model's own id first, so a rebuild is byte-identical to the live request.
func wireCallID(tu ToolUse) string {
	if tu.CallID != "" {
		return tu.CallID
	}
	return tu.ID
}

// Images are inlined every turn so a message's wire bytes stay identical until compaction.
func (a *agent) buildLLMContext(sess *Session) []llmMessage {
	return a.contextBefore(sess, sess.messageCount(), true)
}

// contextBefore is the request for the messages before `to`; without pictures, each is named instead.
func (a *agent) contextBefore(sess *Session, to int, pictures bool) []llmMessage {
	pictures = pictures && a.imagesSupported.Load()
	// Snapshot: foldHistory/rotate can reassign Messages while this ranges it.
	sess.mu.Lock()
	systemPrompt, summary := sess.SystemPrompt, sess.Summary
	msgs := slices.Clone(sess.Messages[:min(to, len(sess.Messages))])
	sess.mu.Unlock()

	var messages []llmMessage

	if systemPrompt != "" {
		messages = append(messages, llmMessage{
			Role:    "user",
			Content: systemPrompt,
		})
	}

	if summary != "" {
		messages = append(messages, llmMessage{
			Role:    "user",
			Content: "[Earlier conversation summary — most recent messages below take priority]\n\n" + summary,
		})
	}

	for _, m := range msgs {
		var content any = m.Content
		if len(m.Images) > 0 {
			if !pictures {
				var buf strings.Builder
				buf.WriteString(m.Content)
				for _, img := range m.Images {
					fmt.Fprintf(&buf, "\n\n[Image %s (%s) — call view_image id=%s to view]", img.ID, img.MimeType, img.ID)
				}
				content = buf.String()
			} else {
				parts := []any{map[string]any{"type": "text", "text": m.Content}}
				for _, img := range m.Images {
					data, mime, err := readImageFile(sess.Cwd, img.ID)
					if err != nil {
						parts = append(parts, map[string]any{
							"type": "text",
							"text": fmt.Sprintf("[Image %s (%s) — file missing on disk; call view_image id=%s to retry]", img.ID, img.MimeType, img.ID),
						})
						continue
					}
					parts = append(parts, imageURLPart(mime, data))
				}
				content = parts
			}
		}

		var toolCalls []toolCall
		for _, tu := range m.ToolUses {
			tc := toolCall{ID: wireCallID(tu), Type: "function"}
			tc.Function.Name = tu.Name
			tc.Function.Arguments = tu.Input
			toolCalls = append(toolCalls, tc)
		}

		messages = append(messages, llmMessage{Role: m.Role, Content: content, ToolCalls: toolCalls, Thinking: m.Thinking})
		for _, tu := range m.ToolUses {
			messages = append(messages, llmMessage{
				Role:       "tool",
				Content:    a.replayToolOutput(sess, tu, pictures),
				ToolCallID: wireCallID(tu),
			})
		}
	}

	return messages
}

// Every request sends the whole history again, and a long step is mostly its own
// transcript: in six 25M to 50M token runs of one task, 99% of the tokens were
// prompt, at 70k to 150k per call, and a step ran 150 to 190 calls before anything
// left the context. So a step whose transcript has grown by checkpointTokens is cut
// back to notes the model writes itself. Only the tail goes: the bytes before the
// step stay, so a caching server reads the notes and nothing else again.
var checkpointTokens = 40_000 // a var so tests can lower it

const checkpointPrompt = `[codehalter] This step's transcript is long. It is replaced by your notes now, and you continue the step from the notes alone, so write down what you need. Call respond with the notes as its message; the step goes on after it, nothing ends:

Goal: the step and its check, one line each.
State: each file that matters and the state it is in (works, or broken and how); the exact commands that build and test.
Confirmed: what works, with the numbers that matter.
Failed: each approach you tried that did not work, and why, so you do not try it again.
Next: the one thing you were about to do.

Exact paths, names and numbers. No code listings: the files hold the code.`

// checkpointStep reports whether it cut the step's transcript; the caller then
// rebuilds its messages. A reply that is another tool call or empty leaves all as it is.
func (a *agent) checkpointStep(ctx context.Context, sess *Session, conn *LLMConnection, messages []llmMessage, tools []map[string]any) bool {
	from, calls, first, last := sess.stepSpan()
	if from < 0 || first == 0 || last-first < checkpointTokens || last < sess.checkpointNotBefore {
		return false
	}
	// A refused checkpoint is asked again only after the step has grown some more.
	sess.checkpointNotBefore = last + checkpointTokens/4
	notes, err := a.askForNotes(ctx, sess, conn, messages, tools, checkpointPrompt)
	if err != nil {
		a.logSession(sess.ID, "CHECKPOINT", "%v: transcript kept", err)
		return false
	}
	note := fmt.Sprintf("[codehalter] This step is long, so its first %d tool calls are left out from here on. Your own notes from that point:\n\n%s\n\nContinue the step from these notes. Read a file again when you need its content.", calls, notes)
	// The notes are the model's word; the check is what the project does right now.
	if ran, passed, tail := a.runPlanCheck(ctx, sess, "long step"); ran && passed {
		note += fmt.Sprintf("\n\ncodehalter ran the plan's check `%s` at this point: it PASSES, and this state is saved.", sess.checkCommand())
	} else if ran {
		note += fmt.Sprintf("\n\ncodehalter ran the plan's check `%s` at this point: it FAILS. Its output ended:\n%s", sess.checkCommand(), truncate(strings.TrimSpace(tail), 1200))
	}
	if !sess.foldSpan(from, sess.messageCount(), note) {
		return false
	}
	sess.checkpointNotBefore = 0
	slog.Info("checkpointed a long step", "sid", sess.ID, "calls", calls, "prompt", last, "grown", last-first)
	a.say(ctx, sess.ID, fmt.Sprintf("\n🗜 Step at %d calls: its transcript is replaced by the model's own notes.\n", calls))
	return true
}
