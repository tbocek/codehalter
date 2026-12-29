package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"log/slog"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// An empty Verify is legal only for pure-lookup subtasks that edit no files.
type subtask struct {
	Description string   `json:"description"`
	Verify      []string `json:"verify,omitempty"`
	// request: the user's request itself, before anything is planned (see orchestrate).
	request bool
}

// Also accepts `verify` as one string, which planners send for a single check: the
// rejection ended a run, with a corrective that called well-formed JSON invalid.
func (st *subtask) UnmarshalJSON(b []byte) error {
	type plain subtask
	var raw struct {
		plain
		Verify json.RawMessage `json:"verify"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	*st = subtask(raw.plain)
	st.Verify = nil
	if len(raw.Verify) == 0 || string(raw.Verify) == "null" {
		return nil
	}
	if raw.Verify[0] == '"' {
		var one string
		if err := json.Unmarshal(raw.Verify, &one); err != nil {
			return err
		}
		if strings.TrimSpace(one) != "" {
			st.Verify = []string{one}
		}
		return nil
	}
	return inField("verify", json.Unmarshal(raw.Verify, &st.Verify))
}

// inField puts back the path a nested decode loses, so a type error can name its field.
func inField(name string, err error) error {
	var te *json.UnmarshalTypeError
	if errors.As(err, &te) {
		te.Field = strings.TrimSuffix(name+"."+strings.TrimPrefix(te.Field, "."), ".")
	}
	return err
}

// Also accepts `subtasks` serialised into a string, which planners send; a
// rejection would cost a whole planning call.
func (p *planResult) UnmarshalJSON(b []byte) error {
	type plain planResult
	var raw struct {
		plain
		Subtasks json.RawMessage `json:"subtasks"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	*p = planResult(raw.plain)
	if len(raw.Subtasks) == 0 || string(raw.Subtasks) == "null" {
		return nil
	}
	if raw.Subtasks[0] == '"' {
		var inner string
		if err := json.Unmarshal(raw.Subtasks, &inner); err != nil {
			return err
		}
		// The list in the string often lacks its closing bracket (both tries of five
		// /spec rounds in a row, which stopped two items).
		raw.Subtasks = json.RawMessage(repairJSON(trimJSONArray(inner)))
	}
	return inField("subtasks", json.Unmarshal(raw.Subtasks, &p.Subtasks))
}

type planResult struct {
	Clear    bool      `json:"-"`
	Choices  []string  `json:"choices"`
	Question string    `json:"question"`
	Subtasks []subtask `json:"subtasks"`
	// A /spec round's question: the spec text that comes closest, and options with examples.
	SpecQuote string `json:"spec_quote"`
	// The completion check's proof that remaining work is asked for: words of the request.
	RequestQuote string `json:"request_quote"`
	// One command that proves the project works; codehalter runs it itself (check.go).
	Check   string       `json:"check"`
	Options []specOption `json:"options"`
	// The /spec redo audit's answer: the items that fall short. Refused anywhere else.
	Redo []string `json:"redo"`
	// An argument because a server that forces the tool call (Halogen) returns no
	// message text beside it.
	Answer string `json:"answer"`
	// Answer when given, else the message text beside the call (set by planFrom).
	answer string
}

// planProblem names how a planner submission missed its contract, with the
// corrective for the one retry: invalid JSON, prose (after the loop's own
// nudge), a plan with neither an answer, a question nor any work, or a `redo` outside
// the audit that asks for it (only the user starts /spec).
func planProblem(res toolLoopResult, p *planResult, parseErr error, audit, verify bool) (wrong, corrective string) {
	switch {
	case parseErr != nil && res.Terminal == "":
		return "the planner replied in prose instead of calling submit_plan",
			"Call the `submit_plan` tool with your plan as its arguments. Do not reply in prose."
	case parseErr != nil && errors.As(parseErr, new(*json.UnmarshalTypeError)):
		// Well-formed JSON with a field of the wrong kind: "not valid JSON" names nothing to change.
		var te *json.UnmarshalTypeError
		errors.As(parseErr, &te)
		field := orElse(te.Field, "a field")
		return fmt.Sprintf("submit_plan's `%s` had the JSON type %s and must be %s", field, te.Value, jsonKindName(te.Type)),
			fmt.Sprintf("Your `submit_plan` arguments are well-formed JSON, but `%s` has the JSON type %s and must be %s. Call it again with only that corrected.", field, te.Value, jsonKindName(te.Type))
	case parseErr != nil:
		return fmt.Sprintf("submit_plan's arguments were not valid JSON (%v)", parseErr),
			fmt.Sprintf("Your `submit_plan` arguments were not valid JSON (%v). Call it again, emitting the arguments as one well-formed JSON object.", parseErr)
	case verify && len(p.Subtasks) > 0:
		return "the planner planned changes during /spec verify, which only reports",
			"/spec verify changes nothing. Call `submit_plan` again with no subtasks and the whole report in `answer`."
	case !audit && len(p.Redo) > 0:
		return "the planner asked to reopen spec items, which only the user's /spec redo does",
			"`redo` applies only inside the /spec redo audit, and this is not one. Call `submit_plan` again without it: `subtasks` for the work, or the complete `answer`. Work too big for one plan: say so in `answer` and name `/spec`, which the user runs."
	// Whether or not it set clear: an empty plan once ended six /spec rounds in a row.
	case len(p.Subtasks) == 0 && p.answer == "" && len(p.Redo) == 0 && strings.TrimSpace(p.Question) == "":
		return "the planner submitted neither an answer nor any subtasks",
			"Your `submit_plan` had neither an answer nor subtasks, so nothing reaches the user. Call it again with EITHER the complete answer in `answer` (no subtasks) OR the subtasks that do the work. Put the fields at the top level of the arguments, `{\"subtasks\": [...]}`, not inside another key."
	}
	return "", ""
}

// unwrapPlan: a plan put inside one wrapper key, as an object or as JSON text
// (`{"plan": {...}}`, `{"plan": "[{...}]"}`), is the plan itself. Qwen3.8 did
// this six rounds in a row, copying its own call from the history, and each
// round read as an empty plan.
func unwrapPlan(raw string) string {
	var outer map[string]json.RawMessage
	if json.Unmarshal([]byte(raw), &outer) != nil || len(outer) != 1 {
		return raw
	}
	for _, inner := range outer {
		var text string
		if json.Unmarshal(inner, &text) == nil {
			// Text that is cut off counts too: a stringified plan lost its closing brackets
			// and its work, with the prose beside it passing for an answer.
			inner = json.RawMessage(repairJSON(strings.TrimSpace(text)))
		}
		var list []json.RawMessage
		if json.Unmarshal(inner, &list) == nil && len(list) == 1 {
			inner = list[0]
		}
		var plan map[string]json.RawMessage
		if json.Unmarshal(inner, &plan) == nil && (plan["subtasks"] != nil || plan["clear"] != nil || plan["answer"] != nil || plan["question"] != nil) {
			return string(inner)
		}
	}
	return raw
}

// jsonKindName says in schema words what a Go type decodes from.
func jsonKindName(t reflect.Type) string {
	switch t.Kind() {
	case reflect.Slice, reflect.Array:
		return "a list"
	case reflect.String:
		return "a string"
	case reflect.Bool:
		return "true or false"
	case reflect.Struct, reflect.Map:
		return "an object"
	default:
		return "a number"
	}
}

// A planner that misses the format again gets this many correctives before the turn
// ends: one was the limit, and an unattended run lost its whole budget to a second slip.
const maxPlanCorrectives = 3

// respond as the plan terminal is a direct answer: a plan with no subtasks.
func planFrom(res toolLoopResult) (*planResult, error) {
	if res.Terminal == respondToolName {
		return &planResult{Clear: true, answer: strings.TrimSpace(res.Text)}, nil
	}
	var p planResult
	if err := json.Unmarshal([]byte(unwrapPlan(trimJSON(res.Text))), &p); err != nil {
		return nil, err
	}
	// A question without work is what makes a plan unclear; the old `clear` argument a model
	// may still copy from its history is not read. Subtasks win over a question beside them: a
	// replay lost a whole plan to a filled-in `question`.
	p.Clear = len(p.Subtasks) > 0 || strings.TrimSpace(p.Question) == "" && len(p.Choices) == 0 && len(p.Options) == 0
	switch {
	case strings.TrimSpace(p.Answer) != "":
		// A server's tool parser can leave the next argument inside this one.
		answer, _, _ := strings.Cut(p.Answer, "<parameter=")
		p.answer = strings.TrimSpace(answer)
	case res.Terminal != "":
		p.answer = strings.TrimSpace(res.Content)
	default:
		p.answer = strings.TrimSpace(strings.Replace(res.Text, trimJSON(res.Text), "", 1))
	}
	return &p, nil
}

// Past this many clarifying questions in one planning phase, the planner's last
// plan goes on as it is.
const maxClarifications = 3

// unclearQuestion stands in when choices come without a question.
const unclearQuestion = "I'm not sure what you mean. Which of these?"

var errNoLLM = errors.New("no [[llm]] in .codehalter/settings.toml")

// Does not ask "Execute this plan?": the orchestrator does, after the whole list
// is shown. errUserCancelled means the user aborted a clarification.
func (a *agent) runPlanPhase(ctx context.Context, sid string, replanContext string) (*planResult, error) {
	conn := a.llmConn()
	if conn == nil {
		return nil, errNoLLM
	}
	sess := a.getSession(sid)
	if sess == nil {
		return nil, fmt.Errorf("no session found")
	}
	// PLAN.md lives in the cached system prompt; repeating it here would stack a copy per replan.
	marker := "Begin the PLANNING phase: produce the plan now (planning guidance is in the system prompt)."
	if replanContext != "" {
		marker = "Begin the PLANNING phase again.\n\n" + replanContext
	}
	// Planner edits would leak into history (`sed -i` cannot be blocked here).
	policy := phasePolicy{
		deny:      map[string]bool{"write_file": true, "edit_file": true},
		terminals: map[string]bool{submitPlanToolName: true, respondToolName: true},
	}
	// Planning does not stream, so the warning is all that shows during the extra round trip.
	retry := func(warning, corrective string) (*planResult, error) {
		a.say(ctx, sid, warning)
		for try := 1; ; try++ {
			res, err := a.runToolLoop(ctx, sid, conn, policy, "plan", false, 0, corrective)
			if err != nil {
				return nil, err
			}
			plan, err := planFrom(res)
			if err == nil {
				return plan, nil
			}
			if try >= maxPlanCorrectives {
				a.say(ctx, sid, fmt.Sprintf("\n⚠ Planning failed! After %d corrections the planner's answer was still not a valid plan (%v). Nothing will run.\n", try, err))
				return nil, fmt.Errorf("plan not valid JSON: %w", err)
			}
			var wrong string
			wrong, corrective = planProblem(res, nil, err, false, false)
			a.say(ctx, sid, fmt.Sprintf("\n⚠ Still not a valid plan: %s. Asking again (%d of %d).\n", wrong, try+1, maxPlanCorrectives))
		}
	}

	answerChecked := false
	for asked := 0; ; asked++ {
		sess.AddUser(marker)
		sess.saveOrLog()
		// A plan phase that errored after streaming a row never reaches renderPlan.
		sess.phaseMu.Lock()
		sess.planTableShown = false
		sess.phaseMu.Unlock()

		// stream=false: planning output is machinery; orchestrate renders the result.
		planRes, err := a.runToolLoop(ctx, sid, conn, policy, "plan", false, 0)
		if err != nil {
			return nil, err
		}
		plan, parseErr := planFrom(planRes)
		sess.rt.mu.Lock()
		audit, verify := sess.rt.specAudit, sess.rt.specVerify
		sess.rt.mu.Unlock()
		// Prose was already nudged in the loop; this retry covers what the loop cannot see.
		if wrong, corrective := planProblem(planRes, plan, parseErr, audit, verify); wrong != "" {
			// Rows already on screen must be named as not final.
			salvaged := ""
			var partial struct {
				Subtasks []subtask `json:"subtasks"`
			}
			if json.Unmarshal([]byte(repairJSON(planRes.Text)), &partial) == nil && len(partial.Subtasks) > 0 {
				salvaged = fmt.Sprintf(" %d subtask(s) already reached the table and are not final.", len(partial.Subtasks))
			}
			slog.Info("planner submission missed its contract; retrying with corrective",
				"sid", sid, "calledSubmitPlan", planRes.Terminal != "", "err", parseErr, "snippet", truncate(planRes.Text, 200))
			if plan, err = retry(fmt.Sprintf("\n⚠ Planning went wrong! %s.%s Asking the planner to try again.\n", wrong, salvaged), corrective); err != nil {
				return nil, err
			}
		}

		// An answer alone ends the turn with nothing done, and the planner has called that a plan.
		if !answerChecked && !strings.HasPrefix(replanContext, completionCheckMark) && len(plan.Subtasks) == 0 && plan.answer != "" && strings.TrimSpace(plan.Question) == "" && !audit && !verify && sess.specFence() == "" {
			answerChecked = true
			kept := plan.answer
			if plan, err = retry("", answerCheckText); err != nil {
				return nil, err
			}
			if len(plan.Subtasks) == 0 && strings.TrimSpace(plan.Question) == "" && (plan.answer == "" || strings.EqualFold(strings.Trim(strings.TrimSpace(plan.answer), "\"."), "same")) {
				plan.answer = kept
			}
		}

		// A /spec question is parked in QUESTIONS.md, and only once the spec alone can
		// answer it: a chat answer is lost to later rounds.
		if fence := sess.specFence(); fence != "" && !plan.Clear {
			q, wrong := specQuestionFrom(plan, fence)
			if wrong != "" {
				corrective := "Your question was not recorded: " + wrong + ". Read the spec again first: a layout, a label, an order or a value it states anywhere (the chapter's screen description, its picture, a table, another item) decides it, so follow that and call `submit_plan` with the subtasks. " +
					"Only if the spec truly does not decide it, call `submit_plan` again with no subtasks and: `question`, one sentence naming what the user must decide; `spec_quote`, the spec text that comes closest to deciding it, copied exactly from a spec file; `options`, 2 or 3 ways to decide it with your pick first, each a short `choice` and an `example` of what the user would see or the program would do with it (a label, a layout, a value, a line of a file)."
				if plan, err = retry(fmt.Sprintf("\n⚠ The planner asked a question that is not answerable from the spec as asked: %s. Asking it to look again.\n", wrong), corrective); err != nil {
					return nil, err
				}
				if plan.Clear {
					return plan, nil // it found the answer in the spec
				}
				q, wrong = specQuestionFrom(plan, fence)
			}
			a.say(ctx, sid, q.Question+"\n")
			sess.AddUser("Question parked for the user by the spec loop: " + q.Question)
			sess.saveOrLog()
			return nil, &specQuestionError{Q: q, Problem: wrong}
		}

		if plan.Clear || len(plan.Choices) == 0 {
			// A question with no buttons is still a question: the user answers it in chat,
			// and whatever was planned beside it waits for that answer.
			if q := strings.TrimSpace(plan.Question); !plan.Clear && q != "" {
				plan.Subtasks, plan.answer = nil, q
			}
			return plan, nil
		}
		if asked == maxClarifications {
			a.say(ctx, sid, fmt.Sprintf("\n⚠ Still unclear after %d clarifications; going on with the planner's last plan.\n", maxClarifications))
			return plan, nil
		}
		if err := a.clarify(ctx, sid, cmp.Or(plan.Question, unclearQuestion), plan.Choices); err != nil {
			return nil, err
		}
	}
}

// clarify puts a question with choices to the user as a card. The answer becomes a new user
// message, never an edit: the model's stored reply is in the server's cache.
func (a *agent) clarify(ctx context.Context, sid, question string, choices []string) error {
	a.say(ctx, sid, question)
	tcId := a.StartToolCall(ctx, sid, "Clarification needed", "think", nil)
	choice, err := a.askChoice(ctx, sid, tcId, question, choices)
	a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("User chose: " + choice)})

	note := "User chose: " + choice
	switch {
	case err != nil:
		note = "Clarification cancelled."
	case choice == "abort":
		note, err = "User aborted on clarification.", errUserCancelled
	}
	if sess := a.getSession(sid); sess != nil {
		sess.AddUser(note)
		sess.saveOrLog()
	}
	if err == nil {
		a.say(ctx, sid, "Understood: "+choice+"\n")
	}
	return err
}

// Reason feeds the replan context and the Jaccard duplicate-failure check.
type subtaskOutcome struct {
	Result  toolLoopResult
	Success bool
	Reason  string
	// OutOfCalls: the step ran out of tool calls, which says how long it took, not
	// what went wrong, so the same-failure rule does not count it.
	OutOfCalls bool
	// The executor's revision of the remaining plan; Success is false and Reason empty.
	Upsert *planResult
	// Cancelled ends the turn: the user aborted a question.
	Cancelled error
}

// errToolLoopLimit ends a tool loop that used up its calls.
var errToolLoopLimit = errors.New("tool loop exceeded")

func (a *agent) runExecutePhase(ctx context.Context, sid string, st subtask, idx, total int) subtaskOutcome {
	sess := a.getSession(sid)
	// The red-first check compares against the files as they are now. /spec rounds have
	// their own gates, and the check would run a round's tests twice.
	var root string
	var before map[string]*fileState
	if sess != nil && sess.specFence() == "" {
		root, before = dirtyFiles(sess.Cwd)
	}

	// EXECUTE.md lives in the system prompt; repeating it would stack a copy per subtask.
	var prompt strings.Builder
	if st.request {
		prompt.WriteString("EXECUTION phase: the request above. Decide first how big it is.\n")
	} else {
		fmt.Fprintf(&prompt, "EXECUTION phase: Task %d/%d\n\n%s\n", idx+1, total, st.Description)
	}
	if len(st.Verify) > 0 {
		prompt.WriteString("\n## Verify recipe: run every entry via tools before calling respond\n\n")
		for i, v := range st.Verify {
			fmt.Fprintf(&prompt, "%d. %s\n", i+1, v)
		}
	}

	if sess != nil {
		sess.AddUser(prompt.String())
		sess.saveOrLog()
	}

	// submit_plan revises the remaining plan in place (see subtaskOutcome.Upsert).
	policy := phasePolicy{terminals: map[string]bool{respondToolName: true, submitPlanToolName: true}, moreSteps: idx+1 < total, proseAnswers: st.request}
	// tool_choice=auto, not required: this phase ends only on a terminal tool, so prose is a slip the
	// phase contract corrects, but a forced call is decided before the model has weighed what it was
	// just told. Halogen starts the call for the model under "required", and the name that comes out is
	// the last one called: replayed 8 times each, the request after a refused edit ("read it with
	// read_file first") resent the same edit 8/8 under required, with the refusal rewritten or a user
	// message added too, and called read_file 8/8 under auto, reasoning off in both. The executor had
	// made 0 read_file calls in 12 runs, and edit loops of 90 to 299 calls, under required.
	conn := a.llmConn().withBody("tool_choice", "auto")
	res, err := a.runToolLoop(ctx, sid, conn, policy, "execute", true, executeFailCap)
	// Of the request itself, a question with choices goes to the user as a card, and the step goes on.
	// With nobody there it ends the turn below, as text: nothing is done yet that a guess would save.
	for asked := 0; st.request && !a.unattended && err == nil && res.Terminal == submitPlanToolName && asked < maxClarifications; asked++ {
		up, perr := planFrom(res)
		if perr != nil || up.Clear || len(up.Choices) == 0 {
			break
		}
		if cerr := a.clarify(ctx, sid, cmp.Or(strings.TrimSpace(up.Question), unclearQuestion), up.Choices); cerr != nil {
			return subtaskOutcome{Result: res, Cancelled: cerr}
		}
		res, err = a.runToolLoop(ctx, sid, conn, policy, "execute", true, executeFailCap)
	}

	out := subtaskOutcome{Result: res}
	if err != nil {
		out.Reason = "executor error: " + err.Error()
		out.OutOfCalls = errors.Is(err, errToolLoopLimit)
		return out
	}
	if res.Terminal == submitPlanToolName {
		var up planResult
		if err := json.Unmarshal([]byte(unwrapPlan(trimJSON(res.Text))), &up); err == nil && len(up.Subtasks) > 0 {
			out.Upsert = &up
			return out
		}
		// Of the request itself, a plan without work is an answer or a question to the user.
		if up, err := planFrom(res); st.request && err == nil {
			if text := cmp.Or(strings.TrimSpace(up.Question), up.answer); text != "" {
				for _, c := range up.Choices {
					text += "\n- " + c
				}
				a.say(ctx, sid, text+"\n")
				out.Result.Text, out.Success = text, true
				return out
			}
		}
		out.Reason = "executor called submit_plan with no usable subtasks"
		return out
	}
	if res.Terminal != respondToolName {
		out.Reason = "executor exited without calling respond"
		switch {
		case res.EmptyExit:
			out.Reason = "the LLM server returned an empty reply twice in a row: no text and no tool call"
		case res.FailCapExit:
			out.Reason = fmt.Sprintf("codehalter stopped the step after %d of its tool calls had failed", executeFailCap)
			if last := lastFailedCall(res.ToolUses); last != "" {
				out.Reason += "; the last one: " + last
			}
		}
		return out
	}
	// A non-zero exit is no verdict (a grep that finds nothing exits 1); the executor's own word is.
	for i := len(res.ToolUses) - 1; i >= 0; i-- {
		if u := res.ToolUses[i]; u.Name == respondToolName {
			if parseArgs(u.Input).flag("failed") {
				out.Reason = "the executor reports: " + truncate(res.Text, 400)
				return out
			}
			break
		}
	}
	if reason := a.testShowsFault(ctx, sid, root, before, res.ToolUses); reason != "" {
		out.Reason = reason
		return out
	}
	out.Success = true
	return out
}

// A failed documentation pass is logged, never the turn's failure.
func (a *agent) runDocumentPhase(ctx context.Context, sid string, exec toolLoopResult) toolLoopResult {
	docPrompt := a.loadPromptFile(sid, "DOCUMENT.md")
	if docPrompt == "" {
		return exec
	}
	sess := a.getSession(sid)
	if sess == nil {
		return exec
	}
	sess.AddUser(docPrompt)
	sess.saveOrLog()

	a.say(ctx, sid, "\n\n")
	// respond must be a terminal, or the model calls it again and trips the repetition ladder.
	docPolicy := phasePolicy{
		deny:      map[string]bool{submitPlanToolName: true},
		terminals: map[string]bool{respondToolName: true},
		proseEnds: true, // DOCUMENT.md asks for a prose reply when nothing changes
	}
	// The execute connection, so it reuses execute's warm KV prefix.
	docRes, err := a.runToolLoop(ctx, sid, a.llmConn(), docPolicy, "document", true, 0)
	if err != nil {
		slog.Warn("document phase failed", "err", err)
		return exec
	}
	exec.ToolUses = append(exec.ToolUses, docRes.ToolUses...)
	return exec
}

// Above the median plan, below the runaways; the executor reads what is left cheaply.
const planRoundNudge = 20

// A planner past this many generated tokens without a plan is thinking in circles: on an
// impossible request it hunted workarounds for 13k tokens, and a JDK upgrade plan took 13 minutes.
// Normal plans stay under it (1-3k).
const planTokenNudge = 6000

// Backstop for "different enough" calls forever; the repetition ladder catches the rest earlier.
const maxToolLoopIterations = 100

// An execute step at the cap with at least two edits and a build or test run in
// its last productiveWindow calls gets productiveExtension more, once.
const (
	productiveWindow    = 40
	productiveExtension = 50
)

// A step that stops this many of its own jobs before they finish is warned, then ended.
// One is normal (a wrong flag, rerun); every restart starts the work over from zero.
const (
	abandonWarnAt = 2
	abandonBailAt = 3
)

func describeStopped(jobs []stoppedJob) string {
	var parts []string
	for _, j := range jobs {
		parts = append(parts, fmt.Sprintf("job %d after %s", j.id, humanDuration(j.ran.Milliseconds())))
	}
	return strings.Join(parts, ", ")
}

func abandonCorrective(jobs []stoppedJob) string {
	var files []string
	for _, j := range jobs {
		files = append(files, j.files...)
	}
	out := ""
	if len(files) > 0 {
		out = " Their output went to " + strings.Join(files, ", ") + "."
	}
	return fmt.Sprintf("You stopped %s before it finished, and each restart starts the work over from zero: none of them got a result.%s "+
		"At %d stopped jobs this step ends and is planned again. Do one of these instead: "+
		"let the next job finish (call `respond` saying you are waiting for it: that parks the step, and its exit code and output come to you); "+
		"make the work small enough to finish within %s (fewer iterations, a smaller input); "+
		"or stop running it and find the answer another way, by reading the code involved.",
		describeStopped(jobs), out, abandonBailAt, humanDuration(cmdHandoverWait.Milliseconds()))
}

// An execute subtask that only reads for this long is lost: in the logs, no
// successful one read more than about 32 calls in a row, and most capped ones did.
const (
	readStreakEscalate = 20
	readStreakBail     = 40
)

// The completed small turns 400 recovery keeps verbatim (see Session.keepWindowStart).
const keepSmallTurnTokens = 10_000

// A mid-response drop (router model swap, a blip) is usually momentary. A server
// that refuses connections is restarting, which took two minutes in the logs, so
// it gets doubling waits for up to serverDownPatience. Vars so tests can shorten them.
const maxTransientStreamRetries = 5

var (
	transientStreamBackoff = 3 * time.Second
	serverDownPatience     = 5 * time.Minute
)

// Per-token updates at high rates contend for the one conn write lock, and a slow
// editor would backpressure the SSE read and stall the LLM call.
const streamFlushInterval = 200 * time.Millisecond

// No lock: the SSE loop drives sink, and the caller calls flush after llmStream returns.
func throttledStream(emit func(string)) (sink func(string), flush func()) {
	var buf strings.Builder
	var lastSent time.Time
	send := func() {
		if buf.Len() == 0 {
			return
		}
		emit(buf.String())
		buf.Reset()
		lastSent = time.Now()
	}
	sink = func(token string) {
		buf.WriteString(token)
		if time.Since(lastSent) >= streamFlushInterval {
			send()
		}
	}
	return sink, send
}

// lastFailedCall names the step's last failed tool call and what it got back, for the replan.
func lastFailedCall(uses []ToolUse) string {
	for i := len(uses) - 1; i >= 0; i-- {
		if u := uses[i]; u.Failed {
			return u.Name + " → " + truncate(strings.TrimSpace(u.Output), 200)
		}
	}
	return ""
}

// Counts FAILED rounds only; past it the subtask bounces to a replan.
const executeFailCap = 8

// stuckBailRounds: rounds of repeats with no new information before the step ends.
const stuckBailRounds = 5

// stepBackCalls: a step this long is often stuck on a fault it tests around: no error repeats, a
// number just does not get better. A compressor whose learning rule ran backwards took 150 calls.
// Asked again at six points of it, 30 times each: the fault was named 0 times as it was, 0 times
// with this text in EXECUTE.md, 13 times with it as the last message. 34 of 1850 steps get here.
const stepBackCalls = 40

const stepBackText = "[codehalter] This step has taken %d calls. If the last fixes did not help, stop fixing: read the code behind it once from the top and check each line against what it should do, or replace it with the simplest version that works."

type toolLoopResult struct {
	Text string
	// The prose beside the calls. On a terminal exit Text is the terminal's output
	// instead; runPlanPhase relies on the split.
	Content  string
	ToolUses []ToolUse
	// "" when no terminal ended the loop: a failed subtask whatever Text says.
	Terminal string
	// The loop ended on two replies in a row with no text and no tool call: the server's
	// doing or a hop's before it, where prose without a call is the model's.
	EmptyExit bool
	// FailCapExit: the loop ended on failSoftCap failed rounds. Reported as "exited without
	// calling respond", the replan read it as the model stopping, not as calls failing.
	FailCapExit bool
}

// failSoftCap > 0 ends the loop after that many FAILED rounds, 0 leaves only
// maxToolLoopIterations. The context is rebuilt from the session; corrective is stored first.
func (a *agent) runToolLoop(ctx context.Context, sid string, conn *LLMConnection, policy phasePolicy, phase string, stream bool, failSoftCap int, corrective ...string) (toolLoopResult, error) {
	sess := a.getSession(sid)
	if sess == nil {
		return toolLoopResult{}, fmt.Errorf("no session found")
	}
	for _, c := range corrective {
		sess.AddUser(c)
	}
	if len(corrective) > 0 {
		sess.saveOrLog()
	}
	return a.runToolLoopSeeded(ctx, sid, conn, a.buildLLMContext(sess), policy, phase, stream, failSoftCap)
}

// What goes on the wire is stored: runToolLoop rebuilds from the session, and an
// unstored turn would vanish from the MIDDLE of history and bust the cache.
func (a *agent) addCorrective(sid string, messages []llmMessage, text string) []llmMessage {
	if sess := a.getSession(sid); sess != nil {
		sess.AddUser(text)
		sess.saveOrLog()
	}
	return append(messages, llmMessage{Role: "user", Content: text})
}

// Repeats are keyed by the answer, not the call: a varied call (a new echo label, a
// counter in a log name) still gets the same answer. Maps, so an interleaved revisit counts.
type repetitionTracker struct {
	// A change to the project makes a command's answer new again (a re-check), but
	// not a read's: re-reading a file the edit did not touch still says nothing new.
	reads, runs repeatMemory
	// stuck: outputs that ended an earlier step of this turn by repeating.
	stuck map[uint64]bool
	// cwd and sig: the project and its fingerprint after the last observed call;
	// exact: git gave it, so it sees every change by content.
	cwd, sig string
	exact    bool
	// byState: runs memory per project state left this step. A step that flips a file
	// back and forth (sed -i to try a variant, sed -i to undo it) changes the project on
	// every call, yet it is back where it was, and the same call answers the same.
	byState  map[string]repeatMemory
	changes  int  // calls that changed the project in this step
	hitStuck bool // the last sawAgain returned an output that ended an earlier step
}

// repeatMemory: the outputs the model got, from any call, and per exact call its
// last output, whose bag catches near-identical output the hash misses (a
// timestamp in a failing build).
type repeatMemory struct {
	seen map[uint64]bool
	last map[string]uint64
	bag  map[string]map[string]bool
}

func newRepeatMemory() repeatMemory {
	return repeatMemory{seen: map[uint64]bool{}, last: map[string]uint64{}, bag: map[string]map[string]bool{}}
}

// readerTools cannot change the project.
var readerTools = map[string]bool{"read_file": true, "search": true, "continue_read": true, "screenshot": true, "view_image": true,
	"web_search": true, "web_read": true, "ask_user": true, respondToolName: true, submitPlanToolName: true}

// wroteFile: a refused or unmatched edit says otherwise.
func wroteFile(name, output string) bool {
	return (name == "edit_file" || name == "write_file") && strings.HasPrefix(output, "file written")
}

// isReadCall: the call looks something up and changes nothing.
func isReadCall(name, args string) bool {
	switch name {
	case "read_file", "search", "web_search", "web_read":
		return true
	case "run_command":
		return onlyReads(parseArgs(args).str("command"))
	}
	return false
}

func newRepetitionTracker(cwd string, stuck map[uint64]bool) *repetitionTracker {
	rt := &repetitionTracker{reads: newRepeatMemory(), runs: newRepeatMemory(), stuck: maps.Clone(stuck), cwd: cwd,
		byState: map[string]repeatMemory{}}
	if cwd != "" {
		rt.sig, rt.exact = projectSig(cwd)
	}
	return rt
}

// From the same call again, a timestamp, a pid or a counter in the output does not
// make it new. Between different calls a number can be the news ("3 passed", "5
// passed"), so there only a clock time or a date is folded.
var (
	digitRunRe = regexp.MustCompile(`\d+`)
	clockRe    = regexp.MustCompile(`\d{4}-\d\d-\d\d|\d{1,2}:\d\d(?::\d\d(?:\.\d+)?)?`)
)

// repeatMinOutput: shorter answers ("exit 0", "no matches found") come from many
// different probes alike, so across calls they say nothing about a loop; from the
// same call again they do.
const repeatMinOutput = 24

func callKey(tc toolCall) string { return tc.Function.Name + "\x00" + tc.Function.Arguments }

// answerRepeats: a write's answer ("file written successfully", its error) and a job's launch
// note read alike for any call, so only the same call again repeats them, not the same answer.
func answerRepeats(name string) bool {
	return name != "edit_file" && name != "write_file" && name != "run_background" && name != "run_server"
}

// repeatText is an output as compared across calls: no batching note, no lines the
// call spelled out itself (an echo label), clock times and dates folded.
func repeatText(args, output string) string {
	out, _, _ := strings.Cut(output, batchNoteLead)
	var own strings.Builder
	var walk func(v any)
	walk = func(v any) {
		switch v := v.(type) {
		case string:
			own.WriteString(v)
			own.WriteByte('\n')
		case []any:
			for _, e := range v {
				walk(e)
			}
		case map[string]any:
			for _, e := range v {
				walk(e)
			}
		}
	}
	var v any
	if json.Unmarshal([]byte(args), &v) == nil {
		walk(v)
	}
	spelled := own.String()
	lines := strings.Split(out, "\n")
	lines = slices.DeleteFunc(lines, func(l string) bool {
		t := strings.TrimSpace(l)
		return len(t) >= 3 && strings.Contains(spelled, t)
	})
	return strings.TrimSpace(clockRe.ReplaceAllString(strings.Join(lines, "\n"), "#"))
}

// changedBy observes the project rather than guessing from a command's text (a
// redirect, `sed -i`, a heredoc). A write tool's own word counts only where the
// look is partial (no git); with git, an edit that wrote the same bytes changed nothing.
func (rt *repetitionTracker) changedBy(tc toolCall, tu ToolUse) bool {
	if readerTools[tc.Function.Name] {
		return false
	}
	written := wroteFile(tc.Function.Name, tu.Output)
	if rt.cwd == "" {
		return written
	}
	sig, exact := projectSig(rt.cwd)
	changed := sig != rt.sig || written && !exact
	if changed {
		rt.byState[rt.sig] = rt.runs
	}
	rt.sig, rt.exact = sig, exact
	if changed {
		rt.changes++
	}
	return changed
}

// sawAgain: the call brought nothing new, since the model already got this output
// with the project as it is.
func (rt *repetitionTracker) sawAgain(tc toolCall, tu ToolUse, changed bool) bool {
	rt.hitStuck = false
	// A change makes every command's answer new (a re-run is a re-check), unless it put
	// the project back in a state this step already left: what was answered there holds.
	// The changing call's own answer is remembered either way, so the next flip to the
	// same state with the same call is caught.
	fresh := false
	if changed {
		if mem, ok := rt.byState[rt.sig]; ok && rt.cwd != "" {
			rt.runs = mem
		} else {
			rt.runs = newRepeatMemory()
			clear(rt.stuck)
			fresh = true
		}
	}
	mem := &rt.runs
	if readerTools[tc.Function.Name] {
		mem = &rt.reads
	}
	out := repeatText(tc.Function.Arguments, tu.Output)
	h := fnvHash(out)
	folded := digitRunRe.ReplaceAllString(out, "#")
	bag := issueBag([]string{folded})
	key := callKey(tc)
	last, again := mem.last[key]
	repeated := again && last == fnvHash(folded)
	if prev, ok := mem.bag[key]; ok && jaccard(prev, bag) >= stuckOutputSimilarity {
		repeated = true
	}
	// The length is the answer's, without run_command's own exit line.
	answer := strings.TrimSpace(strings.TrimPrefix(folded, "exit #"))
	if len(answer) >= repeatMinOutput && answerRepeats(tc.Function.Name) {
		repeated = repeated || mem.seen[h]
		if rt.stuck[h] {
			repeated, rt.hitStuck = true, true
		}
		mem.seen[h] = true
	}
	mem.last[key] = fnvHash(folded)
	mem.bag[key] = bag
	return repeated && !fresh
}

// projectSig fingerprints the files git reports as changed or new by content (a
// re-render of the same picture changes nothing); outside git, size and mtime of
// the first files, so not exact.
func projectSig(cwd string) (sig string, exact bool) {
	h := fnv.New64a()
	out, err := exec.Command("git", "-C", cwd, "status", "--porcelain=v1", "-z", "--untracked-files=all").Output()
	if err != nil {
		n := 0
		walkErr := filepath.WalkDir(cwd, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return nil // a file gone mid-walk is a change the next look sees
			}
			if d.IsDir() {
				if path != cwd && skipWalkDir(d.Name()) {
					return filepath.SkipDir
				}
				return nil
			}
			if n++; n > projectSigMaxFiles {
				return filepath.SkipAll
			}
			if info, err := d.Info(); err == nil {
				fmt.Fprintf(h, "%s\x00%s\x00", path, fileSum(path, info))
			}
			return nil
		})
		if walkErr != nil {
			slog.Debug("projectSig: walk", "cwd", cwd, "err", walkErr)
		}
		return strconv.FormatUint(h.Sum64(), 16), false
	}
	h.Write(out)
	hashed := 0
	for _, entry := range strings.Split(string(out), "\x00") {
		// "XY path"; a rename's second field is the old path alone, with no status.
		if len(entry) < 4 || entry[2] != ' ' {
			continue
		}
		path := filepath.Join(cwd, entry[3:])
		info, err := os.Stat(path)
		if err != nil || info.IsDir() {
			continue
		}
		if hashed++; hashed > projectSigMaxFiles || info.Size() > projectSigMaxBytes {
			fmt.Fprintf(h, "%d\x00%d\x00", info.Size(), info.ModTime().UnixNano())
			continue
		}
		// An unreadable file goes in as its error: seen the same way twice, it is no change.
		f, err := os.Open(path)
		if err != nil {
			fmt.Fprintf(h, "\x00%v\x00", err)
			continue
		}
		if _, err := io.Copy(h, f); err != nil {
			fmt.Fprintf(h, "\x00%v\x00", err)
		}
		f.Close()
	}
	return strconv.FormatUint(h.Sum64(), 16), true
}

// Bounds on projectSig's cost per call: content is hashed for this many changed
// files up to this size; past them size and mtime stand in.
const (
	projectSigMaxFiles = 500
	projectSigMaxBytes = 8 << 20
	// Outside git every file is walked, so only files this small go in by content.
	walkSigMaxBytes = 256 << 10
)

type cachedSum struct {
	size, mtime int64
	sum         string
}

// fileSums caches content hashes by path for the walk, so a call re-reads only
// files whose size or mtime moved. Content, not mtime, is what lets a file that
// `sed -i` flipped and flipped back read as the state it was.
var fileSums sync.Map

func fileSum(path string, info os.FileInfo) string {
	size, mtime := info.Size(), info.ModTime().UnixNano()
	if size > walkSigMaxBytes {
		return fmt.Sprintf("%d\x00%d", size, mtime)
	}
	if v, ok := fileSums.Load(path); ok {
		if c := v.(cachedSum); c.size == size && c.mtime == mtime {
			return c.sum
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Sprintf("%d\x00%d", size, mtime)
	}
	sum := strconv.FormatUint(fnvHash(string(data)), 16)
	fileSums.Store(path, cachedSum{size, mtime, sum})
	return sum
}

func (a *agent) announceToolCall(ctx context.Context, sid string, tc toolCall) {
	// Only MCP tools and the card-less few lack a card that already shows the arguments.
	if name := tc.Function.Name; !strings.Contains(name, "__") && name != "view_image" {
		return
	}
	shown := tc.Function.Arguments
	var pretty bytes.Buffer
	if json.Indent(&pretty, []byte(shown), "", "  ") == nil {
		shown = pretty.String()
	} // arguments too malformed to indent are shown raw, never dropped
	if shown == "" || shown == "{}" {
		a.say(ctx, sid, "\n**"+tc.Function.Name+"**\n")
		return
	}
	// Longer than any backtick run inside, so an argument cannot close the block early.
	fence := "```"
	for strings.Contains(shown, fence) {
		fence += "`"
	}
	a.say(ctx, sid, fmt.Sprintf("\n**%s**\n%sjson\n%s\n%s\n", tc.Function.Name, fence, shown, fence))
}

// loopStreams is a tool loop's live output. `stream` gates the text channel only:
// reasoning is the sole live signal during a long call.
type loopStreams struct {
	text, think func(string) // text is nil unless streaming
	flush       func()       // sends the batched tails
}

func (a *agent) newLoopStreams(ctx context.Context, sid string, stream bool) loopStreams {
	s := loopStreams{flush: func() {}}
	if sid == "" {
		return s
	}
	flushText := func() {}
	if stream {
		s.text, flushText = throttledStream(func(chunk string) {
			// Not through say: the text is logged whole in its RESPONSE block.
			a.sendUpdate(ctx, sid, messageChunk{Kind: KindAgentMessage, Content: ContentBlock{Type: "text", Text: chunk}})
		})
	}
	var flushThink func()
	s.think, flushThink = throttledStream(func(chunk string) {
		a.sendUpdate(ctx, sid, messageChunk{Kind: KindAgentThought, Content: ContentBlock{Type: "text", Text: chunk}})
	})
	s.flush = func() { flushText(); flushThink() }
	return s
}

// callModelRecovering is one model call of a tool loop, riding out the output cap,
// a dropped or refused connection and, in plan and execute, the server's
// context-full refusal (by folding history). It returns the messages too: a
// corrective turn or a fold rewrites them.
func (a *agent) callModelRecovering(ctx context.Context, sid string, sess *Session, conn *LLMConnection, messages []llmMessage, tools []map[string]any, phase string, streams loopStreams) (string, []toolCall, []llmMessage, error) {
	// Each fold step strictly shrinks the context, so recovery terminates.
	recoverStep := 0
	recoverKeepFrom := []func(*Session) int{
		func(s *Session) int { return s.keepWindowStart(keepSmallTurnTokens) },
		(*Session).lastAssistantIndex,
	}
	// Tool-loop calls append to each other, which the rewind check relies on.
	callConn := *conn
	callConn.cacheLineage = true
	capNudged, capDoubled := false, false // per round: one be-concise nudge, then one doubled cap
	transientRetries, refusals := 0, 0
	var downFor time.Duration
	for {
		// Fresh sink per attempt: an aborted attempt's partial arguments must not carry over.
		text, calls, _, err := a.llmStream(ctx, sid, &callConn, messages, tools, streams.text, streams.think, a.planTableSink(ctx, sid))
		streams.flush()
		if err == nil {
			return text, calls, messages, nil
		}
		var ce *capHitError
		if errors.As(err, &ce) {
			switch {
			case !capNudged:
				capNudged = true
				a.logSession(sid, "RECOVER", "generation hit the max_tokens cap (%d): retrying with a be-concise nudge", ce.Cap)
				if sid != "" {
					a.say(ctx, sid, "⚠ Reply hit the output-token cap; retrying with a be-concise instruction.\n")
				}
				messages = a.addCorrective(sid, messages, fmt.Sprintf(
					"Your previous response was cut off at the %d-token output limit and was DISCARDED: nothing of it was applied. Respond again, keeping the output well under that limit: be concise. If you are writing a large file, write it in parts: write_file with the first part, then extend it with edit_file.", ce.Cap))
				continue
			case !capDoubled:
				// A file that needs more than the cap cannot be made concise. The cap is
				// a sampler setting, so the doubled retry keeps the prefix cache.
				capDoubled = true
				callConn = *callConn.withBody("max_tokens", 2*ce.Cap)
				a.logSession(sid, "RECOVER", "still at the cap after the nudge: one retry with max_tokens=%d", 2*ce.Cap)
				if sid != "" {
					a.say(ctx, sid, fmt.Sprintf("⚠ Still at the cap; retrying once with max_tokens=%d.\n", 2*ce.Cap))
				}
				continue
			}
			return "", nil, messages, err
		}
		if isTransientStreamError(err) {
			wait := transientStreamBackoff
			switch refused := strings.Contains(err.Error(), "connection refused"); {
			case refused && downFor >= serverDownPatience:
				return "", nil, messages, fmt.Errorf("the LLM server refused connections for %s; start it, then send the message again: %w", humanDuration(downFor.Milliseconds()), err)
			case refused:
				wait = min(transientStreamBackoff<<refusals, time.Minute)
				refusals++
				downFor += wait
				a.logSession(sid, "RECOVER", "server refused the connection (%v): retry in %s", err, wait)
				if sid != "" && refusals == 1 {
					a.say(ctx, sid, fmt.Sprintf("\n⟲ The LLM server refuses connections (restarting?); retrying for up to %s.\n", humanDuration(serverDownPatience.Milliseconds())))
				}
			case transientRetries >= maxTransientStreamRetries:
				return "", nil, messages, fmt.Errorf("lost the connection to the LLM mid-response %d times (the server or router dropped the stream); this is usually transient, try again in a moment", transientRetries+1)
			default:
				transientRetries++
				a.logSession(sid, "RECOVER", "stream dropped mid-response (%v): retry %d/%d", err, transientRetries, maxTransientStreamRetries)
				if sid != "" {
					// Streaming cannot rewind, so the retry's repeated prefix needs this flag.
					a.say(ctx, sid, "\n⟲ Connection dropped mid-response; reconnecting.\n")
				}
			}
			select {
			case <-time.After(wait):
				continue
			case <-ctx.Done():
				return "", nil, messages, ctx.Err()
			}
		}
		if !isContextFull(err) || // 400 reject OR n_ctx-ceiling truncation
			(phase != "plan" && phase != "execute") || sess == nil {
			return "", nil, messages, err
		}
		folded := false
		for recoverStep < len(recoverKeepFrom) {
			keepFrom := recoverKeepFrom[recoverStep](sess)
			recoverStep++
			if a.foldHistory(ctx, sess, keepFrom) {
				folded = true
				break
			}
		}
		if !folded {
			return "", nil, messages, err
		}
		messages = a.buildLLMContext(sess)
	}
}

// repeatCorrective quotes every call of the current run of repeats with what it already
// said, so a cycle reads as one: at a real two-command flip-flop (each `sed -i` undid the
// other) the next call repeated 6/6 with no note; this note quoting only the last call
// left 2/8 exact repeats and 3/8 more toggles, quoting both members 0/8 and 0/8.
func repeatCorrective(repeats []repeatedCall) string {
	var b strings.Builder
	if len(repeats) == 1 {
		b.WriteString("[codehalter] You are going in circles: this call came back with an answer you already had, with the project as it is now:\n")
	} else {
		fmt.Fprintf(&b, "[codehalter] You are going in circles: these %d calls keep coming back with answers you already had, with the project as it is now:\n", len(repeats))
	}
	for i, r := range repeats {
		name, args, _ := strings.Cut(r.key, "\x00")
		what := parseArgs(args).str("command")
		if what == "" {
			what = name + " " + args
		}
		fmt.Fprintf(&b, "\n%d. `%s`\n%s\n", i+1, clipUTF8(strings.TrimSpace(what), 240), clipUTF8(strings.TrimSpace(r.output), 400))
	}
	if len(repeats) > 1 {
		b.WriteString("\nBetween them they only move the project back and forth between states it was already in, so nothing is learned. Do not run any of them again. ")
	} else {
		b.WriteString("\nRunning it again tells you nothing. Do not run it again. ")
	}
	b.WriteString("Make a change you have not tried yet with edit_file, run a different check, or, if a read came back partial, read the next part. " +
		"If you have no new idea, call `respond` with `failed: true` and say what you found.")
	return b.String()
}

// repeatedCall is a call of a stuck round, keyed like the repetition tracker.
type repeatedCall struct {
	key, output string
	hash        uint64
}

// stuckSnapshot: the calls that ended an earlier step of this turn by repeating,
// with their outputs, and those outputs as repeats are judged (repeatText hashes).
func (s *Session) stuckSnapshot() (map[string]string, map[uint64]bool) {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	return maps.Clone(s.rt.stuckCalls), maps.Clone(s.rt.stuckOutputs)
}

// recordStuck hands the calls that ended this step on to the turn's later steps.
func (s *Session) recordStuck(calls []repeatedCall) {
	s.rt.mu.Lock()
	defer s.rt.mu.Unlock()
	if s.rt.stuckCalls == nil {
		s.rt.stuckCalls, s.rt.stuckOutputs = map[string]string{}, map[uint64]bool{}
	}
	for _, c := range calls {
		s.rt.stuckCalls[c.key] = c.output
		s.rt.stuckOutputs[c.hash] = true
	}
}

func (a *agent) runToolLoopSeeded(ctx context.Context, sid string, conn *LLMConnection, messages []llmMessage, policy phasePolicy, phase string, stream bool, failSoftCap int) (toolLoopResult, error) {
	streams := a.newLoopStreams(ctx, sid, stream)
	tools := a.tools.defs()

	// Only jobs this loop's own run_command calls handed over can park it.
	loopStart := time.Now()
	planStartTokens, tokenNudged := 0, false
	if s := a.getSession(sid); s != nil {
		planStartTokens = s.turnCompletion()
	}

	var res toolLoopResult
	var allText strings.Builder
	nudged := false      // the last reply was prose and got its contract nudge
	nudgedEmpty := false // and that reply had no text either
	finish := func(err error) (toolLoopResult, error) {
		res.Text = allText.String()
		res.Content = res.Text
		return res, err
	}

	// Stuck rounds climb one ladder (nudge, warm the sampler, bail); a productive
	// round resets it. Calls that ended an earlier step of this turn are not run
	// again: successors copied them from the history, five steps in a row.
	var stuckBefore map[string]string
	var stuckOutputs map[uint64]bool
	cwd := ""
	loopSess := a.getSession(sid) // nil for a sessionless internal pass
	if loopSess != nil {
		cwd = loopSess.Cwd
		stuckBefore, stuckOutputs = loopSess.stuckSnapshot()
	}
	repeats := newRepetitionTracker(cwd, stuckOutputs)
	var stuckRounds int
	var stuckCalls []repeatedCall // distinct repeated calls of the current stuck run, oldest first
	var nudgedUI bool             // the "repeating" UI warning fires only once
	var failedRounds int
	var checkRefusals int      // "done" answers sent back because the plan's check failed
	var refusedTree string     // the files at the last of them
	var readStreak int         // execute calls since the last edit, test or build
	var abandoned []stoppedJob // this step's jobs the model stopped before they finished
	abandonWarned := false
	limit, extended := maxToolLoopIterations, false
	readNudged := false
	nextStepBack := stepBackCalls
	for iter := 0; ; iter++ {
		if iter >= limit {
			// Still editing and building at the cap is big work, not a spiral (the read
			// tripwire ends those), so it gets one extension rather than a replan.
			edits, runs := 0, 0
			for _, u := range res.ToolUses[max(0, len(res.ToolUses)-productiveWindow):] {
				switch {
				case wroteFile(u.Name, u.Output):
					edits++
				case u.Name == "run_command" && !isReadCall(u.Name, u.Input):
					runs++
				}
			}
			if extended || phase != "execute" || edits < 2 || runs < 1 {
				return finish(fmt.Errorf("%w %d iterations", errToolLoopLimit, limit))
			}
			extended = true
			limit += productiveExtension
			messages = a.addCorrective(sid, messages, fmt.Sprintf(
				"You have used %d calls on this step. You are still making progress, so you get %d more, and no more after that: finish the step, run its check, and call `respond`. What does not fit goes into `respond` as the next step.", iter, productiveExtension))
			a.say(ctx, sid, fmt.Sprintf("\n⏱ Step at %d calls and still editing and building: %d more to finish it.\n", iter, productiveExtension))
		}
		sess := a.getSession(sid)
		// Steering and finished jobs go in mid-turn, or the model polls for jobs, as one
		// plain user message: an append, so the prefix cache holds.
		if sess != nil {
			if items := sess.takePending(); len(items) > 0 {
				text, _ := a.sayPending(ctx, sid, items, true)
				messages = a.addCorrective(sid, messages, text)
			}
		}
		// Naming the blocker turns a hunt for workarounds into a refusal or a different plan.
		if phase == "plan" && sess != nil && !tokenNudged {
			if spent := sess.turnCompletion() - planStartTokens; spent >= planTokenNudge {
				tokenNudged = true
				messages = a.addCorrective(sid, messages, planTokenNudgeText(spent))
				a.say(ctx, sid, fmt.Sprintf("\n⏱ Planning at %d tokens without a plan: asked to name the blocker and change course.\n", spent))
			}
		}
		// Planning rounds are the most expensive thing codehalter does.
		if phase == "plan" && iter == planRoundNudge {
			messages = a.addCorrective(sid, messages, fmt.Sprintf("You have gathered for %d rounds. Call `submit_plan` NOW with what you have: name the files and the approach, and say in each subtask what you did not verify; the executor reads and checks cheaply.", iter))
			a.say(ctx, sid, "\n⏱ Planning past "+fmt.Sprint(planRoundNudge)+" rounds: asked to submit with what it has.\n")
		}

		if phase == "execute" && sess != nil && conn != nil && a.checkpointStep(ctx, sess, conn, messages, tools) {
			messages = a.buildLLMContext(sess)
		}
		text, calls, rewritten, err := a.callModelRecovering(ctx, sid, sess, conn, messages, tools, phase, streams)
		messages = rewritten
		if err != nil {
			if ctx.Err() == nil {
				err = &llmCallError{err}
			}
			return finish(err)
		}
		allText.WriteString(text)

		// One message per iteration, not a merged turn, so a replay reproduces the wire.
		if sess != nil {
			sess.AddAssistant(text)
			sess.recordLastPromptTokens() // stamp the call's prompt_tokens for keepWindowStart
			sess.saveOrLog()
		}

		// A closing text is as good as `respond` when the plan's check decides whether the step
		// is done, or the policy says so. Otherwise prose ends the loop where the phase allows
		// it, or gets one nudge.
		closing := strings.TrimSpace(text)
		prose := len(calls) == 0 && phase == "execute" && closing != "" && sess != nil &&
			(sess.checkCommand() != "" || policy.proseAnswers && !strings.HasSuffix(closing, ":"))
		if len(calls) == 0 && !prose {
			empty := strings.TrimSpace(text) == ""
			if policy.proseEnds || len(policy.terminals) == 0 || nudged {
				res.EmptyExit = nudged && nudgedEmpty && empty
				return finish(nil)
			}
			nudged, nudgedEmpty = true, empty
			messages = append(messages, llmMessage{Role: "assistant", Content: text})
			messages = a.addCorrective(sid, messages, contractNudge(policy, text))
			a.say(ctx, sid, "\n⚠ The model replied without the tool call this step needs; asking it once more.\n")
			continue
		}
		nudged = false

		// Before the calls enter history, so the transcript shows the read as it is done here.
		_, hasShell, _ := a.tools.lookup("run_command")
		for i, tc := range calls {
			if _, ok, _ := a.tools.lookup(tc.Function.Name); ok || !hasShell || policy.terminals[tc.Function.Name] {
				continue
			}
			if c, ok := canonicalCall(tc); ok {
				slog.Info("tool alias", "from", tc.Function.Name, "args", tc.Function.Arguments, "to", c.Function.Arguments)
				calls[i] = c
			}
		}

		messages = append(messages, llmMessage{
			Role:      "assistant",
			Content:   text,
			ToolCalls: calls,
		})

		// The rest of the batch still runs, so its results land in history.
		var terminalName, terminalMessage string
		var terminalFailed bool
		if prose {
			terminalName, terminalMessage = respondToolName, text
		}
		var failedThisRound bool
		var roundRepeats []repeatedCall // this round's calls that repeated
		hitStuck := false               // one of them was an output that ended an earlier step
		roundStuck := true              // only if EVERY call this round reproduced known output

		if sess != nil {
			sess.markReplyStart()
		}
		for _, tc := range calls {
			// Terminal payloads are already rendered: submit_plan's table, respond's text.
			if !policy.terminals[tc.Function.Name] {
				a.announceToolCall(ctx, sid, tc)
			}

			var tu ToolUse
			var content any
			denied := policy.deny[tc.Function.Name]
			key := callKey(tc)
			before, wasStuck := stuckBefore[key]
			switch {
			case denied:
				var msg string
				tu, msg = a.denyToolCall(ctx, sid, phase, tc)
				content = msg
			// Once the step wrote something, the same call may answer differently: a re-check.
			case wasStuck && repeats.changes == 0:
				msg := "not run: an earlier attempt at this task ran exactly this call again and again until codehalter ended it, so it answers nothing new. Its output, which you already have:\n\n" +
					before + "\n\nDo what the task asks with a different call; if the task asks you to look at a picture, call `screenshot` on it."
				tcId := a.StartToolCall(withToolName(ctx, tc.Function.Name), sid, tc.Function.Name+" (repeated from an ended attempt)", "tool", nil)
				a.FailToolCall(ctx, sid, tcId, "not run: this call ended an earlier attempt by repeating")
				tu, content = a.recordToolUse(sid, tc, ToolUse{Output: msg, Failed: true, StartedAt: time.Now()}), msg
			default:
				if name := tc.Function.Name; phase == "execute" && (name == "run_command" || name == "run_background") {
					for _, j := range a.jobsStoppedBy(sid, parseArgs(tc.Function.Arguments).str("command"), loopStart) {
						if !slices.ContainsFunc(abandoned, func(o stoppedJob) bool { return o.id == j.id }) {
							abandoned = append(abandoned, j)
						}
					}
				}
				tu, content = a.runToolCall(ctx, sid, tc)
			}
			res.ToolUses = append(res.ToolUses, tu)
			// A denied call is the model's mistake, not a tool failure.
			if tu.Failed && !denied {
				failedThisRound = true
			}
			changed := repeats.changedBy(tc, tu)
			res.ToolUses[len(res.ToolUses)-1].Changed = changed
			if !repeats.sawAgain(tc, tu, changed) {
				roundStuck = false
			} else {
				roundRepeats = append(roundRepeats, repeatedCall{key, tu.Output, fnvHash(repeatText(tc.Function.Arguments, tu.Output))})
				hitStuck = hitStuck || repeats.hitStuck
			}
			if phase == "execute" && !denied {
				switch name := tc.Function.Name; {
				case isReadCall(name, tc.Function.Arguments):
					readStreak++
				case name == "edit_file", name == "write_file", name == "run_command", name == "run_background", name == "run_server":
					readStreak, readNudged = 0, false
				}
			}
			if policy.terminals[tc.Function.Name] && terminalName == "" {
				terminalName, terminalMessage = tc.Function.Name, tu.Output
				terminalFailed = parseArgs(tc.Function.Arguments).flag("failed")
				// After many completion checks a step ends in their words, `submit_plan` with only
				// `answer` "done". That is `respond`; as a plan without work it failed a finished step.
				if p, err := planFrom(toolLoopResult{Text: terminalMessage, Terminal: terminalName}); phase == "execute" &&
					terminalName == submitPlanToolName && err == nil && p.Clear && len(p.Subtasks) == 0 && p.answer != "" {
					terminalName, terminalMessage = respondToolName, p.answer
				}
			}
			messages = append(messages, llmMessage{
				Role:       "tool",
				Content:    content,
				ToolCallID: tc.ID,
			})
		}
		// The terminal message came as tool arguments, never through the text stream.
		if terminalName != "" {
			// A respond while this loop's background job still runs parks the turn until
			// the job's note resumes it. Input that came in during the call (a job's exit,
			// the user's text) goes in first: the respond was written without it.
			// A plan without work is as final: the completion check said "done" while the suite
			// it had started still ran.
			final := terminalName == respondToolName
			if terminalName == submitPlanToolName {
				p, err := planFrom(toolLoopResult{Text: terminalMessage, Terminal: terminalName})
				final = err == nil && len(p.Subtasks) == 0
			}
			if final {
				if a.parkableJobs(sid, loopStart) != "" || loopSess != nil && loopSess.hasPending() {
					if streams.text != nil && terminalMessage != "" && !prose && terminalName == respondToolName {
						streams.text(terminalMessage)
						streams.flush()
					}
					resume, perr := a.parkForJobs(ctx, sid, loopStart)
					if perr != nil {
						res.Text, res.Content = terminalMessage, allText.String()
						return res, perr
					}
					messages = a.addCorrective(sid, messages, resume)
					continue
				}
			}
			// After the park: a check beside a job that still writes the files says nothing.
			if terminalName == respondToolName && phase == "execute" && sess != nil && !terminalFailed {
				if ran, passed, tail := a.runPlanCheck(ctx, sess, "step says done"); ran && !passed && checkRefusals < maxCheckRefusals && (!policy.moreSteps || sess.checkHasPassed()) && !sess.unchangedSince(refusedTree) {
					checkRefusals++
					refusedTree, _ = snapTree(sess.Cwd)
					messages = a.addCorrective(sid, messages, checkRefusalText(sess.checkCommand(), tail, maxCheckRefusals-checkRefusals))
					continue
				}
			}
			switch {
			case streams.text == nil || prose:
				// Silent internal pass, such as the planner, or streamed already.
			case terminalMessage != "":
				streams.text(terminalMessage)
				streams.flush() // the FINAL emit: never leave it batched
			default:
				a.say(ctx, sid, "(done)\n")
			}
			res.Text, res.Content, res.Terminal = terminalMessage, allText.String(), terminalName
			return res, nil
		}

		// No Terminal, so runExecutePhase records a failure to replan against.
		if failedThisRound && failSoftCap > 0 {
			failedRounds++
			if failedRounds >= failSoftCap {
				res.FailCapExit = true
				return finish(nil)
			}
		}

		// Stopping its own jobs before they finish defeats the ladder above: every restart is
		// a new command with a new job number, so nothing repeats. Seen live: a minimiser
		// stopped at each handover and started again with a new seed, 40 times.
		if len(abandoned) >= abandonBailAt {
			return finish(fmt.Errorf("stopped %d of its own jobs before they finished (%s)", len(abandoned), describeStopped(abandoned)))
		}
		if len(abandoned) >= abandonWarnAt && !abandonWarned {
			abandonWarned = true
			messages = a.addCorrective(sid, messages, abandonCorrective(abandoned))
			a.say(ctx, sid, "⚠ Stopping its own jobs before they finish: nudged the model to let one finish.\n")
		}

		// The nudge always comes first, even when one reply of parallel reads jumps past both marks.
		if readStreak >= readStreakBail && readNudged {
			return finish(fmt.Errorf("read %d calls in a row without an edit, a test or a build", readStreak))
		}
		if readStreak >= readStreakEscalate && !readNudged {
			readNudged = true
			messages = a.addCorrective(sid, messages, fmt.Sprintf(
				"You have read for %d calls in a row without changing a file or running a test. Stop gathering: make the edit, run the test, or call `respond` with what blocks you. At %d reads in a row this subtask ends and is planned again.", readStreak, readStreakBail))
			a.say(ctx, sid, "⚠ Reading without acting: nudged the model to act.\n")
		}

		if n := len(res.ToolUses); phase == "execute" && n >= nextStepBack {
			nextStepBack = n + stepBackCalls
			messages = a.addCorrective(sid, messages, fmt.Sprintf(stepBackText, n))
			a.say(ctx, sid, fmt.Sprintf("⚠ This step has taken %d calls: asked the model to step back.\n", n))
		}

		if !roundStuck {
			stuckRounds = 0
			stuckCalls = nil
			continue
		}
		stuckRounds++
		for _, r := range roundRepeats {
			stuckCalls = slices.DeleteFunc(stuckCalls, func(c repeatedCall) bool { return c.key == r.key })
			stuckCalls = append(stuckCalls, r)
		}
		if stuckRounds >= stuckBailRounds {
			if loopSess != nil {
				loopSess.recordStuck(roundRepeats)
			}
			// No error: the normal failure paths (replan, plan salvage) beat a hard error.
			return finish(nil)
		}
		if !nudgedUI && sid != "" {
			nudgedUI = true
			a.say(ctx, sid, "⚠ Repeating with no new information: nudging the model to change course.\n")
		}
		if hitStuck {
			// The call differs from the one that ended the earlier attempt; its answer does not.
			messages = a.addCorrective(sid, messages,
				"That output is the one an earlier attempt at this task got again and again until codehalter ended it. Changing the command does not change the answer. Do what the task asks with a different call; if it asks you to look at a picture, call `screenshot` on it.")
			continue
		}
		messages = a.addCorrective(sid, messages, repeatCorrective(stuckCalls[max(0, len(stuckCalls)-3):]))
	}
}

// fileState is a file's content at one moment; exists is false for a file that is not there.
type fileState struct {
	data   []byte
	exists bool
	mode   os.FileMode // 0 when not known
}

// Files above this are not kept for the red-first check; a step that changed one is not checked.
const redFirstMaxBytes = 4 << 20

// redFirstTimeout bounds the run without the fix, or five times what the run with it took if
// that is more. Without a fix for speed a test ran on for ten minutes, and a codehalter killed
// meanwhile left the project without the fix. A run that does not end shows the difference too.
var redFirstTimeout = time.Minute // a var so tests can lower it

// dirtyFiles reads every file git reports as changed or new, by absolute path. Empty
// outside a git work tree; a file too large to keep is there with a nil state.
func dirtyFiles(cwd string) (root string, files map[string]*fileState) {
	top, err := exec.Command("git", "-C", cwd, "rev-parse", "--show-toplevel").Output()
	if err != nil {
		return "", nil
	}
	root = strings.TrimSpace(string(top))
	out, err := exec.Command("git", "-C", root, "status", "--porcelain=v1", "-z", "--untracked-files=all").Output()
	if err != nil {
		slog.Debug("red-first: git status", "err", err)
		return "", nil
	}
	files = map[string]*fileState{}
	entries := strings.Split(string(out), "\x00")
	for i := 0; i < len(entries); i++ {
		entry := entries[i]
		if len(entry) < 4 || entry[2] != ' ' {
			continue
		}
		if entry[0] == 'R' || entry[0] == 'C' {
			i++ // the old path follows as a field of its own
		}
		path := filepath.Join(root, entry[3:])
		files[path] = readState(path)
	}
	return root, files
}

// readState is nil for a file too large to keep or unreadable.
func readState(path string) *fileState {
	info, err := os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return &fileState{}
	}
	if err != nil || info.IsDir() || info.Size() > redFirstMaxBytes {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	return &fileState{data: data, exists: true, mode: info.Mode().Perm()}
}

// headState is a clean file's content: the committed one, or none for a file git does not track.
func headState(root, path string) *fileState {
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return nil
	}
	out, err := exec.Command("git", "-C", root, "show", "HEAD:"+filepath.ToSlash(rel)).Output()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return &fileState{}
	}
	if err != nil {
		return nil
	}
	return &fileState{data: out, exists: true}
}

// testRunRe: a command line that runs tests, in the common runners.
var testRunRe = regexp.MustCompile(`(?i)\b(?:test|tests|pytest|jest|vitest|rspec|ctest|phpunit|mocha|unittest)\b`)

// trailingEchoRe: a test run followed by echo exit=$? always exits 0; without the echo it tells.
var trailingEchoRe = regexp.MustCompile("\\s*;\\s*echo\\b[^;|&]*$")

// docExts are not part of a fix: taking them out changes no test.
var docExts = map[string]bool{".md": true, ".txt": true, ".rst": true, ".adoc": true}

// testShowsFault is red before green. A step that changed tests and code and ended with a
// green test run is run once more with its code changes taken out (its test changes stay).
// A test that still passes then does not show what the step fixed or added: the cause can be
// elsewhere, as when a model rebuilt the release packaging for tab icons that the code never
// set, and wrote a test that passed before and after. It returns the failure reason, or "".
// The files are put back whatever happens.
func (a *agent) testShowsFault(ctx context.Context, sid, root string, before map[string]*fileState, uses []ToolUse) string {
	sess := a.getSession(sid)
	if sess == nil || root == "" {
		return ""
	}
	cmd, limit := "", redFirstTimeout
	for i := len(uses) - 1; i >= 0 && cmd == ""; i-- {
		if u := uses[i]; u.Name == "run_command" {
			c := parseArgs(u.Input).str("command")
			// A look at the log of an earlier run names "test" too, and is no run.
			if !testRunRe.MatchString(c) || onlyReads(c) {
				continue
			}
			// A pipeline or a sequence reports its last command's exit, so it cannot tell red
			// from green: all 3 firings in a 36-run replay were a go test followed by ; echo
			// and more, each costing a replan for nothing.
			c = trailingEchoRe.ReplaceAllString(c, "")
			if strings.ContainsAny(c, "|;") {
				return ""
			}
			cmd, limit = c, max(limit, 5*time.Duration(u.DurationMs)*time.Millisecond)
		}
	}
	if cmd == "" {
		return ""
	}
	_, after := dirtyFiles(sess.Cwd)
	var code, tests []string
	was := map[string]*fileState{}
	for _, path := range slices.Sorted(maps.Keys(mergeKeys(before, after))) {
		old, ok := before[path]
		if !ok {
			old = headState(root, path)
		}
		now := readState(path)
		if old == nil || now == nil {
			if old == nil && now == nil {
				continue // too large to compare, and too large to take out
			}
			return "" // one side unknown: no clean way to take the step's change out
		}
		if old.exists == now.exists && bytes.Equal(old.data, now.data) {
			continue
		}
		rel, _ := filepath.Rel(root, path)
		switch {
		case strings.HasPrefix(path, filepath.Join(sess.Cwd, ".codehalter")+string(filepath.Separator)):
			// codehalter's own session files, written all through the step
		case isTestPath(rel):
			tests = append(tests, rel)
		case !docExts[strings.ToLower(filepath.Ext(rel))]:
			code = append(code, rel)
			was[path] = old
		}
	}
	if len(tests) == 0 || len(code) == 0 {
		return ""
	}
	now := map[string]*fileState{}
	for path := range was {
		now[path] = readState(path)
	}
	putBack, err := takeOut(sess.Cwd, limit, now, was)
	if err != nil {
		slog.Warn("red-first: could not take the change out", "err", err)
		return ""
	}
	defer func() {
		if err := putBack(); err != nil {
			slog.Error("red-first: could not put a file back", "err", err)
			a.say(context.Background(), sid, fmt.Sprintf("⚠️ could not put back this step's changes after the red-first check: %v\n", err))
		}
	}()
	a.say(ctx, sid, fmt.Sprintf("🧪 Does the test show the fault? Running `%s` with this step's changes to %s taken out, its tests kept\n", cmd, strings.Join(code, ", ")))
	cctx, cancel := context.WithTimeout(ctx, limit)
	defer cancel()
	passed, _, took := a.runCheckCommand(cctx, sid, sess.Cwd, "Checking without the fix: "+cmd, cmd)
	slog.Info("red-first check", "cmd", cmd, "code", code, "tests", tests, "passed_without", passed, "took", took)
	if ctx.Err() != nil || !passed {
		switch {
		case ctx.Err() != nil:
		case cctx.Err() != nil:
			a.say(ctx, sid, fmt.Sprintf("🧪 it does not end without the change (stopped after %s): that shows the difference too\n", took))
		default:
			a.say(ctx, sid, fmt.Sprintf("🧪 it fails without the change (%s), as it should\n", took))
		}
		return ""
	}
	a.say(ctx, sid, fmt.Sprintf("🧪 it passes without the change too (%s): the test does not show the fault\n", took))
	return fmt.Sprintf("red before green failed: `%s` passes with this step's changes to %s taken out (its test changes to %s kept), so those tests do not show what the step fixed. Either they do not check the reported fault, or the fault is elsewhere and the change does not touch it. Reproduce the fault first: a test or check that FAILS on the code as it was, then the fix that turns it green",
		cmd, strings.Join(code, ", "), strings.Join(tests, ", "))
}

func mergeKeys(a, b map[string]*fileState) map[string]*fileState {
	out := maps.Clone(a)
	if out == nil {
		out = map[string]*fileState{}
	}
	maps.Copy(out, b)
	return out
}

// putState writes st back, or removes the file when st says it was not there.
func putState(path string, st *fileState) error {
	if !st.exists {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, st.data, cmp.Or(st.mode, 0o644))
}

func planTokenNudgeText(spent int) string {
	return fmt.Sprintf("You have reasoned for %d tokens in this planning phase without a plan. Stop. Name in one line what is blocking you, then decide:\n"+
		"- The request's own conditions rule it out: say so in `answer`, naming the condition.\n"+
		"- You are working out what a command would settle: submit a plan whose first subtask runs it.\n"+
		"- Otherwise: drop the approach you were on, and submit a plan that takes a different one.\n"+
		"Call `submit_plan` in your next reply.", spent)
}

// answerCheckText goes back once when a plan has only an answer: the planner has written
// "planned a subtask that runs it" into `answer` and sent no subtasks.
const answerCheckText = "Your `submit_plan` has an `answer` and no `subtasks`, so nothing will run and the turn ends now. Read the user's request once more:\n" +
	"- A question: call `submit_plan` with `answer` set to \"same\" to keep the answer you wrote.\n" +
	"- A task its own conditions rule out: call `submit_plan` with `answer` set to \"same\".\n" +
	"- Anything to do, run, start or change: call `submit_plan` with the `subtasks` that do it."
