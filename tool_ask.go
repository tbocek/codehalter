package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

// askCard carries the card's title and kind in the request itself, so a client
// that dropped the tool_call update (session-registration race) still shows it.
func (a *agent) askCard(ctx context.Context, sid, title, kind string, options []permissionOption) (choice, tcId string, err error) {
	tcId = a.StartToolCall(ctx, sid, title, kind, nil)
	choice, err = a.doPermissionRequest(ctx, permissionRequest{
		SessionId: sid,
		ToolCall:  permissionToolCall{ToolCallId: tcId, Title: title, Kind: kind, Status: "in_progress"},
		Message:   title,
		Options:   options,
	})
	if err != nil {
		return "abort", tcId, err
	}
	return choice, tcId, nil
}

func (a *agent) askYesNoWithCard(ctx context.Context, sid, title, kind, yesLabel, noLabel string) (bool, string, error) {
	choice, tcId, err := a.askCard(ctx, sid, title, kind, []permissionOption{
		{OptionId: "yes", Name: yesLabel, Kind: "allow_once"},
		{OptionId: "no", Name: noLabel, Kind: "reject_once"},
	})
	return choice == "yes", tcId, err
}

// askNoYesWithCard is askYesNoWithCard with No listed first, for opt-in prompts
// (the host SSH agent, a read-only .git): a scripted run whose input ran out
// takes the first option, so these default to No.
func (a *agent) askNoYesWithCard(ctx context.Context, sid, title, kind, yesLabel, noLabel string) (bool, string, error) {
	choice, tcId, err := a.askCard(ctx, sid, title, kind, []permissionOption{
		{OptionId: "no", Name: noLabel, Kind: "reject_once"},
		{OptionId: "yes", Name: yesLabel, Kind: "allow_once"},
	})
	return choice == "yes", tcId, err
}

func (a *agent) askChoice(ctx context.Context, sid string, tcId, question string, choices []string) (string, error) {
	choice, err := a.doPermissionRequest(ctx, permissionRequest{
		SessionId: sid,
		ToolCall:  permissionToolCall{ToolCallId: tcId},
		Options:   choiceOptions(choices),
		Message:   question,
	})
	if err != nil {
		return "abort", err
	}
	return choice, nil
}

func choiceOptions(choices []string) []permissionOption {
	var options []permissionOption
	for _, c := range choices {
		options = append(options, permissionOption{OptionId: c, Name: c, Kind: "allow_once"})
	}
	return append(options, permissionOption{OptionId: "abort", Name: "Abort", Kind: "reject_once"})
}

// askFormAuto: request_permission carries only buttons, so a text box needs
// elicitation (else errNoFreeText).
func (a *agent) askFormAuto(ctx context.Context, sid string, tcId, question string, options []string, allowText bool) (string, error) {
	if !allowText || !a.clientCan("elicitation") {
		if len(options) == 0 {
			return "", errNoFreeText
		}
		return a.askChoice(ctx, sid, tcId, question, options)
	}

	// Blocks on the user, so the turn's "Done" line must not count it as active.
	start := time.Now()
	defer func() {
		if sess := a.getSession(sid); sess != nil {
			sess.addHumanWait(time.Since(start))
			sess.addInput()
		}
	}()

	props := map[string]any{}
	textTitle := "Your answer"
	var required []string
	if len(options) > 0 {
		values := make([]map[string]any, 0, len(options))
		for _, o := range options {
			values = append(values, map[string]any{"const": o, "title": o})
		}
		props[elicitChoiceKey] = map[string]any{"type": "string", "oneOf": values, "title": "Pick one"}
		textTitle = "Or type your own"
	} else {
		required = []string{elicitTextKey}
	}
	props[elicitTextKey] = map[string]any{"type": "string", "title": textTitle}

	action, content, err := a.elicitForm(ctx, sid, tcId, question, props, required)
	if err != nil {
		return "", err
	}
	if action != "accept" {
		// Unlike the button-only form, "decline" has no reject-option meaning
		// here, so it is a plain dismissal like "cancel".
		return "", errPermissionCancelled
	}
	// A typed answer wins: the user only reaches the text box by declining the
	// buttons.
	if s, _ := content[elicitTextKey].(string); strings.TrimSpace(s) != "" {
		return strings.TrimSpace(s), nil
	}
	if s, _ := content[elicitChoiceKey].(string); s != "" {
		return s, nil
	}
	return "", errPermissionCancelled
}

func (a *agent) elicitForm(ctx context.Context, sid, tcId, message string, props map[string]any, required []string) (string, map[string]any, error) {
	req := map[string]any{
		"sessionId": sid,
		"mode":      "form",
		"message":   message,
		"requestedSchema": map[string]any{
			"type":       "object",
			"properties": props,
			"required":   required,
		},
	}
	if tcId != "" {
		req["toolCallId"] = tcId
	}
	a.asking.Add(1)
	raw, err := a.conn.sendRequest(ctx, "elicitation/create", req)
	a.asking.Add(-1)
	if err != nil {
		return "", nil, err
	}
	var resp struct {
		Action  string         `json:"action"`
		Content map[string]any `json:"content"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return "", nil, err
	}
	return resp.Action, resp.Content, nil
}

// askQuestion is one entry of ask_user's `questions`.
type askQuestion struct {
	Question  string   `json:"question"`
	Options   []string `json:"options"`
	Multiple  bool     `json:"multiple"`
	AllowText bool     `json:"allow_text"`
}

// askKey names question i's field. Zero-padded, so the alphabetical order a Go map is
// marshalled in is the order asked; a question's own text box sorts right after it.
func askKey(i int) string     { return fmt.Sprintf("q%02d", i+1) }
func askTextKey(i int) string { return askKey(i) + "_text" }

// askQuestionsForm puts every question into ONE form, a field each: a pick-one list, a
// checkbox list (`multiple`), a text box, or a list plus a text box. No field is
// required: a required pick-one is pre-selected by Zed, which would answer for the user.
// The answers come back in question order, "(no answer)" where a field was left empty.
func (a *agent) askQuestionsForm(ctx context.Context, sid, tcId, intro string, qs []askQuestion) ([]string, error) {
	start := time.Now()
	defer func() {
		if sess := a.getSession(sid); sess != nil {
			sess.addHumanWait(time.Since(start))
			sess.addInput()
		}
	}()
	props := map[string]any{}
	for i, q := range qs {
		title := fmt.Sprintf("%d. %s", i+1, strings.TrimSpace(q.Question))
		if len(q.Options) == 0 {
			props[askKey(i)] = map[string]any{"type": "string", "title": title}
			continue
		}
		values := make([]map[string]any, 0, len(q.Options))
		for _, o := range q.Options {
			values = append(values, map[string]any{"const": o, "title": o})
		}
		if q.Multiple {
			props[askKey(i)] = map[string]any{"type": "array", "title": title, "items": map[string]any{"anyOf": values}}
		} else {
			props[askKey(i)] = map[string]any{"type": "string", "title": title, "oneOf": values}
		}
		if q.AllowText {
			props[askTextKey(i)] = map[string]any{"type": "string", "title": fmt.Sprintf("%d. Or in your own words", i+1)}
		}
	}
	message := strings.TrimSpace(intro)
	if message == "" {
		message = "Answer what you can; a field left empty counts as no answer."
	}
	action, content, err := a.elicitForm(ctx, sid, tcId, message, props, []string{})
	if err != nil {
		return nil, err
	}
	if action != "accept" {
		return nil, errPermissionCancelled
	}
	answers := make([]string, len(qs))
	for i := range qs {
		var parts []string
		switch v := content[askKey(i)].(type) {
		case string:
			if t := strings.TrimSpace(v); t != "" {
				parts = append(parts, t)
			}
		case []any:
			for _, x := range v {
				if t, ok := x.(string); ok && t != "" {
					parts = append(parts, t)
				}
			}
		}
		if t, _ := content[askTextKey(i)].(string); strings.TrimSpace(t) != "" {
			parts = append(parts, strings.TrimSpace(t))
		}
		answers[i] = strings.Join(parts, "; ")
	}
	return answers, nil
}

var askUserTool = Tool{Def: map[string]any{
	"type": "function",
	"function": map[string]any{
		"name": "ask_user",
		"description": "Ask the user. Several things to ask: put them ALL in `questions` in one call, one entry each; the user gets one form with a field per question and answers each on its own. " +
			"Per question: `options` for a pick-one list, `multiple` to let the user tick several of them, `allow_text` for a text box beside the options; with no options the user gets a text box. " +
			"A single question may also go in `question`/`options`/`allow_text` directly.",
		"parameters": map[string]any{
			"type":     "object",
			"required": []string{},
			"properties": map[string]any{
				"questions": map[string]any{
					"type":        "array",
					"description": "One entry per question, all shown in one form. Use it for two or more questions instead of packing them into one text.",
					"items": map[string]any{
						"type":     "object",
						"required": []string{"question"},
						"properties": map[string]any{
							"question":   map[string]any{"type": "string", "description": "One question, on its own."},
							"options":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Answers to pick from. Each string is both the label and the answer you get back."},
							"multiple":   map[string]any{"type": "boolean", "description": "The user may tick several options."},
							"allow_text": map[string]any{"type": "boolean", "description": "A text box beside the options, for an answer they do not cover."},
						},
					},
				},
				"intro":      map[string]any{"type": "string", "description": "With `questions`: one or two sentences shown above them, such as the draft the questions are about."},
				"question":   map[string]any{"type": "string", "description": "A single question, when there is only one."},
				"options":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "With `question`: answers to offer as buttons. Each string is both the label and the answer you get back. Two options ([\"Yes\", \"No\"]) is a yes/no question."},
				"allow_text": map[string]any{"type": "boolean", "description": "With `question`: let the user type their own answer instead of picking an option."},
			},
		},
	},
}, Execute: func(ctx context.Context, a *agent, sid string, rawArgs string) (string, bool) {
	var args struct {
		Questions []askQuestion `json:"questions"`
		Intro     string        `json:"intro"`
		Question  string        `json:"question"`
		Options   []string      `json:"options"`
		AllowText bool          `json:"allow_text"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "error: invalid JSON: " + err.Error(), false
	}
	qs := args.Questions
	if len(qs) == 0 && args.Question != "" {
		qs = []askQuestion{{Question: args.Question, Options: args.Options, AllowText: args.AllowText}}
	}
	if len(qs) == 0 {
		return "error: no question: put them in `questions`, one entry each", false
	}
	for i, q := range qs {
		if strings.TrimSpace(q.Question) == "" {
			return fmt.Sprintf("error: question %d of %d is empty", i+1, len(qs)), false
		}
	}
	// Nobody waits by a running /spec loop: a question here stalled it until someone came back.
	if sess := a.getSession(sid); sess != nil && sess.specFence() != "" {
		return "refused: during /spec nobody is there to answer, and an answer given here would be lost to later rounds. If the spec decides it anywhere (the chapter's screen description, its picture, a table, another item), follow that. " +
			"If it truly does not, decide in its spirit and write the decision in a code comment, or end this step with `respond` naming exactly what must be decided: the planner then asks it in the spec's QUESTIONS.md, and the user answers it when /spec starts next.", false
	}
	if len(qs) == 1 && !qs[0].Multiple {
		return a.askOne(ctx, sid, qs[0])
	}

	title := strings.TrimSpace(args.Intro)
	if title == "" {
		title = fmt.Sprintf("%d questions", len(qs))
	}
	tcId := a.StartToolCall(ctx, sid, truncate(title, 120), "think", nil)
	var answers []string
	var err error
	if a.clientCan("elicitation") {
		answers, err = a.askQuestionsForm(ctx, sid, tcId, args.Intro, qs)
	} else {
		// Buttons only: one card per question, a ticked list as a pick-one.
		for _, q := range qs {
			ans, qerr := a.askFormAuto(ctx, sid, tcId, q.Question, q.Options, q.AllowText || len(q.Options) == 0)
			if errors.Is(qerr, errNoFreeText) {
				ans, qerr = "", nil
			}
			if qerr != nil {
				err = qerr
				break
			}
			if ans == "abort" {
				ans = ""
			}
			answers = append(answers, ans)
		}
	}
	switch {
	case errors.Is(err, errPermissionCancelled):
		a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("No answer")})
		return "user dismissed the questions without answering", false
	case err != nil:
		a.FailToolCall(ctx, sid, tcId, err.Error())
		return "error: " + err.Error(), false
	}
	var b strings.Builder
	answered := 0
	for i, q := range qs {
		ans := ""
		if i < len(answers) {
			ans = answers[i]
		}
		if ans == "" {
			ans = "(no answer)"
		} else {
			answered++
		}
		fmt.Fprintf(&b, "%d. %s\n   → %s\n", i+1, strings.TrimSpace(q.Question), ans)
	}
	if answered == 0 {
		a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("No answer")})
		return "no answer given to any of the questions; use your own judgement and continue", false
	}
	a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent(b.String())})
	return "user answered:\n" + b.String() + "\nA question with no answer is yours to decide; do not ask it again.", false
}}

// askOne is the single question: buttons where the editor has no forms.
func (a *agent) askOne(ctx context.Context, sid string, q askQuestion) (string, bool) {
	allowText := q.AllowText || len(q.Options) == 0
	tcId := a.StartToolCall(ctx, sid, q.Question, "think", nil)
	answer, err := a.askFormAuto(ctx, sid, tcId, q.Question, q.Options, allowText)
	switch {
	case errors.Is(err, errNoFreeText):
		a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("This editor has no free-text prompt")})
		return "error: this editor cannot show a free-text prompt; ask again with `options`", false
	case errors.Is(err, errPermissionCancelled):
		// Not a tool failure: the user just closed the form.
		a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("No answer")})
		return "user dismissed the question without answering", false
	case err != nil:
		a.FailToolCall(ctx, sid, tcId, err.Error())
		return "error: " + err.Error(), false
	}
	if answer == "" || answer == "abort" {
		a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("No answer")})
		return "no answer given; use your own judgement and continue", false
	}
	a.CompleteToolCall(ctx, sid, tcId, []ToolCallContent{TextContent("User answered: " + answer)})
	return "user answered: " + answer, false
}

type permissionOption struct {
	OptionId string `json:"optionId"`
	Name     string `json:"name"`
	Kind     string `json:"kind"`
}

// Title/Kind/Status are set only by askCard, so Zed can register the card inline
// when the tool_call update was lost in the session-registration race.
type permissionToolCall struct {
	ToolCallId string `json:"toolCallId"`
	Title      string `json:"title,omitempty"`
	Kind       string `json:"kind,omitempty"`
	Status     string `json:"status,omitempty"`
}

type permissionRequest struct {
	SessionId string             `json:"sessionId"`
	ToolCall  permissionToolCall `json:"toolCall"`
	Options   []permissionOption `json:"options"`

	// Not sent: request_permission has no such field and a strict client rejects
	// unknown properties. elicitation/create requires it.
	Message string `json:"-"`
}

type permissionResponse struct {
	Outcome struct {
		Outcome  string `json:"outcome"`
		OptionId string `json:"optionId,omitempty"`
	} `json:"outcome"`
}

// unknownSessionBackoffs: Zed answers request_permission with -32603 "unknown
// session" until it has registered the id from our session/new response.
var unknownSessionBackoffs = []time.Duration{
	16 * time.Millisecond,
	32 * time.Millisecond,
	64 * time.Millisecond,
	128 * time.Millisecond,
	128 * time.Millisecond,
	128 * time.Millisecond,
	128 * time.Millisecond,
	128 * time.Millisecond,
}

func (a *agent) doPermissionRequest(ctx context.Context, r permissionRequest) (string, error) {
	// Blocks on the user, so the turn's "Done" line must not count it as active.
	start := time.Now()
	defer func() {
		if sess := a.getSession(r.SessionId); sess != nil {
			sess.addHumanWait(time.Since(start))
			sess.addInput()
		}
	}()
	// Every caller is asking a question, which is what elicitation is for;
	// request_permission is the fallback for clients without it.
	if a.clientCan("elicitation") {
		return a.doElicitation(ctx, r)
	}
	var raw json.RawMessage
	var err error
	a.asking.Add(1)
	defer a.asking.Add(-1)
	for attempt := 0; attempt <= len(unknownSessionBackoffs); attempt++ {
		raw, err = a.conn.sendRequest(ctx, "session/request_permission", r)
		if err == nil || !strings.Contains(err.Error(), "unknown session") || attempt == len(unknownSessionBackoffs) {
			break
		}
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-time.After(unknownSessionBackoffs[attempt]):
		}
	}
	if err != nil {
		return "", err
	}
	var resp permissionResponse
	if err := json.Unmarshal(raw, &resp); err != nil {
		return "", err
	}
	// "cancelled": dismissed without a button, unlike choosing "no"/"abort".
	if resp.Outcome.Outcome == "cancelled" {
		return "", errPermissionCancelled
	}
	return resp.Outcome.OptionId, nil
}

const (
	elicitChoiceKey = "choice"
	elicitTextKey   = "text"
)

// doElicitation uses option ids as oneOf consts, so the answer is exactly the
// optionId the permission path would return.
func (a *agent) doElicitation(ctx context.Context, r permissionRequest) (string, error) {
	values := make([]map[string]any, 0, len(r.Options))
	for _, o := range r.Options {
		values = append(values, map[string]any{"const": o.OptionId, "title": o.Name})
	}
	message := r.Message
	if message == "" {
		message = r.ToolCall.Title
	}
	action, content, err := a.elicitForm(ctx, r.SessionId, r.ToolCall.ToolCallId, message,
		map[string]any{elicitChoiceKey: map[string]any{"type": "string", "oneOf": values}},
		[]string{elicitChoiceKey})
	if err != nil {
		return "", err
	}
	switch action {
	case "accept":
		if choice, ok := content[elicitChoiceKey].(string); ok {
			return choice, nil
		}
		return "", errPermissionCancelled
	case "decline":
		// An explicit "no": the last option is the reject one in every caller.
		if n := len(r.Options); n > 0 {
			return r.Options[n-1].OptionId, nil
		}
		return "", errPermissionCancelled
	default:
		return "", errPermissionCancelled
	}
}

var errNoFreeText = errors.New("client cannot show a free-text prompt")

var errPermissionCancelled = errors.New("permission dialog dismissed")
