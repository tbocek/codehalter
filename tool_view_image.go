package main

import (
	"context"
	"encoding/json"
	"fmt"
)

// view_image re-fetches an image by id from the content-addressed store, so a
// reference kept in Summary still works after compaction.

var viewImageTool = Tool{
	Def: define("view_image",
		"Look again at an image attached earlier, by the id in an `[Image img_…]` reference. Each call puts the whole image back into the prompt.",
		[]string{"id"}, map[string]any{
			"id": prop("string", "Such as `img_a1b2c3d4e5f60718`."),
		}),
	// Only a fallback: real success goes through dispatchViewImage.
	Execute: viewImageExecuteFallback,
}

func viewImageExecuteFallback(ctx context.Context, a *agent, sid string, rawArgs string) (string, bool) {
	if !a.imagesSupported.Load() {
		return "view_image: this LLM doesn't support image inputs; call run_command to inspect the attachment indirectly.", true
	}
	return "view_image: internal error: dispatch missed the intercept. Try again.", true
}

func dispatchViewImage(sess *Session, rawArgs string) (string, []any, bool) {
	var args struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return fmt.Sprintf("view_image: invalid arguments: %v", err), nil, true
	}
	if args.ID == "" {
		return "view_image: missing `id`. Pass the image id from a view_image reference, e.g. img_a1b2c3d4e5f60718.", nil, true
	}
	if sess == nil {
		return "view_image: no session", nil, true
	}
	data, mime, err := readImageFile(sess.Cwd, args.ID)
	if err != nil {
		return fmt.Sprintf("view_image: image %q not found in the session image store. References to images live in Summary (and inline in live history). Check the id matches a `view_image id=…` hint exactly.", args.ID), nil, true
	}
	text := fmt.Sprintf("[Image %s re-delivered.]", args.ID)
	return text, imageParts(text, mime, data), false
}
