package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"log/slog"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Replay rebuilds a screenshot from the stored bytes (ToolUse.ImageID), never by
// re-rendering: a changed image mid-prompt would reprocess everything after it.

const (
	screenshotDefaultWidth  = 1400
	screenshotDefaultHeight = 1200
	screenshotMaxWidth      = 2560
	screenshotMaxHeight     = 4000
	// Past this the model should scope with `selector`; it bounds an attached
	// render too.
	maxScreenshotBytes = 4 << 20
	screenshotTimeout  = 90 * time.Second
	// Page pixels left above a `selector` element.
	screenshotMargin = 40
	// How many matches of `selector` are measured.
	screenshotMaxBoxes = 40
)

var (
	headOpenRe  = regexp.MustCompile(`(?i)<head[^>]*>`)
	bodyCloseRe = regexp.MustCompile(`(?i)</body>`)
)

var screenshotTool = Tool{
	Def: define("screenshot",
		"Render a local HTML, SVG or image file with headless Firefox and look at it. Check each rendering you changed (CSS, template, page) this way instead of asking the user. With `selector` it also measures: position and size in px of every match, and the gap to the match before it.",
		[]string{"path"}, map[string]any{
			"path":     prop("string", "The BUILT file the user sees, in the project or /tmp, no URL."),
			"selector": prop("string", "CSS selector, a list too: `.video, .caption`. The first match is put at the top, every match is measured."),
			"region":   listProp(prop("integer", ""), "Only for a picture file: [x, y, width, height] in its own pixels, returned enlarged."),
			"width":    prop("integer", fmt.Sprintf("Viewport in px, default %d, max %d.", screenshotDefaultWidth, screenshotMaxWidth)),
			"height":   prop("integer", fmt.Sprintf("Default %d, max %d.", screenshotDefaultHeight, screenshotMaxHeight)),
		}),
	// Only a fallback: real success goes through dispatchScreenshot.
	Execute: screenshotExecuteFallback,
}

// screenshotExecuteFallback is reached when the LLM takes no images. The numbers of a
// `selector` need none; else tell the user, who can fix the config, rather than burn a
// browser launch.
func screenshotExecuteFallback(ctx context.Context, a *agent, sid string, rawArgs string) (string, bool) {
	if !a.imagesSupported.Load() {
		args := parseArgs(rawArgs)
		if selector := strings.TrimSpace(args.str("selector")); selector != "" {
			rel, abs, bin, bad := screenshotTarget(a, sid, args)
			if bad != "" {
				return bad, true
			}
			if bin != "" {
				_, note, err := renderPage(ctx, bin, abs, selector,
					clampDimension(args, "width", screenshotDefaultWidth, screenshotMaxWidth), clampDimension(args, "height", screenshotDefaultHeight, screenshotMaxHeight))
				if err != nil {
					return "screenshot: " + err.Error(), true
				}
				return "[" + rel + " rendered; this LLM takes no images, so only the numbers.]" + note, false
			}
		}
		a.say(ctx, sid, "❕ The model asked for a screenshot, but this LLM reports no image support, so it can't be shown one. If your model does accept images, set `image_support = true` on its [[llm]] entry in settings.toml.\n")
		return "screenshot: this LLM doesn't accept image inputs, so the rendering can't be delivered (the user has been told). Verify it as a NUMBER instead: pass `selector` and it returns the position and size of every match.", true
	}
	return "screenshot: internal: dispatch missed the intercept. Try once more; if it persists, verify the rendering as a number instead.", true
}

// dispatchScreenshot's text is both ToolUse.Output and parts[0], so a replay
// from the stored output and bytes is byte-identical to the live call.
func dispatchScreenshot(ctx context.Context, a *agent, sid string, rawArgs string) (string, []any, string, bool) {
	sess := a.getSession(sid)
	if sess == nil {
		return "screenshot: no session", nil, "", true
	}
	args := parseArgs(rawArgs)
	rel, abs, bin, bad := screenshotTarget(a, sid, args)
	if bad != "" {
		return bad, nil, "", true
	}
	if bin == "" {
		return a.viewPicture(ctx, sid, sess, rel, abs, args)
	}
	width := clampDimension(args, "width", screenshotDefaultWidth, screenshotMaxWidth)
	height := clampDimension(args, "height", screenshotDefaultHeight, screenshotMaxHeight)
	selector := strings.TrimSpace(args.str("selector"))

	title := fmt.Sprintf("Screenshot: %s (%dx%d)", rel, width, height)
	tcID := a.StartToolCall(ctx, sid, title, "read", []ToolCallLocation{{Path: rel}})

	png, note, err := renderPage(ctx, bin, abs, selector, width, height)
	if err != nil {
		msg := "screenshot: " + err.Error()
		a.FailToolCall(ctx, sid, tcID, msg)
		return msg, nil, "", true
	}
	id, err := storeImage(sess.Cwd, "image/png", png)
	if err != nil {
		msg := "screenshot: rendered but could not be stored: " + err.Error()
		a.FailToolCall(ctx, sid, tcID, msg)
		return msg, nil, "", true
	}
	text := fmt.Sprintf("[Screenshot of %s (%dx%d) attached as %s.]%s", rel, width, height, id, note)
	a.CompleteToolCall(ctx, sid, tcID, []ToolCallContent{TextContent(fmt.Sprintf("%s, %d KiB%s", id, len(png)/1024, note))})
	return text, imageParts(text, "image/png", png), id, false
}

// screenshotTarget resolves the file to render and the browser for it; bin is empty for a
// picture file, which needs none. bad is what to tell the model instead.
func screenshotTarget(a *agent, sid string, args toolArgs) (rel, abs, bin, bad string) {
	rel = strings.TrimSpace(args.str("path"))
	if rel == "" {
		return "", "", "", "screenshot: missing `path`. Pass the project-relative path of the file to render, e.g. `out/index.html`."
	}
	abs, err := a.resolvePath(sid, rel)
	if err != nil {
		return "", "", "", "screenshot: " + err.Error()
	}
	if info, err := os.Stat(abs); err != nil || info.IsDir() {
		return "", "", "", fmt.Sprintf("screenshot: %s is not a readable file. Only files inside the project or /tmp can be rendered; there is no URL mode.", rel)
	}
	switch strings.ToLower(filepath.Ext(abs)) {
	case ".png", ".jpg", ".jpeg":
		return rel, abs, "", ""
	}
	if bin, err = findFirefox(); err != nil {
		return "", "", "", "screenshot: " + err.Error() + ". Install it (the OS skill has the package name) and call screenshot again."
	}
	return rel, abs, bin, ""
}

// imageParts is shared by live dispatch and history replay, which keeps a
// replayed turn byte-identical and the prefix cache intact.
func imageParts(text, mime string, data []byte) []any {
	return []any{map[string]any{"type": "text", "text": text}, imageURLPart(mime, data)}
}

func imageURLPart(mime string, data []byte) map[string]any {
	return map[string]any{
		"type": "image_url",
		"image_url": map[string]string{
			"url": fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(data)),
		},
	}
}

func clampDimension(args toolArgs, key string, def, max int) int {
	n, ok := args.num(key)
	if !ok || n <= 0 {
		return def
	}
	return min(n, max)
}

// renderPage never writes to the project tree, not even to instrument the page.
func renderPage(ctx context.Context, bin, page, selector string, width, height int) ([]byte, string, error) {
	tmp, err := os.MkdirTemp("", "codehalter-shot-")
	if err != nil {
		return nil, "", err
	}
	defer func() {
		if err := os.RemoveAll(tmp); err != nil {
			slog.Debug("screenshot: could not remove temp dir", "dir", tmp, "err", err)
		}
	}()
	// Without its own --profile (and --no-remote --new-instance) Firefox attaches
	// to an already-running instance and hangs until the timeout.
	profile := filepath.Join(tmp, "profile")
	if err := os.Mkdir(profile, 0o700); err != nil {
		return nil, "", err
	}
	shot := filepath.Join(tmp, "shot.png")

	target, note := page, ""
	var b *beacon
	if selector != "" {
		b, err = startBeacon()
		if err != nil {
			return nil, "", err
		}
		defer b.Close()
		target, err = writeInstrumented(tmp, page, selector, b.URL())
		if err != nil {
			return nil, "", err
		}
	}

	runCtx, cancel := context.WithTimeout(ctx, screenshotTimeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, bin,
		"--headless", "--no-remote", "--new-instance",
		"--profile", profile,
		"--window-size", fmt.Sprintf("%d,%d", width, height),
		"--screenshot", shot,
		"file://"+target)
	cmd.Env = append(firefoxEnv(tmp), "MOZ_HEADLESS=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, "", fmt.Errorf("firefox failed: %v (%s)", err, truncate(strings.TrimSpace(string(out)), 300))
	}

	data, err := os.ReadFile(shot)
	if err != nil {
		return nil, "", fmt.Errorf("firefox exited 0 but wrote no screenshot: %v", err)
	}
	if len(data) == 0 {
		return nil, "", errors.New("firefox wrote an empty screenshot (out of disk space?)")
	}
	if len(data) > maxScreenshotBytes {
		return nil, "", fmt.Errorf("screenshot is %d KiB, over the %d KiB cap. Narrow it with `selector` or a smaller `height`",
			len(data)/1024, maxScreenshotBytes/1024)
	}
	if b != nil {
		note = "\n" + selectorNote(selector, b.report())
	}
	return data, note, nil
}

// pageReport is what the instrumented page sends: the number of matches, and the boxes of
// the first screenshotMaxBoxes in page px. A box without a size is not rendered.
type pageReport struct {
	Matched int `json:"matched"`
	Boxes   []struct {
		Name string  `json:"name"`
		L    float64 `json:"l"`
		T    float64 `json:"t"`
		R    float64 `json:"r"`
		B    float64 `json:"b"`
		Off  bool    `json:"off"` // display:none, or inside one
	} `json:"boxes"`
}

// firefoxEnv gives a Firefox of codehalter's own a home in its temp dir: beside its profile it
// writes crash and profile files to the user's.
func firefoxEnv(tmp string) []string {
	return append(os.Environ(), "HOME="+tmp, "XDG_CONFIG_HOME="+tmp, "XDG_CACHE_HOME="+tmp)
}

// selectorNote says where the matches are, as numbers: without them every run on a layout
// complaint wrote its own Firefox probe, up to fifteen commands in one turn. A selector that
// matched nothing is said, else the model gets the top of the page with no reason to doubt it.
func selectorNote(selector, report string) string {
	var p pageReport
	if err := json.Unmarshal([]byte(report), &p); err != nil {
		return fmt.Sprintf("Selector %q could not be resolved (no valid CSS selector, or the page reported nothing), so this is the top of the page.", selector)
	}
	if p.Matched == 0 || len(p.Boxes) == 0 {
		return fmt.Sprintf("Selector %q matched NO element, so this is the top of the page, not what you asked for.", selector)
	}
	px := func(v float64) string { return strconv.FormatFloat(math.Round(v*10)/10, 'f', -1, 64) }
	var sb strings.Builder
	fmt.Fprintf(&sb, "Selector %q matched %d, the first at the top of the shot. Measured in page px:", selector, p.Matched)
	for i, b := range p.Boxes {
		if b.Off {
			fmt.Fprintf(&sb, "\n%d %s: not displayed", i+1, b.Name)
			continue
		}
		fmt.Fprintf(&sb, "\n%d %s: x %s to %s, y %s to %s (%s x %s)", i+1, b.Name, px(b.L), px(b.R), px(b.T), px(b.B), px(b.R-b.L), px(b.B-b.T))
		if i == 0 || p.Boxes[i-1].Off {
			continue
		}
		// The distance per axis; negative is an overlap on that axis. Half a pixel is rounding.
		o := p.Boxes[i-1]
		dx, dy := max(b.L-o.R, o.L-b.R), max(b.T-o.B, o.T-b.B)
		side := func(after bool, yes, no string) string {
			if after {
				return yes
			}
			return no
		}
		switch {
		case dx <= -0.5 && dy > -0.5:
			fmt.Fprintf(&sb, ", %s %s %d", px(max(0, dy)), side(b.T >= o.T, "below", "above"), i)
		case dy <= -0.5 && dx > -0.5:
			fmt.Fprintf(&sb, ", %s %s %d", px(max(0, dx)), side(b.L >= o.L, "right of", "left of"), i)
		case dx <= -0.5 && dy <= -0.5:
			if b.L >= o.L-0.5 && b.R <= o.R+0.5 && b.T >= o.T-0.5 && b.B <= o.B+0.5 {
				fmt.Fprintf(&sb, ", inside %d", i)
			} else {
				fmt.Fprintf(&sb, ", overlaps %d by %s x %s", i, px(-dx), px(-dy))
			}
		}
	}
	if more := p.Matched - len(p.Boxes); more > 0 {
		fmt.Fprintf(&sb, "\n(%d more not measured)", more)
	}
	return sb.String()
}

func writeInstrumented(dir, page, selector, beaconURL string) (string, error) {
	raw, err := os.ReadFile(page)
	if err != nil {
		return "", err
	}
	selJSON, err := json.Marshal(selector)
	if err != nil {
		return "", err
	}
	urlJSON, err := json.Marshal(beaconURL)
	if err != nil {
		return "", err
	}
	html := string(raw)
	base := fmt.Sprintf("<base href=\"file://%s/\">", filepath.Dir(page))
	if loc := headOpenRe.FindStringIndex(html); loc != nil {
		html = html[:loc[1]] + base + html[loc[1]:]
	} else {
		html = base + html
	}
	// translateY, not scrollTop: --screenshot renders from the document top
	// however it was scrolled. The XHR is synchronous so it beats Firefox's exit.
	script := fmt.Sprintf(`<script>window.addEventListener('load', function () {
  var els = document.querySelectorAll(%s), rep = {matched: els.length, boxes: []};
  for (var i = 0; i < els.length && i < %d; i++) {
    var el = els[i], r = el.getBoundingClientRect(), cls = (el.getAttribute('class') || '').trim();
    rep.boxes.push({name: el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (cls ? '.' + cls.split(/\s+/).slice(0, 2).join('.') : ''),
      l: r.left + window.scrollX, t: r.top + window.scrollY, r: r.right + window.scrollX, b: r.bottom + window.scrollY, off: !el.getClientRects().length});
  }
  if (els.length) {
    document.documentElement.style.transform = 'translateY(' + (%d - rep.boxes[0].t) + 'px)';
  }
  var x = new XMLHttpRequest();
  x.open('GET', %s + '?' + encodeURIComponent(JSON.stringify(rep)), false);
  try { x.send(); } catch (e) {}
});</script>`, selJSON, screenshotMaxBoxes, screenshotMargin, urlJSON)
	if loc := bodyCloseRe.FindStringIndex(html); loc != nil {
		html = html[:loc[0]] + script + html[loc[0]:]
	} else {
		html += script
	}
	out := filepath.Join(dir, "page.html")
	if err := os.WriteFile(out, []byte(html), 0o600); err != nil {
		return "", err
	}
	return out, nil
}

// beacon gets a value out of headless Firefox, which has no --dump-dom: the page
// GETs a loopback URL with the payload as its query string.
type beacon struct {
	ln net.Listener
	ch chan string
}

func startBeacon() (*beacon, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("could not open the loopback listener the page reports to: %w", err)
	}
	b := &beacon{ln: ln, ch: make(chan string, 1)}
	srv := &http.Server{
		ReadHeaderTimeout: 5 * time.Second,
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case b.ch <- r.URL.RawQuery:
			default: // first report wins
			}
			w.Header().Set("Content-Length", "0")
			w.WriteHeader(http.StatusOK)
		}),
	}
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, net.ErrClosed) {
			slog.Debug("screenshot beacon stopped", "err", err)
		}
	}()
	return b, nil
}

func (b *beacon) URL() string { return "http://" + b.ln.Addr().String() + "/" }

func (b *beacon) Close() {
	if err := b.ln.Close(); err != nil {
		slog.Debug("screenshot beacon close", "err", err)
	}
}

// report does not block: the XHR is synchronous, so once Firefox has exited the
// payload is already in the channel.
func (b *beacon) report() string {
	select {
	case q := <-b.ch:
		v, err := url.QueryUnescape(q)
		if err != nil {
			return q
		}
		return v
	default:
		return ""
	}
}

// attachRenderedScreen returns an empty id when there is nothing to attach. It
// stores and builds parts like screenshot, so replay rebuilds the same message.
// sameAs is set instead of id when the render is a picture already in view.
func (a *agent) attachRenderedScreen(ctx context.Context, sid, rawArgs, result string, since time.Time) (text string, parts []any, id, sameAs string) {
	cmd := parseArgs(rawArgs).str("command")
	if !strings.Contains(cmd, "snapshot") || !strings.HasPrefix(result, "exit 0\n") {
		return "", nil, "", ""
	}
	sess := a.getSession(sid)
	if sess == nil {
		return "", nil, "", ""
	}
	written := pngsWrittenSince(sess.Cwd, since)
	// A recipe can write several files per screen (the subject's crop, then the page behind
	// it as a sidecar), or several screens at once. The newest is then the sidecar, and a
	// round that rendered 06-lane.png beside spec/img/06-lane.png never got them compared.
	pics := specPicturesByStem(sess.Cwd)
	specOf := func(p string) string {
		stem := strings.TrimSuffix(filepath.Base(p), filepath.Ext(p))
		for _, pic := range pics[strings.ToLower(stem)] {
			if filepath.Join(sess.Cwd, pic) != p { // a render written into the spec folder is no picture of itself
				return pic
			}
		}
		return ""
	}
	// Named as a whole word: `snapshot 06-lane-wide` does not name 06-lane.
	named := func(p string) bool {
		stem := strings.TrimSuffix(filepath.Base(p), filepath.Ext(p))
		if stem == "" {
			return false
		}
		return regexp.MustCompile(`(^|[^\pL\p{Nd}_-])` + regexp.QuoteMeta(stem) + `([^\pL\p{Nd}_-]|$)`).MatchString(cmd)
	}
	rank := func(p string) int {
		switch {
		case specOf(p) != "" && named(p):
			return 0
		case specOf(p) != "":
			return 1
		}
		return 2
	}
	slices.SortStableFunc(written, func(x, y string) int { return rank(x) - rank(y) })
	png, spec := "", ""
	var data []byte
	for _, p := range written {
		if b, err := os.ReadFile(p); err == nil && len(b) > 0 && len(b) <= maxScreenshotBytes {
			png, data = p, b
			break
		}
	}
	if png == "" {
		return "", nil, "", ""
	}
	// Other screens with a picture of their own are named, so the round renders each.
	var others []string
	for _, p := range written {
		if pic := specOf(p); p != png && pic != "" {
			if rel, err := filepath.Rel(sess.Cwd, p); err == nil {
				others = append(others, fmt.Sprintf("%s (spec picture %s)", filepath.ToSlash(rel), pic))
			}
		}
	}
	if len(others) > 0 {
		result += fmt.Sprintf("\n[codehalter, not the user: this command also rendered %s; only one render is attached per command, so render each of those on its own to see it beside its picture.]", strings.Join(others, ", "))
	}
	// The spec's own picture of this screen goes beside the render: told to compare in
	// words, a round passed with the page laid out other than its picture.
	if spec = specOf(png); spec != "" {
		both, err := sideBySide(filepath.Join(sess.Cwd, spec), data)
		if err != nil {
			slog.Debug("attachRenderedScreen: no side by side", "spec", spec, "err", err)
			spec = ""
		} else {
			data = both
		}
	}
	data = downscalePNG(data, attachMaxSide)
	rel, err := filepath.Rel(sess.Cwd, png)
	if err != nil {
		rel = png
	}
	rel = filepath.ToSlash(rel)
	if same, _ := storeImage("", "image/png", data); sess.imageInView(same) {
		a.say(ctx, sid, fmt.Sprintf("👁 the rendered screen %s is unchanged (%s): not attached again\n", rel, same))
		if spec != "" {
			return result + fmt.Sprintf("\n[codehalter, not the user: %s%s: the spec's picture on the left and the screen this command rendered, %s, on the right, is the same picture as %s, which is already in your view above, so it is not attached again: nothing on the screen changed. Rendering it again shows the same; change the code where the arrangement differs from the picture.]", sideBySideMark, spec, rel, same), nil, "", same
		}
		return result + fmt.Sprintf("\n[codehalter, not the user: the screen this command rendered, %s, is the same picture as %s, which is already in your view above, so it is not attached again: nothing on it changed. Rendering it again shows the same; change the code, or look at the spec's picture with `screenshot` and compare.]", rel, same), nil, "", same
	}
	id, err = storeImage(sess.Cwd, "image/png", data)
	if err != nil {
		slog.Debug("attachRenderedScreen: could not store the render", "png", png, "err", err)
		return "", nil, "", ""
	}
	size := ""
	if cfg, _, err := image.DecodeConfig(bytes.NewReader(data)); err == nil {
		size = fmt.Sprintf(", %dx%d px as attached", cfg.Width, cfg.Height)
	}
	if spec != "" {
		text = result + fmt.Sprintf("\n[codehalter, not the user: %s%s. Attached below as %s%s: on the LEFT the spec's picture %s, on the RIGHT the screen this command rendered, %s, scaled to the same height. Compare the arrangement before anything else: what sits left or right, above or below, in the header bar or under it, what is split by a divider and which way, the order of the controls, what is missing or extra. Name every difference, fix those the spec text asks for, then render again. For a closer look at one part, call screenshot on either file with \"region\": [x, y, width, height] in that file's own pixels.]", sideBySideMark, spec, id, size, spec, rel)
		a.say(ctx, sid, fmt.Sprintf("👁 attached the rendered screen %s beside the spec's picture %s\n", rel, spec))
		return text, imageParts(text, "image/png", data), id, ""
	}
	text = result + fmt.Sprintf("\n[codehalter, not the user: the screen this command rendered, %s%s, is attached below as %s. For a closer look at one part, call screenshot on that file with \"region\": [x, y, width, height] in the file's own pixels; never crop with a script. Look at it now, before anything else: is every widget the spec names on it, in the order it says; is anything empty, overlapping, cut off or unlabeled? Where the spec has its own picture of this screen (its image with the same name), look at that too with `screenshot` and compare widgets, order and labels, not pixels. Fix what you see, then render again.]", rel, size, id)
	a.say(ctx, sid, fmt.Sprintf("👁 attached the rendered screen %s to the model's view\n", rel))
	return text, imageParts(text, "image/png", data), id, ""
}

// sideBySideMark opens the note of a render shown beside the spec's picture; the
// /spec gate finds a compared picture by it.
const sideBySideMark = "side by side with the spec's picture "

// specPicturesByStem maps a lower-cased file stem to the spec's pictures of that name
// (shots/04-prepare.png belongs with spec/img/04-prepare.png), relative to cwd, in walk
// order. The spec folder is the /spec ledger's, else `spec`.
func specPicturesByStem(cwd string) map[string][]string {
	dir := "spec"
	if cfg, err := loadSpecConfig(cwd); err == nil && cfg != nil && cfg.SpecDir != "" {
		dir = cfg.SpecDir
	}
	pics := map[string][]string{}
	walkErr := filepath.WalkDir(filepath.Join(cwd, dir), func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		ext := strings.ToLower(filepath.Ext(path))
		if ext != ".png" && ext != ".jpg" && ext != ".jpeg" {
			return nil
		}
		if rel, err := filepath.Rel(cwd, path); err == nil {
			stem := strings.ToLower(strings.TrimSuffix(d.Name(), filepath.Ext(path)))
			pics[stem] = append(pics[stem], filepath.ToSlash(rel))
		}
		return nil
	})
	if walkErr != nil {
		slog.Debug("specPicturesByStem: walking the spec folder", "dir", dir, "err", walkErr)
	}
	return pics
}

// sideBySideGap is the grey bar between the two pictures.
const sideBySideGap = 16

// sideBySide puts the picture at specPath left of the render, the spec's scaled to the
// render's height, as one PNG.
func sideBySide(specPath string, render []byte) ([]byte, error) {
	specData, err := os.ReadFile(specPath)
	if err != nil {
		return nil, err
	}
	left, _, err := image.Decode(bytes.NewReader(specData))
	if err != nil {
		return nil, fmt.Errorf("the spec's picture: %w", err)
	}
	right, _, err := image.Decode(bytes.NewReader(render))
	if err != nil {
		return nil, fmt.Errorf("the render: %w", err)
	}
	h := right.Bounds().Dy()
	lb := left.Bounds()
	lw, rw := max(1, lb.Dx()*h/max(1, lb.Dy())), right.Bounds().Dx()
	scaled := scalePicture(left, lb, lw, h)
	out := image.NewRGBA(image.Rect(0, 0, lw+sideBySideGap+rw, h))
	draw.Draw(out, out.Bounds(), &image.Uniform{color.Gray{Y: 128}}, image.Point{}, draw.Src)
	draw.Draw(out, image.Rect(0, 0, lw, h), scaled, image.Point{}, draw.Src)
	draw.Draw(out, image.Rect(lw+sideBySideGap, 0, lw+sideBySideGap+rw, h), right, right.Bounds().Min, draw.Src)
	var buf bytes.Buffer
	if err := png.Encode(&buf, out); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// scalePicture draws b of src at w x h. It averages the source pixels each target pixel
// covers, so a downscale keeps thin lines; an upscale repeats pixels.
func scalePicture(src image.Image, b image.Rectangle, w, h int) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		y0 := b.Min.Y + y*b.Dy()/h
		y1 := max(y0+1, b.Min.Y+(y+1)*b.Dy()/h)
		for x := 0; x < w; x++ {
			x0 := b.Min.X + x*b.Dx()/w
			x1 := max(x0+1, b.Min.X+(x+1)*b.Dx()/w)
			var r, g, bl, al, n uint32
			for sy := y0; sy < y1; sy++ {
				for sx := x0; sx < x1; sx++ {
					cr, cg, cb, ca := src.At(sx, sy).RGBA()
					r, g, bl, al, n = r+cr, g+cg, bl+cb, al+ca, n+1
				}
			}
			dst.Set(x, y, color.RGBA64{uint16(r / n), uint16(g / n), uint16(bl / n), uint16(al / n)})
		}
	}
	return dst
}

// attachMaxSide halves a HiDPI (2x) snapshot back to window size, where text is
// still sharp, at a quarter of the vision cost.
const attachMaxSide = 1600

// downscalePNG uses a whole factor, so a 2x render comes back at exactly 1x.
func downscalePNG(data []byte, max int) []byte {
	src, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return data
	}
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	f := 1
	for (w+f-1)/f > max || (h+f-1)/f > max {
		f++
	}
	if f == 1 {
		return data
	}
	var out bytes.Buffer
	if err := png.Encode(&out, scalePicture(src, image.Rect(b.Min.X, b.Min.Y, b.Min.X+w/f*f, b.Min.Y+h/f*f), w/f, h/f)); err != nil {
		return data
	}
	return out.Bytes()
}

// pngsWrittenSince lists the PNGs under root modified at or after t, newest first; equal
// times keep walk order, so the pick is the same every run. Some filesystems keep
// whole-second mtimes: a time with no nanoseconds counts from the start of t's second,
// while on the rest a file the command before wrote in that same second stays out.
func pngsWrittenSince(root string, t time.Time) []string {
	type found struct {
		path string
		mod  time.Time
	}
	var all []found
	walkFiles(root, func(path, _ string, d os.DirEntry) bool {
		if !strings.EqualFold(filepath.Ext(path), ".png") {
			return true
		}
		info, err := d.Info()
		if err != nil {
			return true
		}
		if mod := info.ModTime(); !mod.Before(t) || mod.Nanosecond() == 0 && !mod.Before(t.Truncate(time.Second)) {
			all = append(all, found{path, mod})
		}
		return true
	})
	slices.SortStableFunc(all, func(x, y found) int { return y.mod.Compare(x.mod) })
	paths := make([]string, len(all))
	for i, f := range all {
		paths[i] = f.path
	}
	return paths
}

// The kernel dates a write with the clock of its last tick, so a fast render can be dated
// before the time taken just ahead of it and be missed by pngsWrittenSince. Waiting this
// long after taking the time rules that out: a tick at 100 Hz, doubled.
const mtimeTick = 20 * time.Millisecond

const pictureRegionMaxSide = 1400

func (a *agent) viewPicture(ctx context.Context, sid string, sess *Session, rel, abs string, args toolArgs) (string, []any, string, bool) {
	data, err := os.ReadFile(abs)
	if err != nil {
		return "screenshot: " + err.Error(), nil, "", true
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return fmt.Sprintf("screenshot: %s could not be decoded as an image: %v", rel, err), nil, "", true
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	what := fmt.Sprintf("%s (%dx%d px)", rel, w, h)
	var src image.Image = img
	r, hasRegion := args["region"].([]any)
	if hasRegion {
		if len(r) != 4 {
			return "screenshot: `region` is [x, y, width, height] in the picture's pixels, four numbers.", nil, "", true
		}
		ta := toolArgs{"x": r[0], "y": r[1], "w": r[2], "h": r[3]}
		x, _ := ta.num("x")
		y, _ := ta.num("y")
		rw, _ := ta.num("w")
		rh, _ := ta.num("h")
		cut := image.Rect(x, y, x+rw, y+rh).Intersect(image.Rect(0, 0, w, h))
		if cut.Empty() {
			return fmt.Sprintf("screenshot: region %v lies outside %s; the picture is %dx%d.", r, rel, w, h), nil, "", true
		}
		f := 1
		for (f+1)*max(cut.Dx(), cut.Dy()) <= pictureRegionMaxSide {
			f++
		}
		src = scalePicture(img, cut.Add(b.Min), cut.Dx()*f, cut.Dy()*f)
		what = fmt.Sprintf("%s, region x %d-%d, y %d-%d, enlarged %dx", what, cut.Min.X, cut.Max.X, cut.Min.Y, cut.Max.Y, f)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		return "screenshot: " + err.Error(), nil, "", true
	}
	out := buf.Bytes()
	if !hasRegion {
		out = downscalePNG(out, attachMaxSide)
	}
	id, err := storeImage(sess.Cwd, "image/png", out)
	if err != nil {
		return "screenshot: could not be stored: " + err.Error(), nil, "", true
	}
	text := fmt.Sprintf("[Picture %s attached as %s. For a closer look at one part, pass \"region\": [x, y, width, height] in these pixels; it comes back enlarged.]", what, id)
	tcID := a.StartToolCall(ctx, sid, "Picture: "+what, "read", []ToolCallLocation{{Path: rel}})
	a.CompleteToolCall(ctx, sid, tcID, []ToolCallContent{TextContent(id)})
	return text, imageParts(text, "image/png", out), id, false
}
