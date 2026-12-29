package tompouce

// The real-engine read path: a supplied LSTM traineddata model
// reads lines through feature extraction, the forward pass and
// CTC decoding (internal/lstm): prefix beam search with the
// model's own system-DAWG dictionary by default
// (auto-dictionary, cached per model; NoAutoDictionary opts
// out to greedy), alternatives and scoring hooks (Bias,
// Dictionary/Lexicon, Charset, Blacklist) composing in the
// same beam — see decodePlan.
// One line when the caller crops one (Options.Region, or a
// line-shaped whole image); a full page goes through layout
// (layout.go) — found line segments, columns split, each
// recognised in page coordinates. No model, no change: the
// nonsense baseline.

import (
	"crypto/sha256"
	"fmt"
	"image"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/LaPingvino/tompouce/internal/lstm"
	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// lineShaped is the single-line heuristic for a whole-image or
// region read with a model: short and wide. Anything taller is
// a page (or page region) and goes through layout instead.
func lineShaped(area image.Rectangle) bool {
	return area.Dy() <= 128 && area.Dx() >= 2*area.Dy()
}

// model returns the parsed LSTM model for TrainingData,
// cached by content hash. Caller holds o.mu.
func (o *OCR) model() (*lstm.Model, error) {
	sum := sha256.Sum256(o.TrainingData)
	if o.cachedModel != nil && o.cachedHash == sum {
		return o.cachedModel, nil
	}
	m, err := lstm.LoadModel(o.TrainingData)
	if err != nil {
		return nil, err
	}
	o.cachedModel, o.cachedHash = m, sum
	return m, nil
}

// autoDictionary is the model's own system-DAWG dictionary,
// extracted once per model per reader and cached by content
// hash (the walk is the expensive part; eng is 338,080
// words). A model with no system DAWG gives nil, no note —
// greedy is then simply the decode. A DAWG that is present
// but unreadable gives nil plus a note for Page.Warnings:
// the dictionary is an optimisation over a runnable model,
// never a reason to fail the read. Caller holds o.mu.
func (o *OCR) autoDictionary() (*Dictionary, string) {
	if o.TrainingData == nil {
		return nil, ""
	}
	sum := sha256.Sum256(o.TrainingData)
	if o.cachedDictTried && o.cachedDictHash == sum {
		return o.cachedDict, o.cachedDictNote
	}
	var dict *Dictionary
	note := ""
	if f, err := traineddata.Parse(o.TrainingData); err == nil &&
		(f.Has(traineddata.LSTMSystemDawg) || f.Has(traineddata.SystemDawg)) {
		if d, err := ModelDictionary(o.TrainingData); err == nil && d.Len() > 0 {
			dict = d
		} else if err != nil {
			note = "model dictionary present but unreadable, decoding without it: " + err.Error()
		}
	}
	o.cachedDict, o.cachedDictHash = dict, sum
	o.cachedDictTried, o.cachedDictNote = true, note
	return dict, note
}

func (o *OCR) modelLang(opts *Options, m *lstm.Model) string {
	if opts != nil && len(opts.Languages) > 0 && !strings.EqualFold(opts.Languages[0], "auto") {
		return opts.Languages[0]
	}
	if o.Language != "" && !strings.EqualFold(o.Language, "auto") {
		return o.Language
	}
	if parts := strings.Split(m.Version, ":"); len(parts) >= 2 {
		return parts[1] // traineddata code, e.g. "eng"
	}
	return ""
}

// recognizeWords recognises cropArea as one text line and
// returns its words, x mapped from timesteps into page
// coordinates, y taken from lineBox (the ink box; cropArea
// may be padded wider than the ink).
// modelDirection: RTL is detected from the model charset
// (lstm.Model.RTL), not the caller's language tag — the model
// decides emission order. Words/chars arrive in logical order
// from decode; their boxes stay true to the image.
func modelDirection(m *lstm.Model) Direction {
	if m.RTL {
		return DirectionRTL
	}
	return DirectionLTR
}

func recognizeWords(m *lstm.Model, img image.Image, cropArea, lineBox image.Rectangle, plan decodePlan) ([]Word, error) {
	var chars []lstm.Char
	var hyps []*lstm.Hypothesis
	var tensor *lstm.Tensor
	var err error
	if plan.beam {
		hyps, tensor, err = m.BeamLine(Crop(img, cropArea), plan.opts)
		if err == nil && len(hyps) > 0 {
			chars = hyps[0].Chars
		}
	} else {
		var line *lstm.Line
		line, tensor, err = m.RecognizeLine(Crop(img, cropArea))
		if err == nil {
			chars = line.Chars
		}
	}
	if err != nil {
		return nil, err
	}
	// Timestep -> source x: one timestep is XScale scaled
	// pixels; scaled / tensor.Scale is source pixels.
	xOf := func(t int) int {
		return cropArea.Min.X + int(math.Round(float64(t*m.XScale)/tensor.Scale))
	}
	var words []Word
	var cur *Word
	flush := func() {
		if cur != nil {
			cur.Confidence /= float64(len(cur.Chars))
			words = append(words, *cur)
			cur = nil
		}
	}
	for _, c := range chars {
		if cur != nil && (c.SpaceBefore || c.GapBefore >= lstm.SpaceGap) {
			flush()
		}
		box := image.Rect(xOf(c.Start), lineBox.Min.Y, xOf(c.End), lineBox.Max.Y)
		if box.Dx() < 1 {
			box.Max.X = box.Min.X + 1
		}
		if cur == nil {
			cur = &Word{Box: box}
		} else {
			cur.Box = cur.Box.Union(box)
		}
		cur.Text += c.Text
		cur.Confidence += c.Confidence
		cur.Chars = append(cur.Chars, Char{
			Text: c.Text, Box: box, Confidence: c.Confidence,
			// Char alternatives nil: beam alternatives are
			// per word (below), not per char.
		})
	}
	flush()
	if alts := wordAlternatives(hyps, plan.nAlt, len(words)); alts != nil {
		for i := range words {
			words[i].Alternatives = alts[i]
		}
	}
	return words, nil
}

// decodePlan is how one read decodes: CTC beam search with
// the model's own dictionary by default (auto-dictionary,
// extracted once and cached; a supplied Dictionary overrides
// it, NoAutoDictionary or an explicitly empty Dictionary
// opts out), greedy when no dictionary is in effect and no
// other hook asks for beam. Beam also engages when the
// caller asks for alternatives, sets a beam width above 1,
// or supplies any hook (Bias, Dictionary/Lexicon, Charset,
// Blacklist) — hooks are never silently ignored by the model
// engine, and Page.Warnings names what was applied,
// auto-dictionary included. BeamWidth 1 with hooks is
// constrained greedy: hooks as per-step argmax adjustments.
// Width otherwise derives from Alternatives:
// max(16, 2*(Alternatives+1)), capped at 64, so top-n word
// alternatives have beam mass to come from.
type decodePlan struct {
	beam    bool
	width   int
	nAlt    int
	opts    lstm.BeamOptions
	summary string // decoder description for Page.Warnings
}

func (o *OCR) decodePlan(opts *Options, m *lstm.Model, lang string) decodePlan {
	// Extract the auto-dictionary only when it could be the
	// base: no supplied dictionary (reader or per-read) and
	// no opt-out. Override and opt-out reads never pay the
	// DAWG walk.
	var auto *Dictionary
	autoNote := ""
	supplied := o.Dictionary != nil || (opts != nil && opts.Dictionary != nil)
	optedOut := o.NoAutoDictionary || (opts != nil && opts.NoAutoDictionary)
	if !supplied && !optedOut {
		auto, autoNote = o.autoDictionary()
	}
	dict, autoUsed := o.dictionaryForAuto(opts, auto)
	var charset, blacklist string
	var bias Bias
	nAlt, width := 0, 0
	if opts != nil {
		charset, blacklist, bias = opts.Charset, opts.Blacklist, opts.Bias
		nAlt, width = opts.Alternatives, opts.BeamWidth
	}
	var hooks []string
	if autoUsed && auto.Len() > 0 {
		hooks = append(hooks, fmt.Sprintf("auto-dictionary (%d words from model dawg)", auto.Len()))
	} else if dict.Len() > 0 && (opts == nil || len(opts.Lexicon) == 0) {
		hooks = append(hooks, fmt.Sprintf("dictionary (%d words)", dict.Len()))
	}
	if opts != nil && len(opts.Lexicon) > 0 {
		hooks = append(hooks, fmt.Sprintf("lexicon (%d words)", len(opts.Lexicon)))
		if !autoUsed && dict.Len() > len(opts.Lexicon) {
			hooks = append(hooks, fmt.Sprintf("dictionary (%d words)", dict.Len()))
		}
	}
	if bias != nil {
		hooks = append(hooks, "bias")
	}
	if charset != "" {
		hooks = append(hooks, "charset")
	}
	if blacklist != "" {
		hooks = append(hooks, "blacklist")
	}
	if nAlt > 0 {
		hooks = append(hooks, fmt.Sprintf("alternatives top-%d", nAlt))
	}
	if width == 0 && len(hooks) == 0 {
		summary := "CTC greedy decode"
		if autoNote != "" {
			summary += "; " + autoNote
		}
		return decodePlan{summary: summary}
	}
	if width == 0 {
		width = 2 * (nAlt + 1)
		if width < 16 {
			width = 16
		}
		if width > 64 {
			width = 64
		}
	}
	plan := decodePlan{beam: true, width: width, nAlt: nAlt}
	plan.opts.Width = width
	if charset != "" || blacklist != "" {
		allow := make(map[rune]bool, len(charset))
		for _, r := range charset {
			allow[r] = true
		}
		deny := make(map[rune]bool, len(blacklist))
		for _, r := range blacklist {
			deny[r] = true
		}
		plan.opts.Allowed = func(text string) bool {
			for _, r := range text {
				if deny[r] || (charset != "" && !allow[r]) {
					return false
				}
			}
			return true
		}
	}
	if bias != nil {
		plan.opts.Bias = bias
	}
	if dict.Len() > 0 {
		plan.opts.WordBonus = dictionaryBonus(dict, opts, lang, m.RTL)
	}
	if width <= 1 {
		plan.summary = "CTC greedy decode (beam width 1)"
	} else {
		plan.summary = fmt.Sprintf("CTC beam decode (width %d)", width)
	}
	if len(hooks) > 0 {
		plan.summary += ", hooks applied: " + strings.Join(hooks, ", ")
	}
	if autoNote != "" {
		plan.summary += "; " + autoNote
	}
	return plan
}

// dictionaryBonus is the WordBonus hook for a dictionary:
// BonusIn for one language, WeightedBonus (priors halving
// down the preference order) for several, plain Bonus when
// no language is known. The decoded word is tried as-is,
// lower-cased and capitalised, edge punctuation stripped —
// dictionaries list headwords, lines carry "Domo." — and the
// best variant's bonus counts. A word absent in every variant
// earns the dictionary's absent penalty, so names stay
// readable on strong image evidence. RTL models complete
// words in visual order; the word converts to logical order
// (lstm.LogicalWord) before lookup.
func dictionaryBonus(dict *Dictionary, opts *Options, lang string, rtl bool) func(string) float64 {
	var langs []string
	if opts != nil {
		for _, l := range opts.Languages {
			if !strings.EqualFold(l, "auto") {
				langs = append(langs, l)
			}
		}
	}
	if len(langs) == 0 && lang != "" {
		langs = []string{lang}
	}
	bonus := dict.Bonus
	switch {
	case len(langs) == 1:
		l := langs[0]
		bonus = func(word string) float64 { return dict.BonusIn(word, l) }
	case len(langs) > 1:
		priors := make(map[string]float64, len(langs))
		p := 1.0
		for _, l := range langs {
			priors[l] = p
			p /= 2
		}
		bonus = func(word string) float64 { return dict.WeightedBonus(word, priors) }
	}
	absent := bonus("\u0000")
	return func(word string) float64 {
		if rtl {
			word = lstm.LogicalWord(word)
		}
		word = strings.Trim(word, ".,;:!?()[]{}\"'«»“”‘’—–-")
		if word == "" {
			return 0
		}
		best := bonus(word)
		if lower := strings.ToLower(word); lower != word {
			best = math.Max(best, bonus(lower))
		}
		if upper := upperFirst(word); upper != word {
			best = math.Max(best, bonus(upper))
		}
		// Decode bonus is relative to an absent word, scaled
		// x2: a uniform model dictionary gives present 0 /
		// absent -1 nat, and scaling that raw bonus makes the
		// absent penalty an anti-word bias that merges words
		// (measured 2026-12-29 dirty scan + beam test).
		// Absent-relative: dictionary words earn positive,
		// absent words earn 0 and stay readable, word count
		// is not taxed. 18pp real scan dict-hit 0.788 ->
		// 0.818, junk lines 128 -> 116.
		return (best - absent) * 2
	}
}

func upperFirst(s string) string {
	r, size := utf8.DecodeRuneInString(s)
	if r == utf8.RuneError {
		return s
	}
	return string(unicode.ToUpper(r)) + s[size:]
}

// wordAlternatives derives per-word top-n alternatives from
// the beam: for each word position in the best hypothesis,
// the score mass (exp of score, normalised over the beam) of
// same-word-count hypotheses reading a different word there.
// Score is log mass, Confidence the mass; best first, ties
// by text. Nil when alternatives were not requested or the
// best hypothesis's word count disagrees with its char
// grouping (gap-split words the text does not show).
func wordAlternatives(hyps []*lstm.Hypothesis, nAlt, nWords int) [][]Alternative {
	if nAlt <= 0 || len(hyps) == 0 {
		return nil
	}
	best := hyps[0].Words()
	if len(best) != nWords {
		return nil
	}
	total := 0.0
	for _, h := range hyps {
		total += math.Exp(h.Score - hyps[0].Score)
	}
	out := make([][]Alternative, nWords)
	for i := range out {
		mass := map[string]float64{}
		for _, h := range hyps {
			words := h.Words()
			if len(words) != nWords || words[i] == best[i] {
				continue
			}
			mass[words[i]] += math.Exp(h.Score-hyps[0].Score) / total
		}
		alts := []Alternative{}
		for text, ms := range mass {
			alts = append(alts, Alternative{Text: text, Score: math.Log(ms), Confidence: ms})
		}
		sort.Slice(alts, func(a, b int) bool {
			if alts[a].Score != alts[b].Score {
				return alts[a].Score > alts[b].Score
			}
			return alts[a].Text < alts[b].Text
		})
		if len(alts) > nAlt {
			alts = alts[:nAlt]
		}
		out[i] = alts
	}
	return out
}

// readModelLine recognises area as one text line with the
// supplied model. ok=false means no model was supplied and the
// caller should fall through to the baseline; a supplied but
// unusable model is an error, per the best-effort contract
// (unknown language is fine, a bad explicit model is not).
func (o *OCR) readModelLine(img image.Image, opts *Options, area image.Rectangle) (page *Page, ok bool, err error) {
	if o.TrainingData == nil {
		return nil, false, nil
	}
	m, err := o.model()
	if err != nil {
		return nil, false, fmt.Errorf("tompouce: supplied TrainingData is not a runnable LSTM model: %w", err)
	}
	lang := o.modelLang(opts, m)
	plan := o.decodePlan(opts, m, lang)
	deskew := planDeskew(img, area, o.noDeskew(opts))
	workImg, workArea := img, area
	if deskew.applied {
		workImg, workArea = deskew.shear(img)
	}
	words, err := recognizeWords(m, workImg, workArea, workArea, plan)
	if err != nil {
		return nil, false, err
	}
	deskew.mapWords(words)
	opts.recogniseDone(1, 1)
	warnings := []string{
		"real LSTM engine, " + plan.summary + ", single line",
	}
	if w := deskew.warning(); w != "" {
		warnings = append(warnings, w)
	}
	line := Line{
		Box:       area,
		Direction: modelDirection(m),
		Lang:      lang,
		Words:     words,
	}
	if deskew.known {
		line.Skew, line.SkewKnown = deskew.degAt(float64(area.Min.Y+area.Max.Y)/2), true
	}
	page = &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: lang,
		Warnings: warnings,
		Regions: []Region{{
			Kind:  RegionText,
			Box:   area,
			Order: 0,
			Lines: []Line{line},
		}},
	}
	if deskew.known {
		page.Skew, page.SkewKnown = deskew.deg, true
	}
	return page, true, nil
}

// readModelPage is the full-page path: layout finds line
// segments in area (columns split at wide gaps), each segment
// is recognised with padding for ascender/descender room, and
// lines group into regions at paragraph gaps. ok=false means
// no model supplied; a bad explicit model errors. A segment
// the engine cannot run (too narrow to scale) keeps its line
// with no words and a warning count, never a silent drop.
func (o *OCR) readModelPage(img image.Image, opts *Options, area image.Rectangle) (page *Page, ok bool, err error) {
	if o.TrainingData == nil {
		return nil, false, nil
	}
	m, err := o.model()
	if err != nil {
		return nil, false, fmt.Errorf("tompouce: supplied TrainingData is not a runnable LSTM model: %w", err)
	}
	lang := o.modelLang(opts, m)
	plan := o.decodePlan(opts, m, lang)
	deskew := planDeskew(img, area, o.noDeskew(opts))
	workImg, workArea := img, area
	if deskew.applied {
		workImg, workArea = deskew.shear(img)
	}
	found := findLines(workImg, workArea)
	lines := make([]Line, len(found))
	failed := 0
	// Line segments are independent and the model is read-only
	// after load (weights dequantized in LoadModel), so
	// recognise them in parallel; results land by index, so
	// reading order and output are deterministic regardless of
	// scheduling. A caller Bias func is the one hook whose
	// thread-safety we cannot know, so a read with Bias stays
	// serial rather than silently changing its contract; the
	// dictionary/charset hooks are read-only closures.
	workers := min(runtime.GOMAXPROCS(0), len(found))
	if plan.opts.Bias != nil {
		workers = 1
	}
	if workers < 1 {
		workers = 1
	}
	jobs := make(chan int)
	// Completions come back on a channel buffered for every
	// line, and Progress/Yield fire here on the caller's
	// goroutine as each segment completes: callbacks are
	// never concurrent, linesDone is strictly increasing,
	// and a Yield that blocks (browser sleep) stalls only
	// the reporting, never a worker — workers deposit their
	// completion and move on, so nothing leaks.
	done := make(chan bool, len(found)) // per line: failed?
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				fl := found[i]
				h := fl.Band.Dy()
				padX, padY := max(2, h/3), max(4, 4*h/7)
				crop := image.Rect(fl.Box.Min.X-padX, fl.Box.Min.Y-padY,
					fl.Box.Max.X+padX, fl.Box.Max.Y+padY).Intersect(workArea)
				words, err := recognizeWords(m, workImg, crop, fl.Box, plan)
				if err != nil {
					words = nil
				}
				lines[i] = Line{
					Box:       fl.Box,
					Direction: modelDirection(m),
					Lang:      lang,
					Words:     words,
				}
				done <- err != nil
			}
		}()
	}
	// Feed from a goroutine so this goroutine is free to
	// receive completions (and yield) as lines land, rather
	// than after the last job is dispatched. The feeder
	// always exits: workers keep taking jobs regardless of
	// how long a Yield blocks.
	go func() {
		for i := range found {
			jobs <- i
		}
		close(jobs)
	}()
	if len(found) == 0 {
		opts.recogniseDone(0, 0)
	}
	for n := 1; n <= len(found); n++ {
		if <-done {
			failed++
		}
		opts.recogniseDone(n, len(found))
	}
	wg.Wait()
	// Map evidence back to original page coordinates and
	// stamp per-line local skew.
	for i := range lines {
		deskew.mapWords(lines[i].Words)
		lines[i].Box = deskew.mapBox(lines[i].Box)
		found[i].Box = deskew.mapBox(found[i].Box)
		found[i].Band = deskew.mapBox(found[i].Band)
		if deskew.known {
			cy := float64(lines[i].Box.Min.Y+lines[i].Box.Max.Y) / 2
			lines[i].Skew, lines[i].SkewKnown = deskew.degAt(cy), true
		}
	}
	// Junk-line suppression: dirt segments that survived
	// layout recognise as a punctuation fragment or two at
	// low confidence. A line with at most two letters and
	// mean word confidence under 0.5 is suppressed and
	// counted in Warnings, never silently; scene numbers
	// and short real lines read at high confidence and
	// stay. Empty recognitions (no words, no error) go too.
	suppressed := 0
	{
		var kf []layoutLine
		var kl []Line
		for i, ln := range lines {
			alpha, conf := 0, 0.0
			for _, w := range ln.Words {
				conf += w.Confidence
				for _, r := range w.Text {
					if unicode.IsLetter(r) {
						alpha++
					}
				}
			}
			if len(ln.Words) == 0 || (alpha <= 2 && conf/float64(len(ln.Words)) < 0.5) {
				suppressed++
				continue
			}
			kf = append(kf, found[i])
			kl = append(kl, ln)
		}
		found, lines = kf, kl
	}
	warnings := []string{
		"real LSTM engine, " + plan.summary + "; layout is ink-projection line finding with column split at wide gaps (adaptive ink threshold, projection-variance deskew, tables/graphics not classified)",
	}
	if w := deskew.warning(); w != "" {
		warnings = append(warnings, w)
	}
	if len(found) == 0 {
		warnings = append(warnings, "no ink lines found in the read area: blank page, or ink too faint for the layout threshold")
	}
	if suppressed > 0 {
		warnings = append(warnings, fmt.Sprintf("%d junk line(s) suppressed (empty, or <=2 letters at mean confidence <0.5)", suppressed))
	}
	if failed > 0 {
		warnings = append(warnings, fmt.Sprintf("%d line segment(s) could not be recognised and carry no words", failed))
	}
	page = &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: lang,
		Warnings: warnings,
		Regions:  groupRegions(found, lines, lang),
	}
	if deskew.known {
		page.Skew, page.SkewKnown = deskew.deg, true
	}
	return page, true, nil
}

// noDeskew is the effective deskew opt-out: reader or
// per-read, either opts out.
func (o *OCR) noDeskew(opts *Options) bool {
	return o.NoDeskew || (opts != nil && opts.NoDeskew)
}
