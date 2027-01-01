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
	"encoding/hex"
	"fmt"
	"image"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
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
			// Uniform DAWG + authored frequency priors for
			// the model code (frequency.go): closed-class
			// words must outrank rare dictionary ties.
			code := ""
			if parts := strings.Split(f.VersionString(), ":"); len(parts) >= 2 {
				code = parts[1]
			}
			dict = applyFrequencyPriors(d, code)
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

func recognizeWords(m *lstm.Model, img image.Image, cropArea, lineBox image.Rectangle, plan decodePlan) ([]Word, float64, []Alternative, []LatticeStep, TensorDiagnostics, error) {
	var chars []lstm.Char
	var hyps []*lstm.Hypothesis
	// Extract + forward once, decode from the probabilities:
	// the posterior lattice (opt-in) is those same rows, so
	// asking for it costs no second forward pass.
	factor := 1
	if !plan.noUpscale {
		factor = upscaleFactor(cropArea.Dy())
	}
	var cropImg image.Image = Crop(img, cropArea)
	if factor > 1 {
		cropImg = upscaleCrop(img, cropArea, factor)
	}
	tensor, err := lstm.ExtractLine(cropImg, m.InputHeight, m.XScale)
	var probs [][]float64
	if err == nil {
		probs, err = m.Forward(tensor)
	}
	if err == nil {
		if plan.beam {
			hyps, err = m.Beam(probs, plan.opts)
			if err == nil && len(hyps) > 0 {
				chars = hyps[0].Chars
			}
		} else {
			var line *lstm.Line
			line, err = m.Greedy(probs)
			if err == nil {
				chars = line.Chars
			}
		}
	}
	if err != nil {
		return nil, 0, nil, nil, tensorDiagnostics(tensor, m), err
	}
	// Timestep -> source x: one timestep is XScale scaled
	// pixels; scaled / tensor.Scale is source pixels.
	xOf := func(t int) int {
		return cropArea.Min.X + int(math.Round(float64(t*m.XScale)/tensor.Scale/float64(factor)))
	}
	var words []Word
	var cur *Word
	flush := func() {
		if cur != nil {
			cur.RawConfidence = cur.Confidence / float64(len(cur.Chars))
			cur.Confidence = CalibrateConfidence(cur.RawConfidence)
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
	var lineScore float64
	var lineAlts []Alternative
	if len(hyps) > 0 {
		lineScore = hyps[0].Score
		for _, h := range hyps[1:] {
			if plan.nAlt > 0 && len(lineAlts) >= plan.nAlt {
				break
			}
			lineAlts = append(lineAlts, Alternative{Text: h.Text, Score: h.Score})
		}
	}
	var lattice []LatticeStep
	if plan.lattice > 0 {
		steps, lerr := m.PosteriorLattice(probs, plan.lattice)
		if lerr == nil {
			lattice = make([]LatticeStep, len(steps))
			for i, st := range steps {
				box := image.Rect(xOf(st.Timestep), lineBox.Min.Y, xOf(st.Timestep+1), lineBox.Max.Y)
				if box.Dx() < 1 {
					box.Max.X = box.Min.X + 1
				}
				arcs := make([]LatticeArc, len(st.Arcs))
				for j, a := range st.Arcs {
					arcs[j] = LatticeArc{Text: a.Text, Probability: a.Probability, Blank: a.Blank, Space: a.Space}
				}
				lattice[i] = LatticeStep{Box: box, Arcs: arcs}
			}
		}
	}
	return words, lineScore, lineAlts, lattice, tensorDiagnostics(tensor, m), nil
}

// tensorDiagnostics summarises a line tensor for
// LineDiagnostics; zero when no tensor was built (the
// line failed before feature extraction).
func tensorDiagnostics(t *lstm.Tensor, m *lstm.Model) TensorDiagnostics {
	if t == nil {
		return TensorDiagnostics{}
	}
	d := TensorDiagnostics{
		SourceWidth: t.SourceWidth, SourceHeight: t.SourceHeight,
		Width: t.Width, Height: t.Height, Scale: t.Scale,
		Black: t.Black, White: t.White, Contrast: t.Contrast,
		Min: 127, Max: -127,
	}
	if m != nil && m.XScale > 0 {
		d.Timesteps = t.Width / m.XScale
	}
	sum, ink := 0.0, 0
	for _, v := range t.Data {
		if int(v) < d.Min {
			d.Min = int(v)
		}
		if int(v) > d.Max {
			d.Max = int(v)
		}
		sum += float64(v)
		if v < 0 {
			ink++
		}
	}
	if len(t.Data) > 0 {
		d.Mean = sum / float64(len(t.Data))
		d.InkFraction = float64(ink) / float64(len(t.Data))
	}
	return d
}

// modelDiagnostics is the ModelDiagnostics for a read.
func (o *OCR) modelDiagnostics(m *lstm.Model, lang string) ModelDiagnostics {
	d := ModelDiagnostics{
		Language: lang, Version: m.Version,
		CharsetSize: len(m.Unichars), InputHeight: m.InputHeight,
		XScale: m.XScale, OutputClasses: m.CodeRange, RTL: m.RTL,
	}
	if o.TrainingData != nil {
		sum := sha256.Sum256(o.TrainingData)
		d.Hash = hex.EncodeToString(sum[:])
	}
	return d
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
	beam      bool
	width     int
	nAlt      int
	lattice   int // Options.Lattice top-k, 0 = none
	noUpscale bool
	opts      lstm.BeamOptions
	summary   string // decoder description for Page.Warnings
	diag      DecoderDiagnostics
}

// decodePlanForBlock is decodePlan with a RegionOptions
// override merged over the page options: charset replaces,
// blacklist unions, lexicon appends, bias adds, dictionary
// replaces, NoDictionary disables. Nil override is the
// page plan unchanged.
func (o *OCR) decodePlan(opts *Options, m *lstm.Model, lang string, override *RegionOptions) decodePlan {
	if override != nil {
		eff := Options{}
		if opts != nil {
			eff = *opts
		}
		if override.Charset != "" {
			eff.Charset = override.Charset
		}
		eff.Blacklist += override.Blacklist
		eff.Lexicon = append(append([]string(nil), eff.Lexicon...), override.Lexicon...)
		if override.Bias != nil {
			if eff.Bias != nil {
				pageBias, blockBias := eff.Bias, override.Bias
				eff.Bias = func(prefix string, next rune) float64 {
					return pageBias(prefix, next) + blockBias(prefix, next)
				}
			} else {
				eff.Bias = override.Bias
			}
		}
		if override.Dictionary != nil {
			eff.Dictionary = override.Dictionary
		}
		if override.NoDictionary {
			eff.Dictionary = BuildDictionary(nil)
			eff.NoAutoDictionary = true
		}
		opts = &eff
	}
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
	nAlt, width, lattice := 0, 0, 0
	if opts != nil {
		charset, blacklist, bias = opts.Charset, opts.Blacklist, opts.Bias
		nAlt, width, lattice = opts.Alternatives, opts.BeamWidth, opts.Lattice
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
	if lattice > 0 {
		hooks = append(hooks, fmt.Sprintf("posterior lattice top-%d", lattice))
	}
	diag := DecoderDiagnostics{
		DictionaryWords: dict.Len(), AutoDictionary: autoUsed,
		Bias: bias != nil, Charset: charset != "", Blacklist: blacklist != "",
		Alternatives: nAlt,
	}
	if opts != nil {
		diag.LexiconWords = len(opts.Lexicon)
	}
	engaging := len(hooks)
	if lattice > 0 {
		engaging-- // lattice is evidence, not a decoder hook
	}
	if width == 0 && engaging == 0 {
		summary := "CTC greedy decode"
		if lattice > 0 {
			summary += fmt.Sprintf(", hooks applied: posterior lattice top-%d", lattice)
		}
		if autoNote != "" {
			summary += "; " + autoNote
		}
		diag.Mode, diag.Summary = "greedy", summary
		return decodePlan{lattice: lattice, noUpscale: opts != nil && opts.NoLowDPIUpscale, summary: summary, diag: diag}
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
	plan := decodePlan{beam: true, width: width, nAlt: nAlt, lattice: lattice, noUpscale: opts != nil && opts.NoLowDPIUpscale}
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
		if !m.RTL && (opts == nil || !opts.NoDictionaryPrefixPruning) {
			// RTL partial words are visual-order suffixes of
			// the logical word; prefix pruning needs a suffix
			// index the dictionary does not have yet, so RTL
			// reads keep completion-only bonus, stated here.
			plan.opts.WordPrefix = dictionaryPrefix(dict)
			hooks = append(hooks, "dictionary prefix pruning")
		}
	}
	if width <= 1 {
		plan.summary = "CTC greedy decode (beam width 1)"
		diag.Mode = "greedy"
	} else {
		plan.summary = fmt.Sprintf("CTC beam decode (width %d)", width)
		diag.Mode = "beam"
	}
	if len(hooks) > 0 {
		plan.summary += ", hooks applied: " + strings.Join(hooks, ", ")
	}
	if autoNote != "" {
		plan.summary += "; " + autoNote
	}
	diag.BeamWidth, diag.Summary = width, plan.summary
	plan.diag = diag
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
		raw := word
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
		return (best-absent)*2 + abbreviationPunctBonus(raw, word)
	}
}

// dictionaryPrefix is the WordPrefix shaping hook: +0.5
// while the partial word is a prefix of some dictionary word
// (case variants tried, leading punctuation ignored), -0.5
// once no dictionary word starts with it, 0 for words
// shaping cannot judge (digits, internal punctuation, empty).
// Interim only — beam removes it at word completion. The
// cache is mutex-guarded: line workers share the plan.
// Magnitude measured on the degraded fixture set: see
// README 0.19.0.
func dictionaryPrefix(dict *Dictionary) func(string) float64 {
	var mu sync.Mutex
	cache := map[string]float64{}
	return func(word string) float64 {
		mu.Lock()
		defer mu.Unlock()
		if v, ok := cache[word]; ok {
			return v
		}
		v := prefixScore(dict, word)
		if len(cache) < 65536 {
			cache[word] = v
		}
		return v
	}
}

func prefixScore(dict *Dictionary, word string) float64 {
	core := strings.TrimLeft(word, ".,;:!?()[]{}\"'«»“”‘’—–-")
	if core == "" {
		return 0
	}
	for _, r := range core {
		if unicode.IsDigit(r) {
			return 0 // numbers are not dictionary prefixes
		}
		if !unicode.IsLetter(r) && r != '\'' && r != '-' {
			return 0 // punctuated already; completion bonus judges
		}
	}
	for _, variant := range []string{core, strings.ToLower(core), upperFirst(core)} {
		if dict.HasPrefix(variant) {
			return 0.5
		}
	}
	return -0.5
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
	start := time.Now()
	tr := newTracer(opts)
	m, err := o.model()
	if err != nil {
		return nil, false, fmt.Errorf("tompouce: supplied TrainingData is not a runnable LSTM model: %w", err)
	}
	lang := o.modelLang(opts, m)
	plan := o.decodePlan(opts, m, lang, nil)
	deskewStart := time.Now()
	deskew := planDeskew(img, area, o.noDeskew(opts))
	workImg, workArea := img, area
	if deskew.applied {
		workImg, workArea = deskew.shear(img)
	}
	deskewDur := time.Since(deskewStart)
	tr.emit(TraceEvent{Kind: "deskew", Stage: StagePreprocess, Message: deskew.warning(), Value: deskew.deg, Duration: deskewDur})
	_, inkDiag := inkMapStats(workImg, workArea)
	recStart := time.Now()
	words, lineScore, lineAlts, lattice, tensorDiag, err := recognizeWords(m, workImg, workArea, workArea, plan)
	recDur := time.Since(recStart)
	if err != nil {
		tr.emit(TraceEvent{Kind: "line-failed", Stage: StageRecognise, Message: err.Error(), Box: area, Duration: recDur})
		return nil, false, err
	}
	evLine := []Line{{Box: workArea, Words: words}}
	fillEvidence(workImg, inkMap(workImg, workArea.Intersect(workImg.Bounds())), workArea.Intersect(workImg.Bounds()), evLine)
	words = evLine[0].Words
	deskew.mapWords(words)
	for i := range lattice {
		lattice[i].Box = deskew.mapBox(lattice[i].Box)
	}
	opts.recogniseDone(1, 1)
	meanConf := 0.0
	for _, w := range words {
		meanConf += w.Confidence
	}
	if len(words) > 0 {
		meanConf /= float64(len(words))
	}
	tr.emit(TraceEvent{Kind: "line-recognised", Stage: StageRecognise, Box: area, Value: meanConf, Count: len(words), Duration: recDur})
	warnings := []string{
		"real LSTM engine, " + plan.summary + ", single line",
	}
	if w := deskew.warning(); w != "" {
		warnings = append(warnings, w)
	}
	line := Line{
		Block: -1, Column: -1,
		Box:          area,
		Baseline:     evLine[0].Baseline,
		Size:         evLine[0].Size,
		CellWidth:    evLine[0].CellWidth,
		Direction:    modelDirection(m),
		Lang:         lang,
		Words:        words,
		Score:        lineScore,
		Alternatives: lineAlts,
		Lattice:      lattice,
	}
	if deskew.known {
		line.Skew, line.SkewKnown = deskew.degAt(float64(area.Min.Y+area.Max.Y)/2), true
	}
	page = &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: lang,
		Warnings: warnings,
		Quality:  qualityFromInk(inkDiag),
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
	if opts.diagnosticsWanted() {
		page.Diagnostics = &Diagnostics{
			Decoder: plan.diag,
			Model:   o.modelDiagnostics(m, lang),
			Ink:     inkDiag,
			Layout:  LayoutDiagnostics{Segments: 1},
			Timings: Timings{Total: time.Since(start), Deskew: deskewDur, Recognise: recDur, Workers: 1, Lines: 1},
			Lines: []LineDiagnostics{{
				Index: 0, Box: area, Band: area, Crop: area,
				Words: len(words), MeanConfidence: meanConf, Tensor: tensorDiag,
			}},
		}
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
// readModelPage wraps readModelPageOnce with the low-DPI
// whole-page upscale retry: a small page (area <= 700x950,
// roughly under 85dpi for a letter page) is also read at 2x
// bilinear upscale, and the better reading wins by mean
// calibrated confidence x dictionary hit rate (margin 2%).
// Measured on the fixture downscaled area-average (with
// line-crop upscale also active): 0.5x F1 0.634 -> 0.952 via
// the retry, 0.4x 0.337 -> 0.667; at 0.33x/0.25x/0.2x the
// selector keeps the as-is read (upscale scored no better;
// a second retry level measured worse at 0.4x, 0.571). Boxes map back to original
// pixels; the winning path is named in Warnings. Skipped
// when RegionHints is set (hints would see upscaled block
// coordinates) or NoLowDPIUpscale; Progress/Trace report the
// as-is read, the retry is silent.
func (o *OCR) readModelPage(img image.Image, opts *Options, area image.Rectangle) (*Page, bool, error) {
	page, ok, err := o.readModelPageOnce(img, opts, area)
	if err != nil || !ok || page == nil {
		return page, ok, err
	}
	if opts != nil && (opts.NoLowDPIUpscale || opts.upscaleRetryDepth >= 1 || opts.RegionHints != nil) {
		return page, ok, err
	}
	if area.Dx() > 700 || area.Dy() > 950 || area.Dx() < 80 || area.Dy() < 80 {
		return page, ok, err
	}
	up := upscaleCrop(img, area, 2)
	opts2 := Options{}
	if opts != nil {
		opts2 = *opts
	}
	opts2.upscaleRetryDepth++
	opts2.Progress, opts2.Yield, opts2.Trace = nil, nil, nil
	upPage, upOK, upErr := o.readModelPage(up, &opts2, up.Bounds())
	if upErr != nil || !upOK || upPage == nil {
		return page, ok, err
	}
	score := func(p *Page) float64 {
		words := p.Words()
		if len(words) == 0 {
			return 0
		}
		conf, hit := 0.0, 0
		dict, _ := o.autoDictionary()
		if opts != nil && opts.Dictionary != nil {
			dict = opts.Dictionary
		}
		for _, w := range words {
			conf += w.Confidence
			if dict != nil {
				core := strings.Trim(w.Text, ".,;:!?()[]{}\"'«»“”‘’—–-")
				if dict.Contains(core) || dict.Contains(strings.ToLower(core)) || dict.Contains(upperFirst(core)) {
					hit++
				}
			}
		}
		mean := conf / float64(len(words))
		if dict == nil || dict.Len() == 0 {
			return mean
		}
		return mean * float64(hit) / float64(len(words))
	}
	if score(upPage) <= score(page)*1.02 {
		return page, ok, err
	}
	scalePageBoxes(upPage, 2, area.Min)
	upPage.Bounds = img.Bounds()
	upPage.DPI = opts.dpi()
	if upPage.Structure != nil {
		upPage.Structure.Bounds = img.Bounds()
		upPage.Structure.DPI = opts.dpi()
	}
	upPage.Warnings = append(upPage.Warnings,
		"low-DPI upscale retry: 2x bilinear whole-page read scored better (mean calibrated confidence x dictionary hit) and won; boxes in original pixels")
	return upPage, true, nil
}

func (o *OCR) readModelPageOnce(img image.Image, opts *Options, area image.Rectangle) (page *Page, ok bool, err error) {
	if o.TrainingData == nil {
		return nil, false, nil
	}
	start := time.Now()
	tr := newTracer(opts)
	m, err := o.model()
	if err != nil {
		return nil, false, fmt.Errorf("tompouce: supplied TrainingData is not a runnable LSTM model: %w", err)
	}
	lang := o.modelLang(opts, m)
	plan := o.decodePlan(opts, m, lang, nil)
	deskewStart := time.Now()
	deskew := planDeskew(img, area, o.noDeskew(opts))
	workImg, workArea := img, area
	if deskew.applied {
		workImg, workArea = deskew.shear(img)
	}
	deskewDur := time.Since(deskewStart)
	tr.emit(TraceEvent{Kind: "deskew", Stage: StagePreprocess, Message: deskew.warning(), Value: deskew.deg, Duration: deskewDur})
	layoutStart := time.Now()
	found, layoutDiag, inkDiag, ink := findLinesFull(workImg, workArea)
	// Structure first, OCR in context: classify blocks/
	// columns/roles/spots, map evidence to original
	// coordinates, then recognise each line with its
	// block's decode plan (page plan unless RegionHints
	// tunes the block).
	st := analyzeStructure(workArea, found, layoutDiag, inkDiag, ink)
	st.Bounds = img.Bounds()
	st.DPI = opts.dpi()
	st.Quality = qualityFromInk(inkDiag)
	if deskew.known {
		st.Skew, st.SkewKnown = deskew.deg, true
	}
	mapStructure(st, deskew)
	linePlans := make([]decodePlan, len(found))
	skipLine := make([]bool, len(found))
	hintedBlocks, skippedBlocks := 0, 0
	for i := range linePlans {
		linePlans[i] = plan
	}
	// Figure-ink segments are not recognised by default:
	// garbage seen as characters is the failure structure
	// exists to prevent. Counted in Warnings below.
	for i := range found {
		if st.Lines[i].Role == LineFigure {
			skipLine[i] = true
		}
	}
	if opts != nil && opts.RegionHints != nil {
		for _, block := range st.Blocks {
			ro := opts.RegionHints(block)
			if ro == nil {
				continue
			}
			if block.Role == BlockFigure && !ro.Skip {
				for _, li := range block.LineIndexes {
					skipLine[li] = false
				}
			}
			hintedBlocks++
			if ro.Skip {
				skippedBlocks++
			}
			bp := o.decodePlan(opts, m, lang, ro)
			for _, li := range block.LineIndexes {
				linePlans[li] = bp
				if ro.Skip {
					skipLine[li] = true
				}
			}
		}
	}
	layoutDur := time.Since(layoutStart)
	tr.emit(TraceEvent{Kind: "layout", Stage: StageLayout, Message: "line segments found (work-image coordinates under deskew)", Count: len(found), Duration: layoutDur})
	for _, rj := range layoutDiag.Rejected {
		tr.emit(TraceEvent{Kind: "band-rejected", Stage: StageLayout, Message: rj.Reason, Box: rj.Box, Count: rj.Pixels})
	}
	lines := make([]Line, len(found))
	lineDiags := make([]LineDiagnostics, len(found))
	lineErrs := make([]error, len(found))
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
	for i := range linePlans {
		if linePlans[i].opts.Bias != nil {
			workers = 1
		}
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
	recStart := time.Now()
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
				lineStart := time.Now()
				var words []Word
				var lineScore float64
				var lineAlts []Alternative
				var lattice []LatticeStep
				var tensorDiag TensorDiagnostics
				var err error
				if skipLine[i] {
					tr.emit(TraceEvent{Kind: "region-skipped", Stage: StageRecognise, Message: "block skipped by RegionHints", Box: fl.Box})
				} else {
					words, lineScore, lineAlts, lattice, tensorDiag, err = recognizeWords(m, workImg, crop, fl.Box, linePlans[i])
				}
				if err != nil {
					words = nil
					lineErrs[i] = err
					tr.emit(TraceEvent{Kind: "line-failed", Stage: StageRecognise, Message: err.Error(), Box: fl.Box, Duration: time.Since(lineStart)})
				} else {
					meanConf := 0.0
					for _, wd := range words {
						meanConf += wd.Confidence
					}
					if len(words) > 0 {
						meanConf /= float64(len(words))
					}
					tr.emit(TraceEvent{Kind: "line-recognised", Stage: StageRecognise, Box: fl.Box, Value: meanConf, Count: len(words), Duration: time.Since(lineStart)})
				}
				lines[i] = Line{
					Box:          fl.Box,
					Direction:    modelDirection(m),
					Lang:         lang,
					Words:        words,
					Score:        lineScore,
					Alternatives: lineAlts,
					Lattice:      lattice,
					Size:         st.Lines[i].Size,
					Role:         st.Lines[i].Role,
					Block:        st.Lines[i].Block,
					Column:       st.Lines[i].Column,
				}
				lineDiags[i] = LineDiagnostics{
					Index: i, Box: fl.Box, Band: fl.Band, Crop: crop,
					GapBefore: fl.GapBefore, Words: len(words),
					Tensor: tensorDiag, Failed: err != nil,
				}
				if err != nil {
					lineDiags[i].Error = err.Error()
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
	recDur := time.Since(recStart)
	// Typographic evidence in work coordinates, before
	// boxes map back: style/ink/rise/baseline/cell width.
	fillEvidence(workImg, ink, workArea.Intersect(workImg.Bounds()), lines)
	// Map evidence back to original page coordinates and
	// stamp per-line local skew.
	for i := range lines {
		deskew.mapWords(lines[i].Words)
		for j := range lines[i].Lattice {
			lines[i].Lattice[j].Box = deskew.mapBox(lines[i].Lattice[j].Box)
		}
		lines[i].Box = deskew.mapBox(lines[i].Box)
		found[i].Box = deskew.mapBox(found[i].Box)
		found[i].Band = deskew.mapBox(found[i].Band)
		lineDiags[i].Box = lines[i].Box
		lineDiags[i].Band = found[i].Band
		lineDiags[i].Crop = deskew.mapBox(lineDiags[i].Crop)
		if len(lines[i].Words) > 0 {
			conf := 0.0
			for _, wd := range lines[i].Words {
				conf += wd.Confidence
			}
			lineDiags[i].MeanConfidence = conf / float64(len(lines[i].Words))
		}
		if deskew.known {
			cy := float64(lines[i].Box.Min.Y+lines[i].Box.Max.Y) / 2
			lines[i].Skew, lines[i].SkewKnown = deskew.degAt(cy), true
		}
	}
	for i := range layoutDiag.Bands {
		layoutDiag.Bands[i].Box = deskew.mapBox(layoutDiag.Bands[i].Box)
	}
	for i := range layoutDiag.Rejected {
		layoutDiag.Rejected[i].Box = deskew.mapBox(layoutDiag.Rejected[i].Box)
	}
	for i := range inkDiag.Spots {
		inkDiag.Spots[i].Box = deskew.mapBox(inkDiag.Spots[i].Box)
	}
	// Junk-line suppression: dirt segments that survived
	// layout recognise as a punctuation fragment or two at
	// low confidence. A line with at most two letters and
	// mean word confidence under 0.5 is suppressed and
	// counted in Warnings, never silently; scene numbers
	// and short real lines read at high confidence and
	// stay. Empty recognitions (no words, no error) go too.
	suppressed, skippedLines, leaderTokens := 0, 0, 0
	var keptIdx []int
	{
		var kf []layoutLine
		var kl []Line
		for i, ln := range lines {
			if skipLine[i] {
				skippedLines++
				lineDiags[i].Suppressed = true
				continue
			}
			// Dot-leader tokens (contents pages: title ....
			// page) are furniture ink, not words: drop
			// leader-only tokens, keep title and number.
			// Counted in Warnings, never silent.
			{
				kept := ln.Words[:0]
				for _, w := range ln.Words {
					if isLeaderToken(w.Text) {
						leaderTokens++
						continue
					}
					kept = append(kept, w)
				}
				ln.Words = kept
				lines[i] = ln
			}
			alpha, conf := 0, 0.0
			for _, w := range ln.Words {
				// Raw: the 0.5 junk threshold was measured
				// on raw mean peak softmax, pre-calibration.
				if w.RawConfidence > 0 {
					conf += w.RawConfidence
				} else {
					conf += w.Confidence
				}
				for _, r := range w.Text {
					if unicode.IsLetter(r) {
						alpha++
					}
				}
			}
			if len(ln.Words) == 0 || (alpha <= 2 && conf/float64(len(ln.Words)) < 0.5) {
				suppressed++
				lineDiags[i].Suppressed = true
				tr.emit(TraceEvent{Kind: "junk-suppressed", Stage: StageRecognise, Box: ln.Box, Count: len(ln.Words)})
				continue
			}
			kf = append(kf, found[i])
			kl = append(kl, ln)
			keptIdx = append(keptIdx, i)
		}
		found, lines = kf, kl
	}
	layoutDiag.Suppressed = suppressed
	warnings := []string{
		"real LSTM engine, " + plan.summary + "; structure-first layout: layout is ink-projection line finding with column split, then block/column/role/spot-ink classification in Page.Structure (formula regions not detected)",
	}
	warnings = append(warnings, st.Warnings...)
	if hintedBlocks > 0 {
		warnings = append(warnings, fmt.Sprintf("RegionHints tuned %d block(s), %d skipped", hintedBlocks, skippedBlocks))
	}
	if skippedLines > 0 {
		warnings = append(warnings, fmt.Sprintf("%d line(s) in skipped blocks not recognised (RegionHints Skip)", skippedLines))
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
	if leaderTokens > 0 {
		warnings = append(warnings, fmt.Sprintf("%d dot-leader token(s) suppressed (contents furniture, not words)", leaderTokens))
	}
	if failed > 0 {
		warnings = append(warnings, fmt.Sprintf("%d line segment(s) could not be recognised and carry no words", failed))
	}
	page = &Page{
		Bounds:    img.Bounds(),
		DPI:       opts.dpi(),
		Language:  lang,
		Warnings:  warnings,
		Quality:   qualityFromInk(inkDiag),
		Regions:   regionsFromStructure(keptIdx, found, lines, lang, st),
		Structure: st,
		Graphics:  st.Graphics,
	}
	if deskew.known {
		page.Skew, page.SkewKnown = deskew.deg, true
	}
	if opts.diagnosticsWanted() {
		diag := &Diagnostics{
			Decoder: plan.diag,
			Model:   o.modelDiagnostics(m, lang),
			Ink:     inkDiag,
			Layout:  layoutDiag,
			Timings: Timings{
				Total: time.Since(start), Deskew: deskewDur,
				Layout: layoutDur, Recognise: recDur,
				Workers: workers, Lines: len(lineDiags),
			},
			Lines: lineDiags,
		}
		for i, err := range lineErrs {
			if err != nil {
				diag.Failed = append(diag.Failed, LineFailure{Box: lineDiags[i].Box, Err: err})
			}
		}
		page.Diagnostics = diag
	}
	return page, true, nil
}

// noDeskew is the effective deskew opt-out: reader or
// per-read, either opts out.
func (o *OCR) noDeskew(opts *Options) bool {
	return o.NoDeskew || (opts != nil && opts.NoDeskew)
}

// abbreviationPunctBonus breaks the INT./INT, tie the
// dictionary cannot: edge punctuation is trimmed before
// lookup, so both earn the same bonus and the model coin-
// flips (dirty scan measured INT. 16 vs INT, 15). An
// all-caps word ending in a period is an abbreviation
// (INT., EXT., MR., DR.); ending in a comma it almost
// never is. Small nats: image evidence still wins.
func abbreviationPunctBonus(raw, trimmed string) float64 {
	if len(trimmed) < 2 {
		return 0
	}
	for _, r := range trimmed {
		if r < 'A' || r > 'Z' {
			return 0
		}
	}
	switch {
	case strings.HasSuffix(raw, "."):
		return 0.75
	case strings.HasSuffix(raw, ","):
		return -0.75
	}
	return 0
}

// isLeaderToken reports a dot-leader token: at least three
// leader glyphs (dots, middle dots, underscores, dashes in
// leader runs) and nothing else. A single ellipsis or a
// dash in dialogue is punctuation and stays; a run is
// contents-page furniture.
func isLeaderToken(s string) bool {
	n := 0
	for _, r := range s {
		switch r {
		case '.', '·', '…', '_', '-', '—', '–':
			n++
		default:
			return false
		}
	}
	return n >= 3
}
