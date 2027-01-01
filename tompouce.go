package tompouce

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"image"
	"image/color"
	"strings"
	"sync"
	"time"

	"github.com/LaPingvino/tompouce/internal/lstm"
)

// Version identifies this engine build. Bump it whenever output for
// the same input and model can change: OCR caches should key on
// Info.Name + Info.Version + Info.Language (+ Info.ModelHash), the
// way Accolade keys its cache on engine, version and language.
const Version = "0.24.0-frequency"

// Sentinel errors. Only errors actually returned live here; model
// parsing failures will add their own when traineddata parsing lands.
var (
	// ErrNoImage is returned for a nil or empty image.
	ErrNoImage = errors.New("tompouce: no image")
	// ErrInvalidOptions is returned for options that cannot mean
	// anything (an unknown SegmentMode, an empty language name).
	ErrInvalidOptions = errors.New("tompouce: invalid options")
	// ErrUnknownVariable is returned for an Options.Variables key
	// this engine does not know. Variables are exact configuration,
	// so silently ignoring one would silently change semantics;
	// hint-like options (Bias, Lexicon, Alternatives) degrade
	// gracefully instead. The nonsense baseline knows no variables,
	// so it rejects them all.
	ErrUnknownVariable = errors.New("tompouce: unknown variable")
)

// OCR is a tompouce reader. Its border mirrors Lexington's ocrwasm
// exactly — same fields, same methods — so it can swap in where
// ocrwasm sits today; Read and friends are the native surface past
// that border. One OCR is safe for concurrent use: calls serialise
// on a mutex (the baseline reads one image at a time, like
// ocrwasm), and Close is idempotent with reopen-on-use.
//
// The engine behind it reads for real when given a model:
// single lines directly, full pages through layout. Without a
// model it is the honest nonsense baseline. Tracing slices
// replace the insides without changing this surface.
type OCR struct {
	// Language is the model's language as a BCP 47 tag ("en",
	// "pt-BR", "eo"); ModelCode resolves it to a traineddata
	// code. Tesseract codes ("eng") are also accepted.
	// "" and "auto" (canonical: "auto") mean language-agnostic
	// best-effort: detect, choose the closest model (script
	// model as fallback), read. Unknown language is never an
	// error by itself.
	Language string
	// TrainingData is the model's .traineddata. Nil will mean the
	// built-in English model once one is embedded. When set and
	// parseable as an LSTM model, Read runs it: on a single line
	// for a line-shaped area, over layout-found line segments
	// (columns split) for a page. Decoding is beam search with
	// the model's own system-DAWG dictionary by default (see
	// NoAutoDictionary); greedy when no dictionary is in effect
	// and no other hook asks for beam.
	TrainingData []byte
	// RetryTrainingData is a second, usually stronger model
	// (tessdata_best beside tessdata_fast) for the retry
	// read: when a model read's mean calibrated confidence
	// falls below Options.RetryBelow (default 0.85), the page
	// is re-read with this model and the better reading wins
	// by mean calibrated confidence x dictionary hit rate.
	// Nil disables. Options.RetryTrainingData overrides.
	RetryTrainingData []byte
	// Fallbacks is manual fallback configuration: BCP 47 tag
	// (lower-case) to the plan to use for a language with no
	// model of its own, overriding the built-in table and
	// heuristics (FallbackFor). For a house orthography, a local
	// language, a model the caller trained. Options.Fallbacks
	// overrides this per read.
	Fallbacks map[string]Fallback
	// Profile is a reference-sheet profile (Learn) to read with:
	// few-shot template matching for a script with no model.
	// When set, Read uses it instead of the nonsense baseline;
	// Options.Profile overrides it per read.
	Profile *Profile
	// Dictionary is the reader's word list for decode bias:
	// extracted from a model (ModelDictionary), parsed from a
	// word list (ParseWordList), or built in code. For a
	// language with no traineddata it is, with a script model
	// and a charset restriction, most of a language model.
	// Options.Dictionary overrides it per read;
	// Options.Lexicon layers over whichever is in effect.
	// When neither is supplied, the model's own system-DAWG
	// dictionary is extracted automatically and used instead
	// (auto-dictionary, the default since 0.10.0: measured on
	// a dirty real scan it is the single biggest quality win,
	// at roughly 1.6x the greedy decode time; extraction is
	// cached per model, see NoAutoDictionary to opt out).
	Dictionary *Dictionary
	// NoAutoDictionary opts this reader out of the automatic
	// model dictionary: with no Dictionary supplied either,
	// decoding falls back to greedy (unless another hook
	// engages beam). An explicitly supplied Dictionary —
	// here or per read — is unaffected; an explicitly empty
	// Options.Dictionary (BuildDictionary(nil)) disables
	// dictionary decoding for that read entirely.
	// Options.NoAutoDictionary opts out per read.
	NoAutoDictionary bool
	// NoDeskew opts this reader out of skew correction.
	// Skew is still measured and reported (Page.Skew,
	// Line.Skew, Warnings); the image is simply read as-is.
	// Options.NoDeskew opts out per read.
	NoDeskew bool
	// ModelDirs are directories searched for installed
	// traineddata by ForLanguage/DiscoverModels; nil means
	// DefaultModelDirs (TESSDATA_PREFIX, standard system
	// locations). Consumer-supplied dirs go here.
	ModelDirs []string
	// ModelCode and ModelPath name the installed model
	// ForLanguage loaded ("eng", "/usr/share/.../eng.traineddata");
	// empty when TrainingData was supplied directly.
	ModelCode string
	ModelPath string

	mu sync.Mutex

	cachedModel *lstm.Model
	cachedHash  [32]byte
	// Auto-dictionary cache, keyed by the same content hash:
	// extraction walks the whole system DAWG, so it happens
	// once per model per reader, never per read.
	// cachedDictTried distinguishes "no dictionary in this
	// model" (cached nil) from "not extracted yet".
	cachedDict      *Dictionary
	cachedDictHash  [32]byte
	cachedDictTried bool
	cachedDictNote  string
}

// New is a reader with the built-in (eventually English) model.
func New() *OCR { return &OCR{} }

// Info describes the engine and model, for cache keys and about boxes.
type Info struct {
	Name string
	// Version is the tompouce Version constant.
	Version string
	// Language is the model's BCP 47 tag, "auto" if none was named.
	Language string
	// ModelHash is the sha256 hex of TrainingData, "" when no model
	// data was supplied.
	ModelHash string
	// Charset is the model's character set, nil while unknown:
	// from the reference Profile when one is set (that is what
	// Read uses), else from parsing TrainingData's unicharset.
	// A TrainingData that does not parse leaves it nil; Info
	// never panics and never fakes a charset. InspectModel is
	// the path that reports the parse error.
	Charset []rune
	// ModelVersion is the traineddata version component, ""
	// when no parseable model was supplied.
	ModelVersion string
}

// Info is this reader's engine and model description.
func (o *OCR) Info() Info {
	info := Info{Name: "tompouce", Version: Version, Language: o.language()}
	if o.Profile != nil {
		// A reference profile's charset is real, learned from
		// the sheets; report it.
		info.Charset = o.Profile.Charset
		if o.Language == "" && o.Profile.Language != "" {
			info.Language = o.Profile.Language
		}
	}
	if o.TrainingData != nil {
		sum := sha256.Sum256(o.TrainingData)
		info.ModelHash = hex.EncodeToString(sum[:])
		if model, err := InspectModel(o.TrainingData); err == nil {
			info.ModelVersion = model.Version
			if info.Charset == nil {
				info.Charset = model.Charset
			}
		}
	}
	return info
}

func (o *OCR) language() string {
	if o.Language == "" {
		return "auto"
	}
	return o.Language
}

// SegmentMode is how the page is segmented before recognition,
// Tesseract's page segmentation modes in typed form.
type SegmentMode int

const (
	// SegmentAuto segments the page automatically (the default).
	SegmentAuto SegmentMode = iota
	// SegmentSingleBlock treats the page as one block of text.
	SegmentSingleBlock
	// SegmentSingleLine treats the page as one text line.
	SegmentSingleLine
	// SegmentSingleWord treats the page as one word.
	SegmentSingleWord
	// SegmentSparse finds text wherever it is, in no assumed order.
	SegmentSparse
)

func (m SegmentMode) valid() bool {
	return m >= SegmentAuto && m <= SegmentSparse
}

// Stage is a phase of reading a page, reported through Options.Progress.
type Stage int

const (
	StagePreprocess Stage = iota
	StageLayout
	StageRecognise
)

func (s Stage) String() string {
	switch s {
	case StagePreprocess:
		return "preprocess"
	case StageLayout:
		return "layout"
	case StageRecognise:
		return "recognise"
	}
	return fmt.Sprintf("stage(%d)", int(s))
}

// Bias is a grammar or lexicon hook for beam decoding: given the
// text decoded so far on a line (scan order; visual order for RTL
// models) and a candidate next rune, it returns a log-space bonus
// added to that path's score. Screenplay grammar implements its
// closed sets this way (after "INT. ... -", DAY and NIGHT get a
// bonus; elsewhere nothing does). The model engine applies it in
// beam decoding (and as a per-step argmax adjustment at beam
// width 1); the nonsense baseline and the template matcher cannot
// use it and ignore it, honestly in Page.Warnings where a
// dictionary is concerned.
type Bias func(prefix string, next rune) float64

// Options tunes one Read. The zero value is the default read:
// with a model, CTC beam decoding with the model's own
// system-DAWG dictionary (auto-dictionary; NoAutoDictionary
// opts out, back to greedy), alternatives nil unless asked.
// Asking for Alternatives, a BeamWidth above 1, or any scoring
// hook (Bias, Dictionary/Lexicon, Charset, Blacklist) also
// engages CTC beam search in the model engine; hooks are never
// silently ignored there. Hint-like options are accepted by
// the nonsense baseline and ignored, honestly: it computes
// none of what they ask for. Variables are exact configuration
// and are rejected while unknown.
type Options struct {
	// DPI is the image's resolution in pixels per inch, 0 if unknown.
	DPI float64
	// Region restricts the read to this rectangle of the image,
	// for re-reading an uncertain area at higher DPI, in another
	// language, or with a narrower charset, without re-reading
	// the page. Empty means the whole page. Results are always
	// in full-image coordinates. A region outside the image is
	// an error.
	Region image.Rectangle
	// Lines, when non-empty, re-reads exactly these caller
	// line boxes (full-image coordinates, reading order as
	// given) instead of running layout: structure-first
	// consumers hand back the boxes they chose, with this
	// read's Bias/Charset/Dictionary applied per line.
	// Requires a model reader.
	Lines []image.Rectangle
	// Languages are the BCP 47 languages to read, in preference
	// order; empty means the reader's Language, and "auto" (or
	// empty) means detect-and-best-effort. More than one is the
	// mixed-language page case: regions may be read with
	// different models and tagged per region. Designed for now,
	// built later: the baseline records an explicit request,
	// detects nothing under auto, and reads none of them.
	Languages []string
	// Alternatives is how many alternative readings per word are
	// wanted: 0 for none. >0 engages beam decoding and fills
	// Word.Alternatives top-n (score-ordered, Confidence = beam
	// score mass); the beam width derives from it unless
	// BeamWidth is set.
	Alternatives int
	// Lattice, when > 0, fills Line.Lattice with the top-k
	// posterior arcs per timestep (k = Lattice): the CTC
	// lattice for rescoring by a grammar/dictionary/second
	// model. Opt-in because it is timesteps x k probabilities
	// per line; it does not change the reading, and engages
	// neither beam nor dictionary by itself. 0 = none.
	Lattice int
	// BeamWidth is the CTC beam width: 0 derives it (greedy
	// when no dictionary is in effect and no alternatives or
	// hooks are requested, else max(16, 2*(Alternatives+1))
	// capped at 64), 1 is greedy with hooks as per-step
	// argmax adjustments, >1 is beam search even with no
	// hooks.
	BeamWidth int
	// Charset whitelists runes the decoder may emit; "" is the
	// model's own set. A unichar with any rune outside the set
	// is never emitted. Engages beam decoding.
	Charset string
	// Blacklist forbids runes the decoder may not emit: a
	// unichar containing one is never emitted. Engages beam
	// decoding.
	Blacklist string
	// Segment is the segmentation mode; SegmentAuto by default.
	Segment SegmentMode
	// Bias is a grammar hook for decoding; nil for none.
	// Engages beam decoding.
	Bias Bias
	// Dictionary is the word list for this read, overriding
	// OCR.Dictionary and the automatic model dictionary.
	// Composition during beam decoding: path score = image
	// evidence + dictionary bonus at word completion (BonusIn
	// for one language, WeightedBonus for several, Bonus when
	// no language is known; headword variants tried, edge
	// punctuation stripped) + Bias(prefix, next) per rune.
	// An explicitly empty dictionary (BuildDictionary(nil),
	// non-nil) disables dictionary decoding for this read —
	// greedy, unless another hook engages beam. The baseline
	// names a supplied dictionary in Page.Warnings and claims
	// no effect.
	Dictionary *Dictionary
	// NoAutoDictionary opts this read out of the automatic
	// model dictionary (see OCR.NoAutoDictionary): with no
	// Dictionary supplied, decoding is greedy unless another
	// hook engages beam. A supplied Dictionary still wins;
	// Lexicon still layers over whatever is in effect (with
	// no base dictionary, the lexicon alone is the word list).
	NoAutoDictionary bool
	// NoDictionaryPrefixPruning opts this read out of
	// dictionary prefix pruning: by default, when a dictionary
	// is in effect, beam hypotheses whose partial word no
	// dictionary word starts with are scored down while the
	// word is still building (interim shaping, removed at
	// word completion where the dictionary bonus counts).
	// Names and out-of-dictionary words stay readable on
	// strong image evidence; this opts out entirely.
	NoDictionaryPrefixPruning bool
	// NoLowDPIUpscale opts this read out of bilinear
	// upscaling small line crops (height < 20px, the low-DPI
	// case) before feature extraction. Boxes always stay in
	// original page pixels either way.
	NoLowDPIUpscale bool
	// RetryTrainingData overrides OCR.RetryTrainingData for
	// this read; RetryBelow is the mean calibrated
	// confidence under which the retry read runs (0 = 0.85
	// when a retry model is set).
	RetryTrainingData []byte
	RetryBelow        float64
	// NoDeskew opts this read out of skew correction (see
	// OCR.NoDeskew). Skew is still measured and reported.
	NoDeskew bool
	// Diagnostics fills Page.Diagnostics with the read's
	// instrumentation record (decoder, model, ink, layout
	// bands/rejected ink, per-line tensor stats, failures,
	// timings). It does not change the reading. See
	// diagnostics.go, including the confidence semantics
	// (mean char peak softmax, not Tesseract x_wconf).
	Diagnostics bool
	// Trace, if set, receives instrumentation events as
	// they happen (deskew, layout, per-line recognised/
	// failed, junk suppressed). Setting Trace also fills
	// Page.Diagnostics. Callbacks are serialised — never
	// concurrent with themselves — but may run on a line
	// worker goroutine; same rules as Progress: no
	// re-entry into the same OCR, no panic. Blocking in
	// Trace stalls that worker.
	Trace func(TraceEvent)
	// Lexicon is the document's known vocabulary — names, terms,
	// glossary — biasing decoding towards these words. It is
	// sugar over Dictionary: lexicon words layer over the
	// effective dictionary at ten times its average weight, so
	// they earn a positive Bonus without a special case. It
	// composes with Bias as Dictionary does; neither overrides
	// the image evidence, both only break near-ties. The
	// baseline ignores both.
	Lexicon []string
	// Progress, if set, is called as stages complete, in
	// order, on the goroutine calling Read. StagePreprocess
	// and StageLayout report (1, 1) when done.
	// StageRecognise reports per line segment as each one
	// completes: (linesDone, linesTotal), linesDone strictly
	// increasing to linesTotal (completion order under
	// parallel recognition; the resulting text is in reading
	// order regardless). A single-line read reports (1, 1);
	// a page with no ink lines reports (0, 0); the profile
	// and nonsense-baseline paths report one (1, 1) at the
	// end. Blocking inside Progress is allowed — a browser
	// caller may sleep there to let its UI breathe — but it
	// must not call back into the same OCR (Read serialises
	// on the reader's mutex) and must not panic.
	Progress func(stage Stage, done, total int)
	// Yield, if set, is called at the same points as
	// Progress's StageRecognise reports: after each line
	// segment completes, on the goroutine calling Read,
	// immediately after the Progress call for that line. It
	// exists so a caller on a single-threaded host (browser
	// WASM) can hand time back between lines — blocking in
	// Yield (sleeping) is the intended use and is safe: line
	// workers never wait on it, and no goroutine leaks if it
	// blocks. Nil means no yielding. Same rules as Progress:
	// no re-entry into the same OCR, no panic.
	Yield func()
	// Variables are Tesseract configuration variables, passed
	// through for tracing parity. Unknown keys are an error
	// (ErrUnknownVariable); the baseline knows none.
	Variables map[string]string
	// Fallbacks is manual fallback configuration for this read
	// only, overriding OCR.Fallbacks, the built-in table and
	// heuristics: BCP 47 tag (lower-case) to plan.
	Fallbacks map[string]Fallback
	// Profile is a reference-sheet profile for this read only,
	// overriding OCR.Profile.
	Profile *Profile
	// OutputForm selects the primary text rendering when a
	// script has both a transcription and its own encoding
	// (sitelen pona: Latin words vs UCSUR private-use
	// codepoints). The structured Page always carries both
	// forms as evidence (Word.Transcription, Word.ScriptText);
	// this chooses what Word.Text, Page.Text and Page.HOCR
	// render. OutputTranscription (default) and OutputBoth
	// render transcription; OutputScript renders script text.
	OutputForm OutputForm
	// RegionHints tunes decoding per structure block: Read
	// runs structure analysis first, then calls RegionHints
	// once per block (original page coordinates) before
	// recognising its lines. Return nil for page defaults.
	// This is OCR in context: heading blocks get caps
	// charset/lexicon handling, dialogue blocks their
	// measure's lexicon, table cells a numeric charset,
	// header/footer blocks Skip. Nil RegionHints (the
	// default) recognises exactly as before, with roles
	// and Page.Structure as added evidence. Called on the
	// goroutine calling Read; same rules as Progress (no
	// re-entry, no panic). A supplied Bias in any block
	// makes recognition serial, like a page Bias.
	RegionHints func(block StructureBlock) *RegionOptions
	// upscaleRetryDepth bounds the low-DPI whole-page
	// upscale retry recursion (max 1 level: a second measured worse).
	upscaleRetryDepth int
}

// OutputForm is the primary text rendering for scripts with
// both a transcription and a native encoding. See
// Options.OutputForm.
type OutputForm int

const (
	// OutputTranscription renders Latin transcription
	// (sitelen pona words). The default.
	OutputTranscription OutputForm = iota
	// OutputScript renders the script's own encoding
	// (sitelen pona UCSUR PUA codepoints, U+F1900..).
	OutputScript
	// OutputBoth renders transcription as primary text and
	// guarantees the script form alongside it in
	// Word/Char.ScriptText and Page.ScriptText. The
	// structured evidence carries both forms in every mode;
	// Both states the intent explicitly for consumers that
	// store/search both (fonts and sitelen corpora want PUA,
	// everyone else wants Latin).
	OutputBoth
)

func (f OutputForm) valid() bool {
	return f >= OutputTranscription && f <= OutputBoth
}

func (f OutputForm) String() string {
	switch f {
	case OutputTranscription:
		return "transcription"
	case OutputScript:
		return "script"
	case OutputBoth:
		return "both"
	}
	return "unknown"
}

func (opts *Options) validate(bounds image.Rectangle) error {
	if opts == nil {
		return nil
	}
	if !opts.OutputForm.valid() {
		return fmt.Errorf("%w: output form %d", ErrInvalidOptions, int(opts.OutputForm))
	}
	if !opts.Segment.valid() {
		return fmt.Errorf("%w: segment mode %d", ErrInvalidOptions, int(opts.Segment))
	}
	if opts.Alternatives < 0 {
		return fmt.Errorf("%w: alternatives %d", ErrInvalidOptions, opts.Alternatives)
	}
	if opts.RetryBelow < 0 || opts.RetryBelow > 1 {
		return fmt.Errorf("%w: retryBelow %v", ErrInvalidOptions, opts.RetryBelow)
	}
	if opts.Lattice < 0 {
		return fmt.Errorf("%w: lattice %d", ErrInvalidOptions, opts.Lattice)
	}
	if opts.BeamWidth < 0 {
		return fmt.Errorf("%w: beam width %d", ErrInvalidOptions, opts.BeamWidth)
	}
	for _, lang := range opts.Languages {
		if strings.TrimSpace(lang) == "" {
			return fmt.Errorf("%w: empty language name", ErrInvalidOptions)
		}
	}
	for _, box := range opts.Lines {
		if box.Empty() || !box.In(bounds) {
			return fmt.Errorf("%w: line box %v outside image %v", ErrInvalidOptions, box, bounds)
		}
	}
	if !opts.Region.Empty() && !opts.Region.In(bounds) {
		return fmt.Errorf("%w: region %v outside image %v", ErrInvalidOptions, opts.Region, bounds)
	}
	for k := range opts.Variables {
		return fmt.Errorf("%w: %q", ErrUnknownVariable, k)
	}
	return nil
}

func (opts *Options) profile(o *OCR) *Profile {
	if opts != nil && opts.Profile != nil {
		return opts.Profile
	}
	return o.Profile
}

func (opts *Options) dpi() float64 {
	if opts == nil {
		return 0
	}
	return opts.DPI
}

func (opts *Options) progress(stage Stage) {
	if opts != nil && opts.Progress != nil {
		opts.Progress(stage, 1, 1)
	}
}

// recogniseDone reports one StageRecognise completion point:
// Progress(done, total) then Yield, both nil-safe, both on
// the caller's goroutine (see Options.Progress/Yield).
func (opts *Options) recogniseDone(done, total int) {
	if opts == nil {
		return
	}
	if opts.Progress != nil {
		opts.Progress(StageRecognise, done, total)
	}
	if opts.Yield != nil {
		opts.Yield()
	}
}

// Detection is what Detect learns about a page before reading it:
// orientation, script and language, so a caller can choose a model
// (via ModelCode) before committing to a read.
type Detection struct {
	// Degrees is the clockwise rotation needed to read the page:
	// 0, 90, 180 or 270.
	Degrees int
	// Script is the detected script ("Latin", "Arabic", ...),
	// "" while unknown.
	Script string
	// Language is the detected BCP 47 language tag, "" while
	// unknown.
	Language string
	// Confidence is 0..1; 0 means no confidence is claimed.
	Confidence float64
}

// Orientation is a page's detected orientation and script, the
// subset of Detection that layout consumers ask for.
type Orientation struct {
	Degrees    int
	Script     string
	Confidence float64
}

// Read recognises img and returns the structured Page. This is the
// main entry; HOCR, HOCRAt and Text are renderings of its result.
//
// With a supplied LSTM model the real engine recognises: a
// line-shaped area as one line, a page through layout (found
// line segments, columns split at wide gaps, regions at
// paragraph gaps) — words, char boxes, softmax confidences;
// beam search with the model's own dictionary by default
// (alternatives nil unless asked), greedy on opt-out (see
// Options.NoAutoDictionary). Without
// a model the nonsense baseline finds the ink bounding box,
// puts one word —
// "tompouce", confidence 0 — over it, and says so in Warnings.
func (o *OCR) Read(ctx context.Context, img image.Image, opts *Options) (*Page, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	readStart := time.Now()
	tr := newTracer(opts)
	tr.emit(TraceEvent{Kind: "read-start", Stage: StagePreprocess})
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := checkImage(img); err != nil {
		return nil, err
	}
	if err := opts.validate(img.Bounds()); err != nil {
		return nil, err
	}
	opts.progress(StagePreprocess)
	area := img.Bounds()
	if opts != nil && !opts.Region.Empty() {
		area = opts.Region
	}
	if p := opts.profile(o); p != nil {
		opts.progress(StageLayout)
		page := o.readProfile(img, opts, p, area)
		if w := o.dictionaryWarning(opts); w != "" {
			page.Warnings = append(page.Warnings, w)
		}
		opts.recogniseDone(1, 1)
		return o.finishPage(page, opts, img, area, "template", readStart, tr), nil
	}
	// Sitelen routing with no profile supplied: tok-notLatn is
	// the union recogniser over all sitelen systems, explicit
	// tok-Qabp (and aliases) restricts to sitelen pona, and
	// bare tok tries the union and keeps it only when the
	// glyphs actually match — Toki Pona that is not Latin
	// letters is sitelen until proven otherwise, and Latin
	// tok falls through to the Latin plan below.
	if pack, tentative, ok := o.sitelenPackFor(opts); ok {
		opts.progress(StageLayout)
		page := o.readProfile(img, opts, pack.Profile, area)
		matched, total := 0, 0
		for _, w := range page.Words() {
			for _, c := range w.Chars {
				total++
				if c.Text != "□" {
					matched++
				}
			}
		}
		if !tentative || (total > 0 && matched*2 >= total) {
			if tentative {
				page.Warnings = append(page.Warnings,
					"bare tok with non-Latin glyphs: read by the sitelen union recogniser (tok-notLatn), system attributed per glyph")
			}
			if w := o.dictionaryWarning(opts); w != "" {
				page.Warnings = append(page.Warnings, w)
			}
			opts.recogniseDone(1, 1)
			return o.finishPage(page, opts, img, area, "template", readStart, tr), nil
		}
		// Latin tok: fall through, honestly unread by sitelen.
	}
	// Mongolian routing: explicit mn-Mong reads by the bundled
	// column-slice profile (no Tesseract model exists). Bare
	// mn is Cyrillic and does not come here.
	if pack, ok := o.mongolianPackFor(opts); ok {
		opts.progress(StageLayout)
		page := o.readProfile(img, opts, pack.Profile, area)
		if w := o.dictionaryWarning(opts); w != "" {
			page.Warnings = append(page.Warnings, w)
		}
		opts.recogniseDone(1, 1)
		return o.finishPage(page, opts, img, area, "template", readStart, tr), nil
	}
	// With a model: a line-shaped area (or an explicit
	// single-line/word segmentation) reads as one line;
	// anything taller is a page and goes through layout.
	// No model: both return ok=false and the baseline below
	// answers, unchanged.
	if opts != nil && len(opts.Lines) > 0 {
		opts.progress(StageLayout)
		merged := &Page{Bounds: img.Bounds(), DPI: opts.dpi()}
		for i, box := range opts.Lines {
			lp, ok, err := o.readModelLine(img, opts, box)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("%w: Options.Lines needs a model reader", ErrInvalidOptions)
			}
			merged.Language = lp.Language
			merged.Quality = lp.Quality
			for _, reg := range lp.Regions {
				reg.Order = i
				merged.Regions = append(merged.Regions, reg)
			}
			merged.Warnings = append(merged.Warnings, lp.Warnings...)
			opts.recogniseDone(i+1, len(opts.Lines))
		}
		return o.finishPage(merged, opts, img, area, "", readStart, tr), nil
	}
	singleLine := lineShaped(area) ||
		(opts != nil && (opts.Segment == SegmentSingleLine || opts.Segment == SegmentSingleWord))
	opts.progress(StageLayout)
	var page *Page
	var ok bool
	var err error
	if singleLine {
		page, ok, err = o.readModelLine(img, opts, area)
	} else {
		page, ok, err = o.readModelPage(img, opts, area)
	}
	if err != nil {
		return nil, err
	}
	if ok {
		// StageRecognise already reported per line segment
		// by the model path (model_read.go).
		page = o.retryRead(ctx, img, opts, page)
		return o.finishPage(page, opts, img, area, "", readStart, tr), nil
	}
	box, ink := inkBoxIn(img, area)
	if !ink {
		box = defaultBox(area)
	}
	lang := ""
	var explicit []string
	requested := []string{o.language()}
	if opts != nil && len(opts.Languages) > 0 {
		requested = opts.Languages
	}
	for _, l := range requested {
		if !strings.EqualFold(l, "auto") {
			explicit = append(explicit, l)
		}
	}
	if len(explicit) > 0 {
		lang = strings.Join(explicit, "+")
	}
	warnings := []string{"tompouce nonsense baseline: no model was read, the text is a placeholder"}
	if w := o.dictionaryWarning(opts); w != "" {
		warnings = append(warnings, w)
	}
	if lang == "" {
		warnings = append(warnings, "language not detected (auto): baseline does not detect, Page.Language is unknown")
	}
	for _, l := range explicit {
		if _, ok := ModelCode(l); ok {
			continue
		}
		if f, ok := o.fallbackFor(l, opts); ok && len(f.Models) > 0 {
			warnings = append(warnings, "no "+l+" model: best-effort fallback is "+
				strings.Join(f.Models, ", ")+" ("+f.Note+")")
		} else {
			warnings = append(warnings, "no "+l+" model and no fallback reader: provide a reference sheet (Learn) for best-effort template matching")
		}
	}
	page = &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: lang,
		Warnings: warnings,
		Regions: []Region{{
			Kind:  RegionText,
			Box:   box,
			Order: 0,
			Lines: []Line{{
				Block: -1, Column: -1,
				Box:  box,
				Size: float64(box.Dy()),
				Words: []Word{{
					Text: "tompouce",
					Box:  box,
					// Confidence 0, Alternatives nil, Chars
					// nil, style/ink/rise zero: nothing
					// computed, nothing claimed.
				}},
			}},
		}},
	}
	opts.recogniseDone(1, 1)
	return o.finishPage(page, opts, img, area, "baseline", readStart, tr), nil
}

// finishPage closes a read: emits read-done, and when
// diagnostics were asked for and the path did not fill
// them (template/baseline), fills a minimal record —
// decoder mode, ink evidence over the read area, quality,
// per-line boxes/word counts, total time. The model path
// fills the full record itself; finishPage only traces.
func (o *OCR) finishPage(page *Page, opts *Options, img image.Image, area image.Rectangle, mode string, start time.Time, tr *tracer) *Page {
	page.syncWarningDetails()
	if opts.diagnosticsWanted() && page.Diagnostics == nil {
		_, inkDiag := inkMapStats(img, area)
		if page.Quality == (Quality{}) {
			page.Quality = qualityFromInk(inkDiag)
		}
		diag := &Diagnostics{
			Decoder: DecoderDiagnostics{Mode: mode},
			Model:   ModelDiagnostics{Language: page.Language},
			Ink:     inkDiag,
			Timings: Timings{Total: time.Since(start), Workers: 1, Lines: len(page.Lines())},
		}
		for i, ln := range page.Lines() {
			conf := 0.0
			for _, w := range ln.Words {
				conf += w.Confidence
			}
			if len(ln.Words) > 0 {
				conf /= float64(len(ln.Words))
			}
			diag.Lines = append(diag.Lines, LineDiagnostics{
				Index: i, Box: ln.Box, Band: ln.Box, Crop: ln.Box,
				Words: len(ln.Words), MeanConfidence: conf,
			})
		}
		page.Diagnostics = diag
	}
	tr.emit(TraceEvent{
		Kind: "read-done", Stage: StageRecognise,
		Count: len(page.Words()), Duration: time.Since(start),
	})
	return page
}

// sitelenPackFor picks the bundled sitelen pack a read's
// language asks for, if any: tok-notLatn union (not
// tentative), tok-Qabp/aliases sitelen pona only, bare tok
// union tentative on glyph match. Explicit tok-Qabs/Qabn
// restrict to systems with no bundled profile yet, so they
// get no pack and the recipe warning below.
func (o *OCR) sitelenPackFor(opts *Options) (LanguagePack, bool, bool) {
	requested := []string{o.language()}
	if opts != nil && len(opts.Languages) > 0 {
		requested = opts.Languages
	}
	if len(requested) != 1 {
		return LanguagePack{}, false, false
	}
	raw := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(requested[0]), "_", "-"))
	switch {
	case raw == "tok-notlatn" || raw == "tok-not-latn":
		pack, err := SitelenUnionPack()
		return pack, false, err == nil
	case raw == "tok":
		pack, err := SitelenUnionPack()
		return pack, true, err == nil
	case canonicalTag(raw) == "tok-qabp":
		pack, err := SitelenPonaPack()
		return pack, false, err == nil
	}
	return LanguagePack{}, false, false
}

// Layout finds the page's text lines without recognising them:
// line segments with ink boxes, Words nil — no text claimed.
// Ink-projection line finding with column split at wide gaps
// (layout.go): side-by-side columns come back as separate
// segments in reading order, bands top to bottom, segments
// left to right. The ink threshold adapts to the page
// (faint print and grey paper read); skew is measured and
// corrected before line finding (deskew.go, NoDeskew opts
// out), boxes mapped back to original coordinates, and each
// line carries its local Skew, Role, Block and Column from
// structure analysis. A blank page gives no lines.
// Structure() is the full structure stage (blocks, columns,
// spot/text ink) this is a flattening of.
func (o *OCR) Layout(ctx context.Context, img image.Image, opts *Options) ([]Line, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := checkImage(img); err != nil {
		return nil, err
	}
	if err := opts.validate(img.Bounds()); err != nil {
		return nil, err
	}
	opts.progress(StagePreprocess)
	area := img.Bounds()
	if opts != nil && !opts.Region.Empty() {
		area = opts.Region
	}
	deskew := planDeskew(img, area, o.noDeskew(opts))
	workImg, workArea := img, area
	if deskew.applied {
		workImg, workArea = deskew.shear(img)
	}
	found, layoutDiag, inkDiag, ink := findLinesFull(workImg, workArea)
	opts.progress(StageLayout)
	if len(found) == 0 {
		return nil, nil
	}
	st := analyzeStructure(workArea, found, layoutDiag, inkDiag, ink)
	mapStructure(st, deskew)
	lines := make([]Line, len(st.Lines))
	for i, sl := range st.Lines {
		lines[i] = Line{
			Box: sl.Box, Direction: DirectionLTR, Size: sl.Size,
			Role: sl.Role, Block: sl.Block, Column: sl.Column,
			Skew: sl.Skew, SkewKnown: sl.SkewKnown,
		}
	}
	return lines, nil
}

// Detect reports the page's orientation, script and language, so a
// caller can choose a model before reading. The intended flow is
// detect, choose model(s) — language model if known, script model
// as fallback (ResolveModel) — then read, possibly different models
// per region on a mixed page. Still a stub: it computes
// none of it and returns the honest zero: 0 degrees, script and
// language "", confidence 0. Skew is separate and real: Read
// and Layout measure it (Page.Skew/Line.Skew, deskew.go) —
// Detect's Degrees is quarter-turn orientation, not skew.
func (o *OCR) Detect(ctx context.Context, img image.Image) (Detection, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return Detection{}, err
	}
	if err := checkImage(img); err != nil {
		return Detection{}, err
	}
	return Detection{}, nil
}

// DetectOrientation is Detect's orientation subset.
func (o *OCR) DetectOrientation(ctx context.Context, img image.Image) (Orientation, error) {
	d, err := o.Detect(ctx, img)
	if err != nil {
		return Orientation{}, err
	}
	return Orientation{Degrees: d.Degrees, Script: d.Script, Confidence: d.Confidence}, nil
}

// HOCR is the image's text as hOCR: each word with its box.
// It mirrors ocrwasm.OCR.HOCR exactly.
func (o *OCR) HOCR(ctx context.Context, img image.Image) (string, error) {
	return o.HOCRAt(ctx, img, 0)
}

// HOCRAt is HOCR of an image of dpi pixels per inch (0: not known).
// It mirrors ocrwasm.OCR.HOCRAt exactly.
func (o *OCR) HOCRAt(ctx context.Context, img image.Image, dpi float64) (string, error) {
	return o.HOCRWithOptions(ctx, img, &Options{DPI: dpi})
}

// HOCRWithOptions is HOCR with per-read Options, for border
// consumers that need more than dpi: Progress/Yield (per-line
// completion, browser yielding), Languages, Region, decoding
// hooks. It is Read + Page.HOCR, nothing else; opts may be
// nil. Per-read options rather than fields on OCR, so one
// reader carries no mutable per-call state.
func (o *OCR) HOCRWithOptions(ctx context.Context, img image.Image, opts *Options) (string, error) {
	page, err := o.Read(ctx, img, opts)
	if err != nil {
		return "", err
	}
	return page.HOCR(), nil
}

// Text is the image's text. It mirrors ocrwasm.OCR.Text exactly.
func (o *OCR) Text(ctx context.Context, img image.Image) (string, error) {
	return o.TextWithOptions(ctx, img, nil)
}

// TextWithOptions is Text with per-read Options; see
// HOCRWithOptions.
func (o *OCR) TextWithOptions(ctx context.Context, img image.Image, opts *Options) (string, error) {
	page, err := o.Read(ctx, img, opts)
	if err != nil {
		return "", err
	}
	return page.Text(), nil
}

// Close frees the reader's resources. It is idempotent, and the
// reader reopens on next use — the same contract as ocrwasm, whose
// Close drops the WASM engine and whose next read restarts it. The
// baseline holds nothing, so Close only checks the context.
func (o *OCR) Close(ctx context.Context) error {
	o.mu.Lock()
	defer o.mu.Unlock()
	return ctx.Err()
}

func checkImage(img image.Image) error {
	if img == nil || img.Bounds().Empty() {
		return ErrNoImage
	}
	return nil
}

// inkBoxIn is the bounding box of the ink inside area: pixels
// darker than mid-grey and not transparent. The second result is
// false when the area is blank.
func inkBoxIn(img image.Image, area image.Rectangle) (image.Rectangle, bool) {
	b := area.Intersect(img.Bounds())
	box := image.Rectangle{}
	found := false
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			if !inkAt(img, x, y) {
				continue
			}
			if !found {
				box = image.Rect(x, y, x+1, y+1)
				found = true
			} else {
				box = box.Union(image.Rect(x, y, x+1, y+1))
			}
		}
	}
	return box, found
}

func isInk(c color.Color) bool {
	r, g, bl, a := c.RGBA()
	return inkRGBA(r, g, bl, a)
}

func inkRGBA(r, g, bl, a uint32) bool {
	if a == 0 {
		return false
	}
	// Luminance in 16-bit space; ink is darker than mid-grey.
	// Un-premultiply roughly by comparing against alpha.
	lum := (299*r + 587*g + 114*bl) / 1000
	return lum*2 < a
}

// inkAt is isInk(img.At(x, y)) without the interface-boxing
// allocation At costs per pixel on the common concrete image
// types (a page scan is ~10^6 pixels; At was 96% of all
// allocations in a page read). Arithmetic replicates each
// type's RGBA() exactly, so results are identical; other
// types fall back to At.
func inkAt(img image.Image, x, y int) bool {
	switch im := img.(type) {
	case *image.RGBA:
		i := im.PixOffset(x, y)
		r, g, bl, a := im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3]
		return inkRGBA(uint32(r)|uint32(r)<<8, uint32(g)|uint32(g)<<8,
			uint32(bl)|uint32(bl)<<8, uint32(a)|uint32(a)<<8)
	case *image.NRGBA:
		i := im.PixOffset(x, y)
		r, g, bl, a := uint32(im.Pix[i]), uint32(im.Pix[i+1]), uint32(im.Pix[i+2]), uint32(im.Pix[i+3])
		r |= r << 8
		g |= g << 8
		bl |= bl << 8
		a |= a << 8
		r = r * a / 0xffff
		g = g * a / 0xffff
		bl = bl * a / 0xffff
		return inkRGBA(r, g, bl, a)
	case *image.Gray:
		v := uint32(im.Pix[im.PixOffset(x, y)])
		v |= v << 8
		return inkRGBA(v, v, v, 0xffff)
	}
	return isInk(img.At(x, y))
}

// defaultBox is where the nonsense word sits on a blank page: a
// modest box at the top-left margin, inside the page.
func defaultBox(b image.Rectangle) image.Rectangle {
	w := min(200, b.Dx())
	h := min(40, b.Dy())
	return image.Rect(b.Min.X, b.Min.Y, b.Min.X+w, b.Min.Y+h)
}

// Crop is the part of img inside r, clamped to the image, for
// handing a region's pixels to another reader — a RegionMusic to
// milfolhas, say — while keeping full-page coordinates: the
// result's Bounds are the clamped rectangle, so boxes found in the
// crop are already page boxes. Nil img or a rectangle with no
// overlap gives an empty image.
func Crop(img image.Image, r image.Rectangle) image.Image {
	if img == nil {
		return image.NewRGBA(image.Rectangle{})
	}
	r = r.Intersect(img.Bounds())
	if r.Empty() {
		return image.NewRGBA(image.Rectangle{})
	}
	if sub, ok := img.(interface {
		SubImage(image.Rectangle) image.Image
	}); ok {
		return sub.SubImage(r)
	}
	out := image.NewRGBA(r)
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			out.Set(x, y, img.At(x, y))
		}
	}
	return out
}
