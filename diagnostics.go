package tompouce

// Instrumentation: opt-in diagnostics and tracing, for a
// consumer (Accolade) debugging why a page read the way it
// did — which decoder ran, what the ink looked like, which
// bands layout found and rejected and why, what each line's
// tensor looked like, which lines failed, and where the
// time went. Off by default: Options.Diagnostics fills
// Page.Diagnostics, Options.Trace receives events as they
// happen. Neither changes the reading; a diagnostics read
// returns the same text, boxes and confidences as a plain
// read of the same image.
//
// Confidence semantics, stated once here because every
// consumer asks: Char.Confidence is the peak softmax
// probability of the winning label at the timestep(s) that
// emitted the char, as the LSTM computed it. Word.RawConfidence
// is the arithmetic mean of its chars' confidences;
// Word.Confidence is that mean Platt-calibrated to an
// estimate of P(word correct) (CalibrateConfidence, fitted
// on degraded fixture variants: ECE 0.098 raw -> 0.021
// calibrated). It is still NOT Tesseract's x_wconf statistic,
// though hOCR renders the calibrated value x100 into that
// slot; a threshold tuned on Tesseract output does not
// transfer, a calibrated-probability threshold does.

import (
	"image"
	"sync"
	"time"
)

// Diagnostics is one read's instrumentation record. It is
// filled only when Options.Diagnostics is set; Page.Diagnostics
// is nil otherwise. Boxes are in original page coordinates,
// like every other box on the Page.
type Diagnostics struct {
	Decoder DecoderDiagnostics
	Model   ModelDiagnostics
	Ink     InkDiagnostics
	Layout  LayoutDiagnostics
	Timings Timings
	// Lines is per-found-line evidence, including lines
	// later suppressed as junk or failed: diagnostics shows
	// what layout found, not only what survived.
	Lines []LineDiagnostics
	// Failed are line segments the engine could not
	// recognise, with the error. They also appear in Lines
	// with Failed set, and are counted in Page.Warnings.
	Failed []LineFailure
}

// DecoderDiagnostics is how the read decoded.
type DecoderDiagnostics struct {
	// Mode is "beam", "greedy", "template" (reference
	// profile) or "baseline" (nonsense placeholder).
	Mode string
	// BeamWidth is the CTC beam width, 0 for greedy paths
	// that never built a beam, 1 for constrained greedy.
	BeamWidth int
	// Summary is the decoder description Page.Warnings names.
	Summary string
	// DictionaryWords is the effective dictionary size,
	// 0 when no dictionary decoded.
	DictionaryWords int
	// AutoDictionary is true when DictionaryWords came from
	// the model's own system DAWG automatically.
	AutoDictionary bool
	LexiconWords   int
	Bias           bool
	Charset        bool
	Blacklist      bool
	Alternatives   int
}

// ModelDiagnostics is the model that read, zero-valued on
// template/baseline paths except Language.
type ModelDiagnostics struct {
	Language      string
	Version       string // traineddata version component
	Hash          string // sha256 hex of TrainingData
	CharsetSize   int
	InputHeight   int
	XScale        int
	OutputClasses int
	RTL           bool
}

// InkDiagnostics is the layout ink threshold's evidence:
// what paper and ink core measured, what threshold(s)
// resulted, and what cleanup removed. Levels are 0..255
// luminance. On a single-line read these describe the line
// area; on a page read, the (deskewed) page area.
type InkDiagnostics struct {
	Paper     int // median luminance
	Core      int // 0.1th-percentile luminance (ink core)
	Threshold int // global threshold actually used as fallback
	// Contrast is Paper-Core in levels; Page.Quality.Contrast
	// is the same evidence normalised 0..1.
	Contrast int
	// InkPixels is ink after cleanup; InkFraction its share
	// of the area. InkPixelsRaw is before spot/speck removal.
	InkPixels    int
	InkPixelsRaw int
	InkFraction  float64
	// SpecksRemoved counts isolated single ink pixels
	// dropped as scanner dust; SpotComponents/SpotPixels
	// count small connected components dropped as dirty-
	// paper spots (removeSpots).
	SpecksRemoved  int
	SpotComponents int
	SpotPixels     int
	// Spots are the dropped spot components' boxes with
	// reason "spot-component": spot prediction evidence
	// for structure analysis. Boxes are in the ink map's
	// image coordinates (work image under deskew; Read
	// maps diagnostics boxes back).
	Spots []RejectedInk
	// Local threshold grid: CellSize px cells, Cells total,
	// LocalCells of them thresholded by their own Otsu
	// (paper differing from the page paper), the rest by
	// the global fallback. ThresholdMin/Max span all cells.
	CellSize     int
	Cells        int
	LocalCells   int
	ThresholdMin float64
	ThresholdMax float64
	// GradientMean is mean absolute horizontal luminance
	// difference (sparse text pages measure ~1 however
	// sharp); EdgeGradient is the mean step over edge
	// pixels only (step >= 16 levels) — edge steepness,
	// the sharpness evidence behind Page.Quality.Sharpness.
	GradientMean float64
	EdgeGradient float64
}

// LayoutDiagnostics is what line finding did: the typical
// band height it measured, the bands it kept, and the ink
// it rejected with reasons.
type LayoutDiagnostics struct {
	TypicalBandHeight int
	Bands             []BandDiagnostics
	Rejected          []RejectedInk
	Segments          int // line segments found, before suppression
	Suppressed        int // junk lines suppressed after recognition
}

// BandDiagnostics is one kept row band.
type BandDiagnostics struct {
	Box image.Rectangle // full-width band box
	// BaseHeight is the tallest constituent band merged
	// into this one; Height is the merged height. They
	// differ when dot/accent bands merged in. Merge
	// qualification uses BaseHeight, never Height.
	BaseHeight int
	Height     int
	Pixels     int // ink pixels in the band
	Segments   int // column segments split from this band
}

// RejectedInk is ink layout threw away, with the reason:
// "speck-band" (under 3 ink pixels), "dirt-band" (short,
// sparse, not over a text band), "solid-band" (nearly all
// ink across most of the width: rule/photo edge/paper
// boundary), "spot-segment" (far shorter than a text line
// and narrow). Nothing is rejected silently when
// diagnostics are on.
type RejectedInk struct {
	Box    image.Rectangle
	Pixels int
	Reason string
}

// LineDiagnostics is one found line segment's evidence.
type LineDiagnostics struct {
	Index int
	Box   image.Rectangle // ink box, original coordinates
	Band  image.Rectangle // row band it came from
	Crop  image.Rectangle // recognition crop actually fed to the engine
	// GapBefore is pixels between the previous band's
	// bottom and this band's top; for the first band, from
	// the read area's top. Paragraph/region evidence.
	GapBefore      int
	Words          int
	MeanConfidence float64 // mean Word.Confidence, 0 when no words
	Tensor         TensorDiagnostics
	Failed         bool
	Error          string
	// Suppressed marks a junk line removed after
	// recognition (empty, or <=2 letters at mean
	// confidence <0.5); it is not in Page.Regions.
	Suppressed bool
}

// TensorDiagnostics is one line's network input tensor:
// geometry, the black/white contrast stretch applied, and
// value distribution. A line that read badly with a
// near-flat tensor (small Contrast, values clustered) is a
// preprocessing problem; a healthy tensor reading badly is
// a model/decode problem. That distinction is the point.
type TensorDiagnostics struct {
	SourceWidth  int
	SourceHeight int
	Width        int // scaled tensor width
	Height       int // scaled tensor height (model input height)
	Scale        float64
	Black        float64 // black point, 0..255 grey
	White        float64 // white point
	Contrast     float64 // (White-Black)/2 as applied
	Min          int     // int8 tensor value range, -127..127
	Max          int
	Mean         float64
	// InkFraction is the share of tensor pixels on the ink
	// side of mid-grey (value < 0).
	InkFraction float64
	Timesteps   int // output timesteps, Width/XScale
}

// LineFailure is a line segment the engine could not
// recognise. The line keeps no words; the failure is
// counted in Page.Warnings and detailed here.
type LineFailure struct {
	Box image.Rectangle
	Err error
}

// Timings is where the read's wall time went. Recognise
// is wall time for all line segments (parallel workers);
// Workers is how many ran. Total covers the model/profile/
// baseline path, not caller-side image decoding.
type Timings struct {
	Total     time.Duration
	Deskew    time.Duration
	Layout    time.Duration
	Recognise time.Duration
	Workers   int
	Lines     int
}

// TraceEvent is one instrumentation event, delivered to
// Options.Trace as it happens. Kind is a stable string:
// "read-start", "deskew", "layout", "band-rejected",
// "line-recognised", "line-failed", "junk-suppressed",
// "region-skipped",
// "read-done". Stage is the Progress stage it belongs to.
// Box is set for line/band events (original coordinates
// where the read has them; layout events during a deskewed
// read carry work-image coordinates, since mapping back
// happens after recognition — Message says so). Value
// carries the kind's number (skew degrees, mean
// confidence); Count its count (segments, words); Duration
// the phase time on completion events.
type TraceEvent struct {
	Kind     string
	Stage    Stage
	Message  string
	Box      image.Rectangle
	Value    float64
	Count    int
	Duration time.Duration
}

// tracer serialises Trace callbacks: line workers emit
// concurrently, the caller's func never runs concurrently
// with itself, but it may run on a worker goroutine — it
// must not call back into the same OCR, and must not panic
// (same rules as Progress/Yield).
type tracer struct {
	fn func(TraceEvent)
	mu sync.Mutex
}

func newTracer(opts *Options) *tracer {
	if opts == nil || opts.Trace == nil {
		return nil
	}
	return &tracer{fn: opts.Trace}
}

func (t *tracer) emit(ev TraceEvent) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.fn(ev)
}

func (opts *Options) diagnosticsWanted() bool {
	return opts != nil && (opts.Diagnostics || opts.Trace != nil)
}

// qualityFromInk fills Page.Quality from ink evidence:
// contrast normalised, sharpness from the mean edge
// gradient step (clean print edges step ~full contrast,
// blur spreads the step over pixels and measures lower —
// see diagnostics_test.go for the fixture numbers).
func qualityFromInk(ink InkDiagnostics) Quality {
	contrast := float64(ink.Contrast) / 255
	if contrast < 0 {
		contrast = 0
	}
	if contrast > 1 {
		contrast = 1
	}
	sharp := ink.EdgeGradient / 255
	if sharp > 1 {
		sharp = 1
	}
	return Quality{Contrast: contrast, Sharpness: sharp}
}
