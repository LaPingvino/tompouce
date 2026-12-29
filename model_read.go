package tompouce

// The real-engine read path: a supplied LSTM traineddata model
// reads lines through feature extraction, the forward pass and
// CTC greedy decoding (internal/lstm). One line when the caller
// crops one (Options.Region, or a line-shaped whole image);
// a full page goes through layout (layout.go) — found line
// segments, columns split, each recognised in page
// coordinates. No model, no change: the nonsense baseline.

import (
	"crypto/sha256"
	"fmt"
	"image"
	"math"
	"strings"

	"github.com/LaPingvino/tompouce/internal/lstm"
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

func recognizeWords(m *lstm.Model, img image.Image, cropArea, lineBox image.Rectangle) ([]Word, error) {
	line, tensor, err := m.RecognizeLine(Crop(img, cropArea))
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
	for _, c := range line.Chars {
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
			// Alternatives nil: greedy computed none; beam later.
		})
	}
	flush()
	return words, nil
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
	words, err := recognizeWords(m, img, area, area)
	if err != nil {
		return nil, false, err
	}
	lang := o.modelLang(opts, m)
	warnings := []string{
		"real LSTM engine, CTC greedy decode, single line: alternatives/dictionary/bias not applied",
	}
	if w := o.dictionaryWarning(opts); w != "" {
		warnings = append(warnings, w)
	}
	return &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: lang,
		Warnings: warnings,
		Regions: []Region{{
			Kind:  RegionText,
			Box:   area,
			Order: 0,
			Lines: []Line{{
				Box:       area,
				Direction: modelDirection(m),
				Lang:      lang,
				Words:     words,
			}},
		}},
	}, true, nil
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
	found := findLines(img, area)
	lines := make([]Line, 0, len(found))
	failed := 0
	for _, fl := range found {
		h := fl.Band.Dy()
		padX, padY := max(2, h/3), max(4, 4*h/7)
		crop := image.Rect(fl.Box.Min.X-padX, fl.Box.Min.Y-padY,
			fl.Box.Max.X+padX, fl.Box.Max.Y+padY).Intersect(area)
		words, err := recognizeWords(m, img, crop, fl.Box)
		if err != nil {
			failed++
			words = nil
		}
		lines = append(lines, Line{
			Box:       fl.Box,
			Direction: modelDirection(m),
			Lang:      lang,
			Words:     words,
		})
	}
	warnings := []string{
		"real LSTM engine, CTC greedy decode; layout is ink-projection line finding with column split at wide gaps (clean scans, no skew correction, tables/graphics not classified); alternatives/dictionary/bias not applied",
	}
	if len(found) == 0 {
		warnings = append(warnings, "no ink lines found in the read area: blank page, or ink too faint for the layout threshold")
	}
	if failed > 0 {
		warnings = append(warnings, fmt.Sprintf("%d line segment(s) could not be recognised and carry no words", failed))
	}
	if w := o.dictionaryWarning(opts); w != "" {
		warnings = append(warnings, w)
	}
	return &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: lang,
		Warnings: warnings,
		Regions:  groupRegions(found, lines, lang),
	}, true, nil
}
