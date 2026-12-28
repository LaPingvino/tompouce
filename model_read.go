package tompouce

// The real-engine read path, first slice: a supplied LSTM
// traineddata model reads ONE line — an explicit Options.Region
// crop, or a whole image shaped like a line — through feature
// extraction, the forward pass and CTC greedy decoding
// (internal/lstm). Full-page layout is the next slice; a page
// still gets the nonsense baseline and says so, never a faked
// layout. No model, no change: baseline as before.

import (
	"crypto/sha256"
	"fmt"
	"image"
	"math"
	"strings"

	"github.com/LaPingvino/tompouce/internal/lstm"
)

// lineShaped is the provisional single-line heuristic for a
// whole-image read with a model: short and wide. An explicit
// Options.Region always counts as a line crop. Layout will
// replace this guess with found lines.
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
	line, tensor, err := m.RecognizeLine(Crop(img, area))
	if err != nil {
		return nil, false, err
	}

	// Timestep -> source x: one timestep is XScale scaled
	// pixels; scaled / tensor.Scale is source pixels.
	xOf := func(t int) int {
		return area.Min.X + int(math.Round(float64(t*m.XScale)/tensor.Scale))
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
		box := image.Rect(xOf(c.Start), area.Min.Y, xOf(c.End), area.Max.Y)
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

	lang := ""
	if opts != nil && len(opts.Languages) > 0 && !strings.EqualFold(opts.Languages[0], "auto") {
		lang = opts.Languages[0]
	} else if o.Language != "" && !strings.EqualFold(o.Language, "auto") {
		lang = o.Language
	} else if parts := strings.Split(m.Version, ":"); len(parts) >= 2 {
		lang = parts[1] // traineddata code, e.g. "eng"
	}
	warnings := []string{
		"real LSTM engine, CTC greedy decode, single line only: page layout not built yet, alternatives/dictionary/bias not applied",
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
				Direction: DirectionLTR,
				Lang:      lang,
				Words:     words,
			}},
		}},
	}, true, nil
}
