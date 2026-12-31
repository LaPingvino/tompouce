// Package tompouce is a pure-Go trace of Tesseract's LSTM OCR engine,
// built to replace Lexington's ocrwasm (Tesseract C++ compiled to
// WebAssembly, run by wazero) behind exactly the border that package
// already exposes, and then to go past it: alternatives, per-character
// probabilities and grammar-aware decoding, none of which Tesseract
// surfaces through hOCR.
//
// The API is built for its consumer, InQuire's structured PDF
// reading: tompouce supplies evidence and uncertainty (boxes, style,
// ink, rise, confidence, alternatives, grouping, reading order) and
// InQuire guesses document structure from it. The structured Page is
// the real result; hOCR and plain text are renderings of it, so the
// ocrwasm-compatible border and the native API cannot drift apart.
// docs/inquire.md is the consumer contract.
//
// Reading is language-agnostic and best-effort: Language "" or
// "auto" (canonical: "auto") means detect script/language, choose
// the closest model — a script model when no language model fits —
// and read. An unknown language or script is never an error by
// itself; errors are for no/empty image, an explicitly supplied bad
// model, and invalid options. Uncertainty surfaces as text in
// Page.Warnings, never silently and never colour-only. Mixed
// documents are in scope: music and formula regions are located and
// classified as evidence, not read — notation belongs to milfolhas,
// the sibling music-OCR project, via Crop.
//
// Current state: with a supplied LSTM model, Read runs the real
// engine (forward pass + CTC greedy) on single lines and, via
// ink-projection layout with column split, on full pages.
// Model-less reads get a deliberately nonsensical baseline that
// says so in Warnings.
// Every evidence field not computed is left at its zero value,
// which always means unknown / not computed.
package tompouce

import (
	"fmt"
	"html"
	"image"
	"math"
	"sort"
	"strings"
)

// Page is one recognised page: the native result every other output
// form is rendered from. All boxes are image pixels, origin at the
// image's top-left, y growing down, in full-image coordinates even
// for a region-restricted read.
type Page struct {
	// Bounds is the page image's bounds, in image pixels.
	Bounds image.Rectangle
	// DPI is the resolution the page was read at, 0 if not known.
	// It is what turns pixel boxes into inches and points.
	DPI float64
	// Language is the BCP 47 language (or "+"-joined languages)
	// actually used or detected, e.g. "en", "pt-BR". "" means
	// unknown — under "auto" the baseline detects nothing, so it
	// reports "" and says so in Warnings. Regions may carry their
	// own Lang when parts of a page were read with other models.
	Language string
	// Warnings are best-effort caveats as text: undetected
	// language, script-model fallback, a music region located but
	// not read. Uncertainty is always text, never colour-only,
	// never silent.
	Warnings []string
	// WarningDetails is Warnings structured, same order:
	// {Kind, Severity, Source, Text}. Filter Kind "info"
	// out to keep only caveats, no text matching needed.
	WarningDetails []Warning
	// Skew is the page's measured global skew in degrees,
	// clockwise positive, meaningful only when SkewKnown.
	// The model engine measures it by projection variance
	// and corrects it (locally when strips disagree; see
	// Warnings and Line.Skew) unless NoDeskew; the baseline
	// does not measure it, so a level page and an unmeasured
	// page stay distinct.
	Skew      float64
	SkewKnown bool
	// Quality is scan-quality evidence; zero fields are
	// unmeasured. The model engine fills it from ink
	// evidence on every read (contrast normalised, sharpness
	// from mean gradient); template/baseline paths leave it
	// zero unless diagnostics measured the ink.
	Quality Quality
	// Diagnostics is the read's instrumentation record,
	// filled only when Options.Diagnostics or Options.Trace
	// was set; nil otherwise. See diagnostics.go.
	Diagnostics *Diagnostics
	// Structure is the structure stage's evidence for this
	// page (blocks, columns, roles, spot/text ink), filled
	// on model page reads: the analysis recognition ran in
	// context of. Nil on single-line/template/baseline
	// paths. Structure() runs it alone, without OCR.
	Structure *Structure
	// Regions are the page's regions in reading order (see
	// Region.Order). This is the primary shape; Lines flattens it.
	// OutputForm is the primary rendering this page was read
	// with (Options.OutputForm): Text and HOCR follow it;
	// ScriptText always renders the script form when present.
	OutputForm OutputForm
	Regions    []Region
	// Graphics are non-text elements found on the page (pictures,
	// rules, table grids) for the consumer to crop or structure.
	// Nil means none computed or none found; the baseline computes
	// none.
	Graphics []Graphic
}

// Quality is scan-quality evidence, for a consumer deciding whether
// to trust, re-scan or re-read a page. Zero means unmeasured; the
// baseline measures neither.
type Quality struct {
	// Contrast is ink/paper contrast, 0..1.
	Contrast float64
	// Sharpness is edge sharpness, 0..1.
	Sharpness float64
}

// Size is the page's size in pixels.
func (p *Page) Size() image.Point {
	return p.Bounds.Size()
}

// Inches converts a pixel length to inches at the page's DPI.
// It returns 0 when DPI is unknown, rather than guessing: a wrong
// scale is worse than a missing one for layout consumers.
func (p *Page) Inches(px float64) float64 {
	if p.DPI <= 0 {
		return 0
	}
	return px / p.DPI
}

// Points converts a pixel length to points (1/72 inch) at the
// page's DPI, 0 when DPI is unknown.
func (p *Page) Points(px float64) float64 {
	return p.Inches(px) * 72
}

// RectInches is a pixel box as inches from the page's top-left:
// x, y, width, height. All zero when DPI is unknown.
func (p *Page) RectInches(r image.Rectangle) (x, y, w, h float64) {
	return p.Inches(float64(r.Min.X - p.Bounds.Min.X)),
		p.Inches(float64(r.Min.Y - p.Bounds.Min.Y)),
		p.Inches(float64(r.Dx())),
		p.Inches(float64(r.Dy()))
}

// RegionKind classifies a region of the page. It is evidence, not a
// document-structure verdict: the consumer decides what a header
// region means in its model.
type RegionKind int

const (
	RegionText RegionKind = iota
	RegionCaption
	RegionHeader
	RegionFooter
	RegionTable
	RegionFigure
	// RegionMusic is notation: located and classified by
	// tompouce, read by milfolhas (Crop hands it over). Chord
	// symbols over lyrics interleave as music/text regions in
	// reading Order; chord parsing is not tompouce's job.
	RegionMusic
	// RegionFormula is mathematics, likewise located, not read.
	RegionFormula
)

func (k RegionKind) String() string {
	switch k {
	case RegionText:
		return "text"
	case RegionCaption:
		return "caption"
	case RegionHeader:
		return "header"
	case RegionFooter:
		return "footer"
	case RegionTable:
		return "table"
	case RegionFigure:
		return "figure"
	case RegionMusic:
		return "music"
	case RegionFormula:
		return "formula"
	}
	return fmt.Sprintf("region(%d)", int(k))
}

// Region is a grouped area of the page: a block, column, caption,
// table — whatever layout found, in reading order.
type Region struct {
	Kind RegionKind
	// Box is the region's bounding box in page pixels.
	Box image.Rectangle
	// Lines are the region's lines, in reading order within it.
	// For a table region, Cells carries the grid and Lines may
	// still hold the flattened lines.
	Lines []Line
	// Cells are a table region's cells; nil for other kinds and
	// while table structure is not computed.
	Cells []Cell
	// Lang is the region's BCP 47 language tag, "" for the page's.
	Lang string
	// Order is the region's reading-order index on the page,
	// 0-based. Regions are also stored sorted by it.
	Order int
	// Role is the region's measured block shape (heading,
	// dialogue, header, table...), Confidence 0..1 in the
	// call, Evidence the reasons as text. Zero Role is
	// BlockBody; evidence, not a document verdict.
	Role       BlockRole
	Confidence float64
	Evidence   []string
}

// Cell is one cell of a table region.
type Cell struct {
	// Box is the cell's bounding box in page pixels.
	Box image.Rectangle
	// Row and Column are the cell's grid indices, 0-based.
	Row, Column int
	// Lines are the cell's lines, in reading order.
	Lines []Line
}

// Direction is a line's writing direction.
type Direction int

const (
	DirectionUnknown Direction = iota
	DirectionLTR
	DirectionRTL
	// DirectionVertical is top-to-bottom glyphs in columns
	// progressing left-to-right: traditional Mongolian.
	DirectionVertical
	// DirectionVerticalRTL is top-to-bottom glyphs in columns
	// progressing right-to-left: Japanese vertical text.
	DirectionVerticalRTL
)

// Line is one line of recognised text, with the evidence a
// structure-guessing consumer needs.
type Line struct {
	// Box is the line's bounding box in page pixels.
	Box image.Rectangle
	// Baseline is the baseline's y in page pixels from the
	// page top: the mode of word ink bottoms (most words
	// sit on it; descenders/superscripts are minorities).
	// 0 means unknown. (hOCR rendering converts it to
	// Tesseract's intercept-relative-to-box-bottom form.)
	Baseline float64
	// Size is the line's estimated font size (em) in
	// pixels, x-height/cap-height derived (see XHeight,
	// CapHeight), NOT band height: band height mixes
	// ascenders, descenders and leading. 0 if unknown.
	// Points: Page.Points(Size). hOCR x_size renders it.
	Size float64
	// XHeight is the measured x-height in pixels (median
	// ink height of x-height-only lowercase words), 0 when
	// the line has none to measure. CapHeight is the
	// measured cap height (median ink height of words
	// carrying uppercase/digits), 0 when none. Size is
	// XHeight/0.5 when XHeight is measured, else
	// CapHeight/0.7, else band height as a last resort —
	// the ratios are typical Latin proportions, evidence
	// for heading-by-size, not a font identification.
	XHeight   float64
	CapHeight float64
	// Ink is the line's mean ink colour "#rrggbb" when
	// clearly chromatic, "" for black/grey/unknown.
	// Word.Ink is the same per word.
	Ink string
	// Skew is the line's local skew in degrees, clockwise
	// positive, meaningful only when SkewKnown: the strip
	// angle at this line under local deskew, else the page
	// angle. It is the skew that was corrected, reported as
	// evidence; boxes are in original page coordinates.
	Skew      float64
	SkewKnown bool
	// Lang is the line's BCP 47 language tag, "" for the region's
	// or page's.
	Lang string
	// Direction is the writing direction; unknown in the baseline.
	Direction Direction
	// CellWidth is the monospace character-cell width in pixels
	// for typewriter/screenplay grids and table columns,
	// 0 = unknown or proportional. A consumer aligning columns
	// or reproducing a typed page needs exactly this.
	CellWidth float64
	// Words are the line's words, in reading order. Nil means
	// layout only: no text is claimed for this line.
	Words []Word
	// Role is the line's measured shape (heading, dialogue,
	// header, table-cell...); Block and Column index
	// Page.Structure's blocks/columns (-1 unknown/none).
	// Zero Role is LineBody.
	Role   LineRole
	Block  int
	Column int
	// Score is the whole-line decoder score (log-space,
	// beam mass + bonuses) when beam decoding ran; 0 =
	// not computed (greedy/baseline). Alternatives are
	// whole-line alternative readings, best first, when
	// Options.Alternatives engaged beam; nil = not computed.
	Score        float64
	Alternatives []Alternative
	// Lattice is the per-timestep posterior lattice (top-k
	// arcs per step) when Options.Lattice asked for it; nil
	// = not computed. See lattice.go.
	Lattice []LatticeStep
}

// Style is typographic evidence for a word: what a heading-by-bold
// or emphasis guesser reads. The baseline computes none of it.
type Style struct {
	Bold, Italic, SmallCaps bool
	// Confidence is 0..1 confidence in the style call;
	// 0 means no confidence is claimed (and the flags are
	// uncomputed, not measured-false).
	Confidence float64
}

// Word is one recognised word, with its evidence.
type Word struct {
	// Text is the primary rendering (Options.OutputForm):
	// transcription by default, script encoding under
	// OutputScript.
	Text string
	// Transcription is the Latin transcription, when the
	// script has one distinct from Text (sitelen pona word).
	// "" when not applicable or not computed.
	Transcription string
	// ScriptText is the script's own encoding (sitelen pona
	// UCSUR PUA codepoints). "" when not applicable.
	ScriptText string
	// Box is the word's bounding box in page pixels.
	Box image.Rectangle
	// Confidence is the engine's confidence, 0..1 (not hOCR's
	// 0..100). On model reads it is calibrated: an estimate
	// of P(word is correct), Platt-scaled from the raw mean
	// char peak softmax in RawConfidence (see
	// CalibrateConfidence; raw mid-range values are heavily
	// overconfident). hOCR renders it x100 into x_wconf.
	// Template/baseline words carry their match confidence
	// here instead. 0 means no confidence is claimed.
	Confidence float64
	// RawConfidence is the uncalibrated mean char peak
	// softmax on model reads; 0 on template/baseline paths.
	RawConfidence float64
	// Alternatives are other readings of this word, best first.
	// Nil means the engine did not compute alternatives; empty but
	// non-nil means it computed them and found none.
	Alternatives []Alternative
	// Chars are the word's characters, if the engine computed
	// them. Nil means not computed.
	Chars []Char
	// Style is the named style call derived from Weight
	// and Shear evidence (bold at Weight >= 1.35, italic
	// at Shear >= 0.12, small-caps sub-cap-height
	// uppercase on the baseline): evidence is primary,
	// the name is convenience. Zero = uncomputed;
	// Style.Confidence > 0 means measured, flags may all
	// be false.
	Style Style
	// Weight is stroke-width evidence: median horizontal
	// ink run relative to the page median word (1 = page
	// typical; a page set entirely in bold reads ~1
	// throughout). 0 = unmeasured.
	Weight float64
	// Shear is italic evidence: horizontal ink-centroid
	// shift top-vs-bottom third, dx per dy (~0 upright,
	// ~0.2 typical italic). Meaningful only when
	// Style.Confidence > 0.
	Shear float64
	// Rise is how far the word is raised over its line's baseline,
	// in pixels, positive up (superscript), negative down
	// (subscript). 0 = on the baseline or unknown; the baseline
	// engine does not compute it. Inches: Page.Inches(Rise),
	// matching pdfread Span.Rise.
	Rise float64
	// Ink is the word's ink colour, "#rrggbb"; "" means black or
	// unknown. Coloured headings are invisible without it.
	Ink string
	// Lang is the word's BCP 47 language/script tag, "" for the
	// line's, region's or page's language. Mixed-language pages
	// tag at the smallest level that changes.
	Lang string
	// NoSpaceAfter is evidence that no space follows this word
	// (hyphenation, joining, punctuation runs), so the consumer
	// can decide line-break joining itself. False is the safe
	// default: a space may follow, or it is unknown.
	NoSpaceAfter bool
}

// Char is one recognised character (grapheme-ish: Text may hold more
// than one rune for scripts that need it).
type Char struct {
	// Text is the primary rendering; Transcription and
	// ScriptText carry both forms when they differ (a
	// sitelen pona glyph: word vs UCSUR codepoint).
	Text          string
	Transcription string
	ScriptText    string
	// Box is the character's bounding box in page pixels.
	Box image.Rectangle
	// Confidence is 0..1: the peak softmax probability of
	// the winning label at the timestep(s) that emitted
	// this char. 0 means no confidence is claimed.
	Confidence float64
	// Alternatives are other readings, best first; nil means the
	// engine did not compute them, empty non-nil means none found.
	Alternatives []Alternative
}

// Alternative is another reading the decoder considered.
type Alternative struct {
	Text string
	// Transcription and ScriptText carry both forms when
	// they differ, as on Char.
	Transcription string
	ScriptText    string
	// Score is the decoder score, log-space when the engine is real.
	Score float64
	// Confidence is 0..1; 0 means no confidence is claimed.
	Confidence float64
}

// GraphicKind classifies a non-text element.
type GraphicKind int

const (
	GraphicPicture GraphicKind = iota
	GraphicRule
	GraphicTableGrid
	// GraphicStaff is a music staff system, evidence for routing
	// a RegionMusic to milfolhas.
	GraphicStaff
)

// Graphic is a non-text element on the page: a picture to crop, a
// rule, a table's grid lines.
type Graphic struct {
	Kind GraphicKind
	// Box is the element's bounding box in page pixels.
	Box image.Rectangle
}

// Lines is every line on the page, regions flattened in reading
// order. Table cells' lines are not duplicated here; read them
// through Region.Cells.
func (p *Page) Lines() []Line {
	regions := make([]Region, len(p.Regions))
	copy(regions, p.Regions)
	sort.SliceStable(regions, func(i, j int) bool { return regions[i].Order < regions[j].Order })
	var lines []Line
	for _, r := range regions {
		lines = append(lines, r.Lines...)
	}
	return lines
}

// Words is every word on the page, in reading order.
func (p *Page) Words() []Word {
	var ws []Word
	for _, l := range p.Lines() {
		ws = append(ws, l.Words...)
	}
	return ws
}

// Text is the page's plain text: words spaced (honouring
// NoSpaceAfter), lines broken, in reading order.
func (p *Page) Text() string {
	var b strings.Builder
	for _, l := range p.Lines() {
		for i, w := range l.Words {
			if i > 0 && !l.Words[i-1].NoSpaceAfter {
				b.WriteByte(' ')
			}
			b.WriteString(w.Text)
		}
		if len(l.Words) > 0 {
			b.WriteByte('\n')
		}
	}
	return b.String()
}

// ScriptText is the line in the script's own encoding
// (sitelen pona UCSUR PUA), words spaced as in Text. Words
// without a script form contribute their Text.
func (l Line) ScriptText() string {
	var b strings.Builder
	for i, w := range l.Words {
		if i > 0 && !l.Words[i-1].NoSpaceAfter {
			b.WriteByte(' ')
		}
		if w.ScriptText != "" {
			b.WriteString(w.ScriptText)
		} else {
			b.WriteString(w.Text)
		}
	}
	return b.String()
}

// ScriptText is the page in the script's own encoding,
// line-broken like Text, whatever OutputForm the page was
// read with. For sitelen pona this is UCSUR PUA text: what
// sitelen fonts render and sitelen corpora search.
func (p *Page) ScriptText() string {
	var b strings.Builder
	for _, l := range p.Lines() {
		if len(l.Words) > 0 {
			b.WriteString(l.ScriptText())
			b.WriteByte('\n')
		}
	}
	return b.String()
}

// HOCR is the page as hOCR, in the shape Tesseract writes and
// downstream readers parse: an ocr_page div holding ocr_carea
// regions with ocr_par grouping, ocr_line spans (bbox, baseline,
// x_size; ocr_caption/ocr_header for those region kinds) holding
// ocrx_word spans (bbox, x_wconf). Confidence is rendered 0..100,
// as hOCR has it. Evidence hOCR cannot carry (style, ink, rise,
// alternatives) lives only in the structured Page.
func (p *Page) HOCR() string {
	var b strings.Builder
	b.WriteString("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
	b.WriteString("<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0 Transitional//EN\" \"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd\">\n")
	lang := p.Language
	if lang == "" {
		lang = "und" // BCP 47: undetermined
	}
	fmt.Fprintf(&b, "<html xmlns=\"http://www.w3.org/1999/xhtml\" xml:lang=\"%s\" lang=\"%s\">\n", html.EscapeString(lang), html.EscapeString(lang))
	b.WriteString("<head>\n  <title>hOCR text</title>\n")
	b.WriteString("  <meta http-equiv=\"Content-Type\" content=\"text/html;charset=utf-8\"/>\n")
	fmt.Fprintf(&b, "  <meta name='ocr-system' content='tompouce %s' />\n", Version)
	b.WriteString("  <meta name='ocr-capabilities' content='ocr_page ocr_carea ocr_par ocr_line ocr_caption ocr_header ocrx_word ocrp_wconf' />\n")
	b.WriteString("</head>\n<body>\n")
	fmt.Fprintf(&b, " <div class='ocr_page' id='page_1' title='bbox %d %d %d %d; ppageno 0'>\n",
		p.Bounds.Min.X, p.Bounds.Min.Y, p.Bounds.Max.X, p.Bounds.Max.Y)
	wordID := 0
	for ri, r := range p.Regions {
		lineClass := "ocr_line"
		switch r.Kind {
		case RegionCaption:
			lineClass = "ocr_caption"
		case RegionHeader:
			lineClass = "ocr_header"
		}
		fmt.Fprintf(&b, "  <div class='ocr_carea' id='block_1_%d' title=\"bbox %d %d %d %d\">\n",
			ri+1, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
		fmt.Fprintf(&b, "   <p class='ocr_par' id='par_1_%d' title=\"bbox %d %d %d %d\">\n",
			ri+1, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
		for li, l := range r.Lines {
			size := l.Size
			if size == 0 {
				size = float64(l.Box.Dy())
			}
			baseline := 0.0
			if l.Baseline != 0 {
				baseline = l.Baseline - float64(l.Box.Max.Y)
			}
			fmt.Fprintf(&b, "    <span class='%s' id='line_1_%d' title=\"bbox %d %d %d %d; baseline 0 %s; x_size %s\">\n",
				lineClass, li+1, l.Box.Min.X, l.Box.Min.Y, l.Box.Max.X, l.Box.Max.Y, num(baseline), num(size))
			for _, w := range l.Words {
				wordID++
				conf := int(math.Round(w.Confidence * 100))
				if conf < 0 {
					conf = 0
				}
				if conf > 100 {
					conf = 100
				}
				fmt.Fprintf(&b, "     <span class='ocrx_word' id='word_1_%d' title='bbox %d %d %d %d; x_wconf %d'>%s</span>\n",
					wordID, w.Box.Min.X, w.Box.Min.Y, w.Box.Max.X, w.Box.Max.Y, conf, html.EscapeString(w.Text))
			}
			b.WriteString("    </span>\n")
		}
		b.WriteString("   </p>\n  </div>\n")
	}
	b.WriteString(" </div>\n</body>\n</html>\n")
	return b.String()
}

// num formats a float the way Tesseract writes x_size and baseline:
// no trailing zeros, no exponent for the sizes involved.
func num(v float64) string {
	s := fmt.Sprintf("%.2f", v)
	s = strings.TrimRight(s, "0")
	s = strings.TrimRight(s, ".")
	if s == "-0" || s == "" {
		s = "0"
	}
	return s
}
