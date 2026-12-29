# The InQuire consumer contract

tompouce's API is built for optimal InQuire functioning first; the
engine grows around it. Principle: **tompouce supplies evidence and
uncertainty; InQuire guesses document structure.** Nothing in
tompouce decides that something is a heading, a footnote or a table
in the document model — it reports boxes, grouping, style, ink,
rise, confidence and alternatives, and InQuire's guessing machinery
does what it already does for text-layer PDFs, now with the same
quality of evidence for scans.

This document is the contract. InQuire is not modified by this
project and tompouce does not import it; the mapping below is what a
future InQuire-side adapter would implement.

## Why the hOCR border is not enough

InQuire's `pdfread.OCR` is hOCR-string only, and `HOCRLines`
(`pdfread/ocr.go`) parses it with regexes that keep word boxes and
line `x_size` — and drop the rest:

- `x_wconf` confidence is parsed by nobody: dropped.
- `ocr_carea` / `ocr_par` grouping is ignored; caption and header
  lines become ordinary lines.
- Words are merged into runs by gap size; line Y is the maximum
  word bottom; size is `x_size` only.
- Text-layer lines carry `Run.Bold/Italic/Size/SmallCaps/Inks` and
  `Span{Font, Size, Bold, Italic, Ink, Rise}` (`pdfread/line.go`);
  OCR lines carry none of it. Heading-by-bold, emphasis, footnote
  markers and coloured headings are invisible for scans, while
  `proseOf`/`guess.go` heading detection uses size **or** all-bold,
  `columns.go` rebuilds reading order by gutter heuristic,
  `furniture.go` detects running heads by repetition, and
  `bundle.go` builds model Blocks (Heading, List, Quote, Table,
  Footnote…) — all guessing from geometry and style evidence that
  OCR currently does not supply.

The structured `Page` is how InQuire stops losing that evidence.
hOCR remains the compatibility rendering for existing consumers.

## Coordinates and units

- tompouce boxes are **image pixels**, origin at the image's
  top-left, y growing down, always in full-image coordinates —
  including region-restricted re-reads (`Options.Region`).
- `Page.DPI` is the scale. Helpers convert: `Page.Inches(px)`,
  `Page.Points(px)`, `Page.RectInches(box)` → x, y, w, h in inches
  from the page's top-left. Unknown DPI (0) converts to 0, never a
  guessed scale.
- pdfread works in inches from the page's left edge, sizes in
  points. So: `Run.X = Page.Inches(word.Box.Min.X - Bounds.Min.X)`
  (or `RectInches`), `Run.End` likewise from `Box.Max.X`,
  `Run.Size = Page.Points(line.Size)`, `Span.Rise =
  Page.Inches(word.Rise)`, line Y from `Page.Inches(line.Baseline)`
  when known, else the word-box bottom as today.
- Right-to-left: tompouce reports `Line.Direction` and keeps boxes
  in image coordinates and words in reading order; mirroring for
  display stays InQuire's business, as with text-layer RTL.

## Structure first

`Structure(ctx, img, opts)` is the structure stage usable
independently, before (or without) an OCR pass: blocks with
roles (body/heading/dialogue/header/footer/caption/table/
figure/music), columns with column-major suggested order,
line roles, table cells, staff/figure graphics, and
spot-vs-text classification of every ink component — each
with confidence and evidence as text, no text claimed, no
model needed, at layout cost. That is the triage and
guessing input InQuire needs for scans: decide page kind,
choose per-region model/charset, feed Block guessing with
measured grouping instead of gutter heuristics alone.
`Read` runs the same analysis first, attaches it as
`Page.Structure`, recognises in context (figure-ink
segments skipped by default, counted), and accepts
`Options.RegionHints` per block (charset/lexicon/bias/
dictionary/skip — heading caps, dialogue measure, table
cells, header/footer junk as caller policy). Read's text
order stays found-order for stability; Structure's block
`Order` is the column-major suggestion to regroup by.
Formula regions are not detected and say so in Warnings.

## Field mapping

| tompouce evidence | pdfread / model use |
|---|---|
| `Page.Regions` (kind, role, box, `Order`, confidence, evidence) | reading order without gutter heuristics (`columns.go`); `RegionHeader/Footer` feed `furniture.go` running-head detection; `RegionCaption` pairs with `Graphic` picture boxes; `RegionTable` + `Region.Cells` (row/column, lines) feed Table blocks; heading/dialogue roles feed Block guessing |
| `Page.Structure` / `Structure()` (blocks, columns, line roles, spot/text ink) | layout-only triage before OCR; column-major regrouping; spot ink is garbage-vs-character evidence for trust decisions; per-block `RegionHints` on re-read |
| `Page.Graphics` (picture/rule/table-grid boxes) | picture cropping and placement; rules as structure separators |
| `Page.Skew/SkewKnown`, `Line.Skew/SkewKnown` | deskew decisions; slanted-line handling |
| `Page.Quality` (contrast, sharpness) | trust / re-read decisions, like `TextQuality` for poor text layers |
| `Line.Box`, `Line.Baseline`, `Line.Size` | `Line.Y`, run positions, `Run.Size`; heading-by-size |
| `Line.CellWidth` | monospace grids: screenplay/typewriter reproduction, table column alignment, translator layout-by-place |
| `Line.Direction`, `Lang` at page/region/line/word | RTL handling; per-span language for mixed-language pages |
| `Word.Box`, `Word.Text`, `Word.NoSpaceAfter` | runs and their joining; hyphenation is InQuire's call, with evidence |
| `Word.Confidence`, `Word.Alternatives`, `Char` + alternatives | uncertainty preserved instead of dropped `x_wconf`: low-confidence words flagged, alternatives offered to correction/translation workflows |
| `Word.Style` (bold/italic/small-caps + confidence) | `Run.Bold/Italic/SmallCaps`: heading-by-bold and emphasis for scans |
| `Word.Ink` (`#rrggbb`) | `Run.Inks` / `Span.Ink`: coloured headings, ink-based grouping |
| `Word.Rise` (pixels over baseline) | `Span.Rise` (inches): footnote markers, super/subscripts |
| `Page.WarningDetails` {Kind, Severity, Source, Text} | filter Kind `info` narration, keep caveats; no text matching (`Warnings` []string unchanged) |

Zero values always mean unknown / not computed, never a measured
false or a measured zero, except where a field's documentation says
otherwise (e.g. `NoSpaceAfter` false is the safe default). The
nonsense baseline leaves all evidence zero; each tracing slice
starts computing fields without changing shapes.

## Recommended InQuire-side shape (documentation only)

An optional interface beside `pdfread.OCR`, asserted like
`ResolutionOCR` is today, so existing OCR engines keep working and
structured ones are used when present:

```go
// StructuredOCR is an OCR that returns structured evidence, not
// only hOCR. (Shape recommended by tompouce; not implemented here.)
type StructuredOCR interface {
	OCR
	ReadPage(ctx context.Context, img image.Image, dpi float64) (*tompouce.Page, error)
}
```

The adapter converts `Page` → `[]pdfread.Line` preserving style,
ink, rise, confidence and region order, and hands regions/graphics
to the Block guesser. Region-restricted re-reads
(`Options.Region`, other language/charset/DPI) let InQuire re-OCR
only an uncertain caption or table instead of the page, and
`Options.Lexicon` + `Options.Bias` let document vocabulary and
grammar bias decoding. `Detect` chooses a model before reading;
`ModelCode` maps BCP 47 tags to traineddata codes and reports
honestly when a language has no model (Tetum, Toki Pona today)
instead of silently reading it as English.

## Consumer checklist per tracing slice

When a slice lands, the fields it starts computing are named in the
README's current-state section, and the ratchet score moves. An
InQuire adapter written against this contract should need no shape
changes as fields go from zero to measured — only better guesses.

## Language-agnostic and mixed pages

Reading is best-effort and language-agnostic: `"auto"` detects,
chooses the closest model (script model as fallback), and reads;
unknown language is never an error, and caveats arrive as text in
`Page.Warnings`. Mixed-language pages tag `Lang` per region/line/
word. Mixed text/music pages (hymnals, lead sheets) get
`RegionMusic` regions with staff graphics: tompouce locates,
milfolhas reads notation, `Crop` routes the pixels with full-page
coordinates, and `Order` keeps chords, lyrics and staves in one
reading sequence for the Block guesser.

## Structure semantics: misuse risks (v0.13.0, agreed)

- Role confidence is an **uncalibrated heuristic** score, not a
  probability: 0.8 does not mean 80% right. Compare within a
  page, threshold loosely, never average across pages as truth.
- `Order` / suggested column-major order is a **suggestion**,
  not a reading-order guarantee; boxes are the evidence,
  regrouping is the consumer's.
- Dialogue means **narrow indented measure only** — block
  quotes, verse and captions share the shape.
- Spot confidence is heuristic ink classification; a spot can
  be a faint glyph and a text component can be joined garbage.
  Use as garbage-vs-character evidence, not deletion proof.
- Heading = larger type or heavy strokes on a short isolated
  line; header/footer = margin strip separated from body.
  Page numbers are furniture by position/shape, not by value.
